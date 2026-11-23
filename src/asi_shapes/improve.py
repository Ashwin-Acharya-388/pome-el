"""Model-improvement experiments, chosen ONLY by state-grouped cross-validation on 2016-17..2022-23.

The 2023-24 test year is never read here. The official test result stays the one already written to
artifacts/final_test.json; nothing in this module touches it or the official serving model.

Every experiment produces out-of-fold (OOF) predictions: the pooled 2016-17..2022-23 rows are split into folds by
STATE, each fold is predicted by a model fitted on the other states. Scores are therefore always on states the
model never saw. Anything tuned on predictions (class-probability weights, the contract-hollow threshold) is
cross-fitted: the setting applied to fold k is chosen on the OOF predictions of the other folds only.

Experiments
  official        the serving recipe (gradient boosting, official features, no class weights)
  class_weights   + balanced class weights
  extended        + asset mix, energy, input mix, Block F expenses, state labour-market context
  tuned           + random hyper-parameter search (best draw by OOF macro-F1)
  tuned+weights   + cross-fitted per-class probability weights that maximise macro-F1
  regression      predict base share and contract share (LightGBM regression), apply the FROZEN cut-offs
  hybrid          yes/no model for contract-hollow + base-share regression for pyramid/column/diamond
  ensemble        average of tuned GB, logit and random forest probabilities (+ cross-fitted weights)
  automation_*    automation-only feature set, original vs with asset mix and energy
Near-cut-off check: scores of the best experiment for factories far from vs close to a cut-off.
"""
from __future__ import annotations

import itertools

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, recall_score

from . import config as C
from . import evaluate as ev
from . import features as ft
from . import models as md
from . import shapes as sp
from . import split as spl
from .utils import log, write_json

try:
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingRegressor as LGBMRegressor

K = len(sp.SHAPES)
SEARCH = {"num_leaves": [31, 63, 127, 255], "learning_rate": [0.03, 0.05, 0.08], "n_estimators": [300, 600, 900],
          "min_child_samples": [20, 50, 100, 200], "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [0.0, 1.0, 5.0]}


# ---------------------------------------------------------------------------------------------------------------
# helpers that do not need data (unit-tested)
def macro_f1(y_idx: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y_idx, pred, average="macro", labels=list(range(K)), zero_division=0))


def fit_class_weights(P: np.ndarray, y_idx: np.ndarray, grid=np.linspace(-1.0, 1.0, 21), rounds: int = 3) -> np.ndarray:
    """Log-multipliers w (first fixed at 0) so that argmax(P * exp(w)) maximises macro-F1 (coordinate ascent)."""
    w = np.zeros(P.shape[1])
    logp = np.log(np.clip(P, 1e-12, 1))
    best = macro_f1(y_idx, (logp + w).argmax(1))
    for _ in range(rounds):
        for j in range(1, P.shape[1]):
            for g in grid:
                w2 = w.copy()
                w2[j] = g
                s = macro_f1(y_idx, (logp + w2).argmax(1))
                if s > best + 1e-6:
                    best, w = s, w2
    return w


def shapes_from_shares(base_share: np.ndarray, contract_share: np.ndarray, cut: pd.DataFrame, floor: float,
                       hollow: np.ndarray | None = None) -> np.ndarray:
    """Apply the frozen cut-offs (cut has columns lo, hi, chi per row) to predicted shares -> class index.
    If `hollow` (bool) is given it decides contract-hollow instead of the contract-share rule."""
    if hollow is None:
        hollow = contract_share > np.maximum(cut["chi"].values, floor)
    lab = np.where(hollow, sp.SHAPES.index("contract_hollow"),
                   np.where(base_share > cut["hi"].values, sp.SHAPES.index("pyramid"),
                            np.where(base_share < cut["lo"].values, sp.SHAPES.index("diamond"),
                                     sp.SHAPES.index("column"))))
    return lab.astype(int)


def crossfit(fold_of: np.ndarray, fit, apply):
    """For each fold k: params = fit(rows not in k); out[k] = apply(rows in k, params)."""
    out = None
    params = {}
    for k in np.unique(fold_of):
        tr, te = fold_of != k, fold_of == k
        p = fit(tr)
        params[int(k)] = p
        r = apply(te, p)
        if out is None:
            out = np.zeros(len(fold_of), dtype=np.asarray(r).dtype)
        out[te] = r
    return out, params


# ---------------------------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, cfg: dict, lab: pd.DataFrame, feats: pd.DataFrame):
        self.cfg, self.ic = cfg, cfg["improve"]
        pool = lab["fy"].isin(self.ic["cv_years"]).values
        assert not lab.loc[pool, "fy"].isin(cfg["split"]["test_years"]).any(), "test year must not enter improve"
        self.lab = lab[pool].reset_index(drop=True)
        self.feats = feats[pool].reset_index(drop=True)
        self.y = self.lab["shape"].map({s: i for i, s in enumerate(sp.SHAPES)}).values.astype(int)
        self.fold = np.full(len(self.lab), -1)
        for k, (_, te) in enumerate(spl.state_cv(self.lab["state"], self.ic["cv_folds"])):
            self.fold[te] = k
        self.defs = sp.load_definitions(cfg)
        self.cut = sp._lookup(self.lab, self.defs, ["lo", "hi", "chi"]).reset_index(drop=True)
        self.floor = self.defs["params"]["contract_floor"]
        self.y_bs = self.lab["base_share"].values
        self.y_cs = self.lab["contract_share"].values
        self.rows: list[dict] = []
        self.oof: dict[str, np.ndarray] = {}

    def _fit_idx(self, tr_mask: np.ndarray, seed_add: int = 0) -> np.ndarray:
        return spl.cap_rows(np.flatnonzero(tr_mask), self.lab["shape"], self.ic["fit_rows"], self.cfg["seed"] + seed_add)

    def X(self, cols):
        ft.assert_no_leakage(cols)
        return self.feats[cols + ["winsor_group"]]

    def oof_proba(self, name: str, cols: list[str], class_weight=None, params=None) -> np.ndarray:
        X = self.X(cols)
        P = np.zeros((len(X), K))
        for k in np.unique(self.fold):
            idx = self._fit_idx(self.fold != k, k)
            m = md.make_model(name, cols, self.cfg, class_weight=class_weight, params=params,
                              n_jobs=self.ic["n_jobs"])
            m.fit(X.iloc[idx], self.lab["shape"].iloc[idx])
            te = np.flatnonzero(self.fold == k)
            proba, classes = ev.predict_frame(m, X.iloc[te])
            P[te] = ev.align_proba(proba, classes)
        return P

    def oof_reg(self, target: np.ndarray, cols: list[str], params=None) -> np.ndarray:
        X = self.X(cols)
        out = np.zeros(len(X))
        p = {**self.cfg["model"]["gb"], **(params or {})}
        for k in np.unique(self.fold):
            idx = self._fit_idx(self.fold != k, k)
            prep = md.make_preprocessor(cols, self.cfg, scale=False)
            reg = LGBMRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
                                subsample=0.8, subsample_freq=1, colsample_bytree=p.get("colsample_bytree", 0.8),
                                reg_lambda=p.get("reg_lambda", 0.0), random_state=self.cfg["seed"],
                                n_jobs=self.ic["n_jobs"], verbose=-1)
            Xt = prep.fit_transform(X.iloc[idx], self.lab["shape"].iloc[idx])
            reg.fit(Xt, target[idx])
            te = np.flatnonzero(self.fold == k)
            out[te] = reg.predict(prep.transform(X.iloc[te]))
        return out

    def record(self, name: str, pred: np.ndarray, P: np.ndarray | None = None, note: str = "") -> dict:
        y = self.y
        last = self.lab["fy"].values == max(self.ic["cv_years"])
        fold_f1 = [macro_f1(y[self.fold == k], pred[self.fold == k]) for k in np.unique(self.fold)]
        rec = recall_score(y, pred, average=None, labels=list(range(K)), zero_division=0)
        row = {"experiment": name, "oof_macro_f1": macro_f1(y, pred), "fold_sd": float(np.std(fold_f1)),
               f"macro_f1_{self.cfg['year_labels'][max(self.ic['cv_years'])]}": macro_f1(y[last], pred[last]),
               "accuracy": float((pred == y).mean()),
               "log_loss": float(log_loss(y, np.clip(P, 1e-12, 1), labels=list(range(K)))) if P is not None else np.nan,
               **{f"recall_{s}": float(r) for s, r in zip(sp.SHAPES, rec)}, "note": note}
        self.rows.append(row)
        self.oof[name] = pred
        log.info("improve %-28s OOF macro-F1 %.4f (sd %.4f)", name, row["oof_macro_f1"], row["fold_sd"])
        return row

    def weighted(self, P: np.ndarray) -> tuple[np.ndarray, dict]:
        logp = np.log(np.clip(P, 1e-12, 1))
        pred, ws = crossfit(self.fold, lambda tr: fit_class_weights(P[tr], self.y[tr]),
                            lambda te, w: (logp[te] + w).argmax(1))
        return pred, {k: v.round(3).tolist() for k, v in ws.items()}


# ---------------------------------------------------------------------------------------------------------------
def run(cfg: dict, lab: pd.DataFrame, feats: pd.DataFrame) -> dict:
    r = Runner(cfg, lab, feats)
    fs = ft.feature_sets(cfg)
    base, ext = fs["all"], fs["extended"]
    log.info("improve: %d factory-years (%s), %d state folds", len(r.lab),
             ", ".join(cfg["year_labels"][y] for y in cfg["improve"]["cv_years"]), len(np.unique(r.fold)))

    P0 = r.oof_proba("gb", base)
    r.record("official", P0.argmax(1), P0, "serving recipe, re-scored on state folds")
    P1 = r.oof_proba("gb", base, "balanced")
    r.record("class_weights", P1.argmax(1), P1, "balanced class weights")
    P2 = r.oof_proba("gb", ext, "balanced")
    r.record("extended", P2.argmax(1), P2, "class weights + extended features")

    # automation-only, original vs extended (how much more do asset mix and energy explain?)
    Pa = r.oof_proba("gb", fs["automation_only"], "balanced")
    r.record("automation_only", Pa.argmax(1), Pa, "capital/investment/depreciation + industry")
    Pb = r.oof_proba("gb", fs["automation_extended"], "balanced")
    r.record("automation_extended", Pb.argmax(1), Pb, "+ plant & machinery share, IT share, P&M investment, kWh, energy")

    # random hyper-parameter search
    rng = np.random.default_rng(cfg["seed"])
    grid = list(itertools.product(*SEARCH.values()))
    draws = [dict(zip(SEARCH, grid[i])) for i in rng.choice(len(grid), size=cfg["improve"]["n_tune"], replace=False)]
    tune_rows, best = [], (macro_f1(r.y, P2.argmax(1)), dict(cfg["model"]["gb"]), P2)
    for i, prm in enumerate(draws):
        P = r.oof_proba("gb", ext, "balanced", prm)
        s = macro_f1(r.y, P.argmax(1))
        tune_rows.append({**prm, "oof_macro_f1": s})
        log.info("tune %2d/%d %s -> %.4f", i + 1, len(draws), prm, s)
        if s > best[0]:
            best = (s, prm, P)
    best_params, Pt = best[1], best[2]
    r.record("tuned", Pt.argmax(1), Pt, f"best of {len(draws)} draws + official params: {best_params}")
    pred_tw, w_tw = r.weighted(Pt)
    r.record("tuned+weights", pred_tw, None, "cross-fitted per-class probability weights")

    # regression on the continuous shares, then the frozen cut-offs
    bs = r.oof_reg(r.y_bs, ext, best_params)
    cs = r.oof_reg(r.y_cs, ext, best_params)
    pred_reg = shapes_from_shares(bs, cs, r.cut, r.floor)
    r.record("regression", pred_reg, None, "LightGBM regression of base & contract share + frozen cut-offs")

    # hybrid: classifier for contract-hollow, base-share regression for the rest; threshold cross-fitted
    hol = sp.SHAPES.index("contract_hollow")
    p_h = Pt[:, hol]
    ts = np.linspace(0.15, 0.75, 25)
    def fit_t(tr):
        return max(ts, key=lambda t: macro_f1(r.y[tr], shapes_from_shares(bs[tr], cs[tr], r.cut[tr], r.floor, p_h[tr] > t)))
    pred_hyb, t_hyb = crossfit(r.fold, fit_t, lambda te, t: shapes_from_shares(bs[te], cs[te], r.cut[te], r.floor,
                                                                                 p_h[te] > t))
    r.record("hybrid", pred_hyb, None, f"P(contract-hollow) > t (t by fold {np.round(list(t_hyb.values()), 2).tolist()})"
             " else base-share regression")

    # ensemble
    Pl = r.oof_proba("logit", ext, "balanced")
    r.record("logit_extended", Pl.argmax(1), Pl, "")
    Pr = r.oof_proba("rf", ext, "balanced")
    r.record("rf_extended", Pr.argmax(1), Pr, "")
    Pe = (2 * Pt + Pl + Pr) / 4
    r.record("ensemble", Pe.argmax(1), Pe, "(2 x tuned GB + logit + RF) / 4")
    pred_ew, w_ew = r.weighted(Pe)
    r.record("ensemble+weights", pred_ew, None, "cross-fitted per-class probability weights")

    res = pd.DataFrame(r.rows)
    best_name = res.loc[res["experiment"].isin([x for x in res["experiment"] if not x.startswith("automation")]),
                        ["experiment", "oof_macro_f1"]].sort_values("oof_macro_f1").iloc[-1]["experiment"]

    # near-cut-off check for the best experiment
    m = cfg["improve"]["near_cutoff_margin"]
    chi = np.maximum(r.cut["chi"].values, r.floor)
    dist = np.minimum.reduce([np.abs(r.y_bs - r.cut["lo"].values), np.abs(r.y_bs - r.cut["hi"].values),
                              np.abs(r.y_cs - chi)])
    near = dist < m
    pred_b = r.oof[best_name]
    unc = {"experiment": best_name, "margin": m, "share_near": float(near.mean()),
           "macro_f1_far": macro_f1(r.y[~near], pred_b[~near]), "macro_f1_near": macro_f1(r.y[near], pred_b[near]),
           "accuracy_far": float((pred_b == r.y)[~near].mean()), "accuracy_near": float((pred_b == r.y)[near].mean())}
    log.info("near-cut-off (%s): %.1f%% of rows within %.2f; macro-F1 far %.3f, near %.3f", best_name,
             100 * unc["share_near"], m, unc["macro_f1_far"], unc["macro_f1_near"])

    # like-for-like with the earlier validation number: train 2016-17..2021-22, score 2022-23 only
    ho = {}
    va_y = max(cfg["improve"]["cv_years"])
    tr_m, va_m = (r.lab["fy"] != va_y).values, (r.lab["fy"] == va_y).values
    for nm, cols, cw, prm in (("official", base, None, None), ("tuned_extended", ext, "balanced", best_params)):
        idx = spl.cap_rows(np.flatnonzero(tr_m), r.lab["shape"], cfg["model"]["max_train_rows"], cfg["seed"])
        mdl = md.make_model("gb", cols, cfg, class_weight=cw, params=prm, n_jobs=cfg["improve"]["n_jobs"])
        mdl.fit(r.X(cols).iloc[idx], r.lab["shape"].iloc[idx])
        proba, classes = ev.predict_frame(mdl, r.X(cols).iloc[np.flatnonzero(va_m)])
        ho[nm] = ev.metrics(r.lab["shape"][va_m], ev.align_proba(proba, classes), sp.SHAPES)
        log.info("hold-out %s %-15s macro-F1 %.4f", cfg["year_labels"][va_y], nm, ho[nm]["macro_f1"])
    holdout = {k: {"macro_f1": v["macro_f1"], "accuracy": v["accuracy"], "log_loss": v["log_loss"], "ece": v["ece"],
                   "per_class_recall": v["per_class_recall"]} for k, v in ho.items()}

    rep = C.ensure(cfg, "reports")
    res.to_csv(rep / "improvements.csv", index=False)
    pd.DataFrame(tune_rows).sort_values("oof_macro_f1", ascending=False).to_csv(rep / "improve_tuning.csv", index=False)
    out_dir = C.ensure(cfg, "artifacts") / "improved"
    out_dir.mkdir(exist_ok=True)
    summary = {"selection": "state-grouped CV on " + ", ".join(cfg["year_labels"][y] for y in cfg["improve"]["cv_years"]),
               "test_year_used": False, "best_experiment": best_name, "best_params": best_params,
               "holdout_2022_23_train_to_2021_22": holdout, "class_weight_logs_tuned": w_tw, "class_weight_logs_ensemble": w_ew, "near_cutoff": unc,
               "results": res.to_dict(orient="records"), "features_extended": ext,
               "note": "Candidate model only. The official serving model and artifacts/final_test.json are unchanged."}
    write_json(summary, out_dir / "summary.json")

    # refit the tuned GB (extended features, class weights) on all CV years for later use; not evaluated on test
    idx = spl.cap_rows(np.arange(len(r.lab)), r.lab["shape"], max(cfg["improve"]["fit_rows"], 250000), cfg["seed"])
    final = md.make_model("gb", ext, cfg, class_weight="balanced", params=best_params, n_jobs=cfg["improve"]["n_jobs"])
    final.fit(r.X(ext).iloc[idx], r.lab["shape"].iloc[idx])
    joblib.dump(final, out_dir / "gb_extended_tuned.joblib")
    return summary
