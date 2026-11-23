"""Structure advisor: predicted performance of a factory under each of the four workforce shapes.

This module predicts PERFORMANCE, not shape, so the factory's shape is an input. Worker counts enter only through
the frozen shape rule: the advisor switches the shape and holds every other characteristic fixed, which would be
incoherent if base share or contract share were also inputs. The shape classifier, its leakage guard and its
feature lists are not changed.

Everything here is an ASSOCIATION across similar factories, not a causal effect. Switching costs, labour-law limits
and the reasons firms chose their shape are not modelled.

Performance measures (all relative to the NIC-2 x year median, so inflation and industry differences cancel):
  gva_pp             log((output - inputs) / persons) - median        output = Block J ex-factory value,
  surplus_pp         (output - inputs - labour cost - rent - interest - depreciation) / persons, divided by the
                     industry-year median output per person, minus the median of that ratio.  A PROXY, not profit.
  labour_cost_share  (wages + bonus + PF + welfare) / output - median
  output_pp          log(output / persons) - median
"""
from __future__ import annotations

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from . import benchmark as bm
from . import config as C
from . import features as ft
from . import models as md
from . import shapes as sp
from . import split as spl
from .utils import log, read_json, write_json

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LGBM = False

MEASURES = ["gva_pp", "surplus_pp", "labour_cost_share", "output_pp"]
# columns that are (parts of) a performance measure and therefore never advisor inputs
OUTCOME_COMPONENTS = {"rel_output_pp", "labour_cost_share", "input_share", "energy_share", "rd_share",
                      "repair_share", "rent_share", "interest_share", "dep_rate", "net_to_gross"}
WAGE_COMPONENT_OF = {"labour_cost_share", "surplus_pp"}       # rel_wage_pp is mechanical for these
CAVEATS = [
    "Association from similar factories, not a causal effect: firms choose their shape for reasons the data "
    "do not show.",
    "Switching costs, retraining, labour-law limits and contract terms are not modelled.",
    "This is not advice to cut workers. A move toward another shape can mean adding supervisory, technical or "
    "support staff, or converting contract workers to direct employment.",
    "The surplus measure is a proxy built from survey items, not accounting profit.",
]
SHAPE_TEXT = {"pyramid": "a wider production base", "column": "balanced layers",
              "diamond": "a thicker supervisory, technical and support middle",
              "contract_hollow": "a base made up more of contract workers"}


# ---------------------------------------------------------------------------------------------------------------
# measures
def _n(d: pd.DataFrame, c: str) -> pd.Series:
    return pd.to_numeric(d[c], errors="coerce").astype(float) if c in d.columns else pd.Series(np.nan, index=d.index)


def raw_measures(d: pd.DataFrame) -> pd.DataFrame:
    pers = _n(d, "persons")
    out = _n(d, "output_value")
    gva = out - _n(d, "input_value").fillna(0)
    lab = _n(d, "wages_total").fillna(0) + sum(_n(d, c).fillna(0) for c in ("bonus", "pf", "welfare"))
    rent = sum(_n(d, c).fillna(0) for c in ("f_rent_pm", "f_rent_building", "f_rent_land"))
    surplus = gva - lab - rent - _n(d, "f_interest").fillna(0) - _n(d, "dep_year").fillna(0)
    r = pd.DataFrame(index=d.index)
    r["log_gva_pp"] = np.log((gva / pers).where((gva > 0) & (pers > 0)))
    r["log_output_pp"] = np.log((out / pers).where((out > 0) & (pers > 0)))
    r["output_pp_level"] = (out / pers).where(pers > 0)
    r["surplus_pp_level"] = (surplus / pers).where(pers > 0)
    r["lcs"] = (lab / out).where(out > 0)
    return r


class MeasureReference:
    """NIC-2 x year medians that turn raw measures into relative ones (label-free, descriptive)."""
    KEYS = ["log_gva_pp", "log_output_pp", "output_pp_level", "lcs", "surplus_ratio"]

    def __init__(self, table: dict, glob: dict):
        self.table, self.glob = table, glob

    @classmethod
    def fit(cls, d: pd.DataFrame) -> "MeasureReference":
        r = raw_measures(d)
        r["fy"], r["nic2"] = d["fy"].values, d["nic2"].values
        g = r.groupby(["fy", "nic2"])[["log_gva_pp", "log_output_pp", "output_pp_level", "lcs"]].median()
        r = r.join(g["output_pp_level"].rename("_m"), on=["fy", "nic2"])
        r["surplus_ratio"] = r["surplus_pp_level"] / r["_m"]
        g["surplus_ratio"] = r.groupby(["fy", "nic2"])["surplus_ratio"].median()
        table = {f"{int(a)}|{int(b)}": {k: float(v) for k, v in row.items() if pd.notna(v)} for (a, b), row in g.iterrows()}
        glob = {k: float(r[k].median()) for k in cls.KEYS}
        return cls(table, glob)

    def to_dict(self):
        return {"table": self.table, "global": self.glob}

    @classmethod
    def from_dict(cls, d):
        return cls(d["table"], d["global"])

    def lookup(self, fy: pd.Series, nic2: pd.Series) -> pd.DataFrame:
        rows = []
        for y, n in zip(fy.values, nic2.values):
            t = self.table.get(f"{int(y)}|{int(n)}") if pd.notna(y) and pd.notna(n) else None
            rows.append({k: (t or {}).get(k, self.glob[k]) for k in self.KEYS})
        return pd.DataFrame(rows, index=fy.index)

    def relative(self, d: pd.DataFrame) -> pd.DataFrame:
        r = raw_measures(d)
        m = self.lookup(d["fy"], d["nic2"])
        out = pd.DataFrame(index=d.index)
        out["gva_pp"] = r["log_gva_pp"] - m["log_gva_pp"]
        out["output_pp"] = r["log_output_pp"] - m["log_output_pp"]
        out["labour_cost_share"] = r["lcs"] - m["lcs"]
        out["surplus_pp"] = r["surplus_pp_level"] / m["output_pp_level"] - m["surplus_ratio"]
        return out.replace([np.inf, -np.inf], np.nan)


class TargetWinsor:
    """Per-NIC-2 1%/99% limits fitted on training rows only (global limits for small industries)."""

    def __init__(self, lo: float, hi: float, min_group_n: int):
        self.lo, self.hi, self.min_n = lo, hi, min_group_n
        self.lim: dict = {}

    def fit(self, y: pd.Series, nic2: pd.Series):
        ok = y.notna()
        self.glob = (float(y[ok].quantile(self.lo)), float(y[ok].quantile(self.hi)))
        for n, g in y[ok].groupby(nic2[ok]):
            if len(g) >= self.min_n:
                self.lim[str(int(n))] = (float(g.quantile(self.lo)), float(g.quantile(self.hi)))
        return self

    def apply(self, y: pd.Series, nic2: pd.Series) -> pd.Series:
        lims = [self.lim.get(str(int(n)) if pd.notna(n) else "", self.glob) for n in nic2.values]
        lo = np.array([a for a, _ in lims])
        hi = np.array([b for _, b in lims])
        return pd.Series(np.clip(y.values, lo, hi), index=y.index).where(y.notna())


# ---------------------------------------------------------------------------------------------------------------
# feature set (separate from the classifier) and its guard
def advisor_columns(cfg: dict, measure: str, with_wage: bool = False, with_shape: bool = True) -> list[str]:
    ac = cfg["advisor"]
    cols = list(ac["features"])
    if with_wage and measure in ac["wage_allowed_for"]:
        cols += list(ac["wage_features"])
    cols += list(ac["categorical"])
    if with_shape:
        cols.append("shape")
    assert_advisor_inputs_ok(cols, measure)
    return cols


def assert_advisor_inputs_ok(cols: list[str], measure: str) -> None:
    """Advisor inputs must not contain the outcome (or its parts) and must carry the worker structure ONLY via shape."""
    bad = [c for c in cols if c in OUTCOME_COMPONENTS]
    if measure in WAGE_COMPONENT_OF:
        bad += [c for c in cols if c == "rel_wage_pp"]
    bad += [c for c in cols if c != "shape" and (c in ft.LABEL_BUILDING_COLUMNS or c.startswith("p_"))]
    if bad:
        raise AssertionError(f"Advisor inputs for {measure} include outcome parts or raw worker structure: {bad}")


def _prep_cfg(cfg: dict) -> dict:
    """Preprocessor treats advisor numerics as numeric and everything else (incl. shape) as categorical."""
    num = list(cfg["advisor"]["features"]) + list(cfg["advisor"]["wage_features"])
    return C.with_overrides(cfg, {"features": {"numeric_core": num, "numeric_wage": [], "numeric_extra": []}})


def _reg(cfg: dict, seed: int, alpha: float | None = None):
    p = cfg["advisor"]["gb"]
    if HAS_LGBM:
        kw = dict(objective="quantile", alpha=alpha) if alpha is not None else {}
        return LGBMRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                             num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"], subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                             n_jobs=cfg["advisor"]["n_jobs"], verbose=-1, **kw)
    kw = dict(loss="quantile", quantile=alpha) if alpha is not None else {}  # pragma: no cover
    return HistGradientBoostingRegressor(max_iter=p["n_estimators"], learning_rate=p["learning_rate"],
                                         max_leaf_nodes=p["num_leaves"], random_state=seed, **kw)


def _pipe(cols: list[str], cfg: dict, seed: int, alpha: float | None = None):
    from sklearn.pipeline import Pipeline
    return Pipeline([("prep", md.make_preprocessor(cols, _prep_cfg(cfg), scale=False)), ("reg", _reg(cfg, seed, alpha))])


class Learner:
    """kind 's_learner': one model, shape is an input. 't_learner': one model per shape (shape not an input)."""

    def __init__(self, kind: str, measure: str, cfg: dict, with_wage: bool = False, seed: int = 0,
                 alpha: float | None = None):
        self.kind, self.measure, self.seed, self.alpha = kind, measure, seed, alpha
        self.cols = advisor_columns(cfg, measure, with_wage, with_shape=(kind == "s_learner"))
        self.cfg = cfg
        self.models: dict = {}

    def _X(self, F: pd.DataFrame) -> pd.DataFrame:
        return F[self.cols + ["winsor_group"]] if "shape" in self.cols else F[self.cols + ["winsor_group"]]

    def fit(self, F: pd.DataFrame, y: pd.Series, rows: np.ndarray):
        if self.kind == "s_learner":
            m = _pipe(self.cols, self.cfg, self.seed, self.alpha)
            m.fit(self._X(F).iloc[rows], y.iloc[rows].values)
            self.models["all"] = m
        else:
            shp = F["shape"].values
            for s in sp.SHAPES:
                r = rows[shp[rows] == s]
                if len(r) < 50:
                    continue
                m = _pipe(self.cols, self.cfg, self.seed, self.alpha)
                m.fit(self._X(F).iloc[r], y.iloc[r].values)
                self.models[s] = m
        return self

    def predict_cf(self, F: pd.DataFrame) -> np.ndarray:
        """(n, 4) predictions with every other characteristic fixed and the shape set to each of the four."""
        out = np.full((len(F), len(sp.SHAPES)), np.nan)
        for j, s in enumerate(sp.SHAPES):
            if self.kind == "s_learner":
                X = F[self.cols + ["winsor_group"]].copy()
                X["shape"] = s
                out[:, j] = self.models["all"].predict(X)
            elif s in self.models:
                out[:, j] = self.models[s].predict(F[self.cols + ["winsor_group"]])
        return out


def observed(P: np.ndarray, shapes: pd.Series) -> np.ndarray:
    idx = shapes.map({s: i for i, s in enumerate(sp.SHAPES)}).values.astype(int)
    return P[np.arange(len(P)), idx]


# ---------------------------------------------------------------------------------------------------------------
# overlap (comparable factories by shape), hierarchical as in benchmark.py
LEVEL_KEYS = dict(bm.LEVELS)


def overlap_frame(d: pd.DataFrame, cuts: list[int], thr: list[float]) -> pd.DataFrame:
    o = pd.DataFrame({"nic2": pd.to_numeric(d["_nic2"], errors="coerce").round().astype("Int64").astype(str),
                      "size_band": bm.size_band(pd.to_numeric(d["_persons"], errors="coerce"), cuts),
                      "cap_band": bm.cap_band(pd.to_numeric(d["rel_cap_pp"], errors="coerce").fillna(0.0), thr)},
                     index=d.index)
    return o


def build_overlap(d: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    """Counts of factories by cell and shape for each level; d needs _nic2, _persons, rel_cap_pp, shape."""
    cuts = cfg["benchmark"]["size_bands"]
    thr = [float(d["rel_cap_pp"].quantile(1 / 3)), float(d["rel_cap_pp"].quantile(2 / 3))]
    o = overlap_frame(d, cuts, thr)
    o["shape"] = d["shape"].values
    tables = {}
    for lvl in cfg["advisor"]["overlap"]["levels"]:
        keys = LEVEL_KEYS[lvl]
        c = o.groupby(keys + ["shape"]).size().unstack(fill_value=0).reindex(columns=sp.SHAPES, fill_value=0)
        tables[lvl] = {"|".join(k if isinstance(k, tuple) else (k,)): v.astype(int).tolist() for k, v in c.iterrows()}
    return tables, {"size_cuts": cuts, "cap_thresholds": thr}


def comparable_counts(d: pd.DataFrame, current: pd.Series, tables: dict, meta: dict, cfg: dict
                      ) -> tuple[np.ndarray, list]:
    """(n, 4) counts at the most specific level where the factory's own shape has >= min_n comparables."""
    mn = cfg["advisor"]["overlap"]["min_n"]
    o = overlap_frame(d, meta["size_cuts"], meta["cap_thresholds"])
    cur = current.map({s: i for i, s in enumerate(sp.SHAPES)}).values
    out = np.zeros((len(d), len(sp.SHAPES)), dtype=int)
    level = [None] * len(d)
    done = np.zeros(len(d), dtype=bool)
    for lvl in cfg["advisor"]["overlap"]["levels"]:
        keys = LEVEL_KEYS[lvl]
        kk = o[keys].astype(str).agg("|".join, axis=1).values
        tab = tables[lvl]
        for i in np.flatnonzero(~done):
            cnt = tab.get(kk[i])
            if cnt is not None and pd.notna(cur[i]) and cnt[int(cur[i])] >= mn:
                out[i], level[i], done[i] = cnt, lvl, True
    return out, level


# ---------------------------------------------------------------------------------------------------------------
# the decision rule (pure; unit-tested)
def decide(current: str, gain: np.ndarray, gain_lo: np.ndarray, n_comp: np.ndarray, min_gain: float, min_n: int,
           measure_label: str = "the decision measure", level: str | None = None) -> dict:
    """MOVE_TO s only if gain >= min_gain, the interval's lower bound > 0 and >= min_n comparable factories of s."""
    ci = sp.SHAPES.index(current)
    reasons, ok = [], []
    if n_comp[ci] < min_n:
        return {"recommendation": "STAY", "target_shape": None,
                "reasons": [f"Too few comparable factories of your own shape ({int(n_comp[ci])} < {min_n}) to compare "
                            f"against; no recommendation is made."]}
    for j, s in enumerate(sp.SHAPES):
        if j == ci:
            continue
        if n_comp[j] < min_n:
            reasons.append(f"{s}: not considered, only {int(n_comp[j])} comparable factories have this shape "
                           f"(need {min_n}).")
        elif not np.isfinite(gain[j]) or gain[j] < min_gain:
            reasons.append(f"{s}: predicted difference in {measure_label} is {gain[j]:+.3f}, below the minimum "
                           f"gain of {min_gain:.3f}.")
        elif not (gain_lo[j] > 0):
            reasons.append(f"{s}: predicted difference {gain[j]:+.3f}, but the uncertainty interval includes zero "
                           f"(lower bound {gain_lo[j]:+.3f}).")
        else:
            ok.append(j)
    if not ok:
        return {"recommendation": "STAY", "target_shape": None,
                "reasons": ["No other shape is clearly better for comparable factories."] + reasons}
    b = max(ok, key=lambda j: gain[j])
    s = sp.SHAPES[b]
    lead = (f"Among comparable factories (same industry{', size and capital band' if level == 'L3' else ''}; "
            f"{int(n_comp[b])} of them have this shape), {s} - {SHAPE_TEXT[s]} - is associated with {gain[b]:+.3f} "
            f"higher {measure_label} than your current shape, other characteristics held fixed "
            f"(uncertainty interval {gain_lo[b]:+.3f} or more).")
    return {"recommendation": "MOVE_TO", "target_shape": s, "reasons": [lead] + reasons}


# ---------------------------------------------------------------------------------------------------------------
# data
def advisor_frame(cfg: dict, lab: pd.DataFrame, feats: pd.DataFrame, mref: MeasureReference | None = None
                  ) -> tuple[pd.DataFrame, MeasureReference]:
    keep = lab["output_source"].values == cfg["advisor"]["output_source"] if "output_source" in lab else \
        np.ones(len(lab), bool)
    L, F = lab[keep].reset_index(drop=True), feats[keep].reset_index(drop=True)
    mref = mref or MeasureReference.fit(L)
    Y = mref.relative(L)
    F = F.copy()
    F["shape"] = L["shape"].values
    for c in ("fy", "nic2", "persons", "state", "multiplier"):
        F["_" + c] = L[c].values if c in L else np.nan
    return pd.concat([F, Y.add_prefix("y_")], axis=1), mref


def _rows(mask: np.ndarray, n: int, strata: pd.Series, seed: int) -> np.ndarray:
    return spl.cap_rows(np.flatnonzero(mask), strata, n, seed)


# ---------------------------------------------------------------------------------------------------------------
class Advisor:
    """Fitted advisor: chosen learner per measure, conformal/quantile interval widths, bootstrap learners, overlap."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.chosen: dict = {}
        self.learners: dict = {}
        self.quant: dict = {}
        self.q: dict = {}
        self.boot: dict = {}
        self.selection: dict = {}

    # ---- fitting ----
    def fit(self, D: pd.DataFrame, train: np.ndarray, valid: np.ndarray | None, with_wage: bool = False,
            choose: dict | None = None, boot: bool = True, measures: list[str] | None = None, seed: int | None = None):
        ac = self.cfg["advisor"]
        seed = self.cfg["seed"] if seed is None else seed
        rng = np.random.default_rng(seed)
        calib = train & (rng.random(len(D)) < ac["interval"]["calib_share"])
        fit_m = train & ~calib
        self.with_wage = with_wage
        for meas in measures or MEASURES:
            yraw = D["y_" + meas]
            w = TargetWinsor(**ac["target_winsor"]).fit(yraw[fit_m], D["_nic2"][fit_m])
            y = w.apply(yraw, D["_nic2"])
            has = y.notna().values
            rows = _rows(fit_m & has, ac["max_train_rows"], D["shape"], seed)
            cands = {}
            kinds = [choose[meas]] if choose else ac["learners"]
            for kind in kinds:
                L = Learner(kind, meas, self.cfg, with_wage, seed).fit(D, y, rows)
                if valid is not None and (valid & has).any():
                    vi = np.flatnonzero(valid & has)
                    pv = observed(L.predict_cf(D.iloc[vi]), D["shape"].iloc[vi])
                    cands[kind] = (L, {"r2": float(r2_score(y.iloc[vi], pv)),
                                       "mae": float(mean_absolute_error(y.iloc[vi], pv)), "n": int(len(vi))})
                else:
                    cands[kind] = (L, {})
            if choose:
                kind = choose[meas]
            else:
                tol = ac["select_tolerance_r2"]
                best_r2 = max(v[1]["r2"] for v in cands.values())
                near = [k for k, v in cands.items() if v[1]["r2"] >= best_r2 - tol]
                kind = min(near, key=lambda k: cands[k][1]["mae"])
            self.chosen[meas], self.learners[meas] = kind, cands[kind][0]
            self.selection[meas] = {k: v[1] for k, v in cands.items()} | {"chosen": kind}
            self.__dict__.setdefault("winsor", {})[meas] = w
            # intervals, calibrated on held-out training rows of the observed shape
            ci = np.flatnonzero(calib & has)
            if ac["interval"]["method"] == "quantile":
                a = ac["interval"]["alpha"]
                lo = Learner(kind, meas, self.cfg, with_wage, seed, alpha=a / 2).fit(D, y, rows)
                hi = Learner(kind, meas, self.cfg, with_wage, seed, alpha=1 - a / 2).fit(D, y, rows)
                self.quant[meas] = (lo, hi)
                Dl = D.iloc[ci]
                e = np.maximum(observed(lo.predict_cf(Dl), Dl["shape"]) - y.iloc[ci].values,
                               y.iloc[ci].values - observed(hi.predict_cf(Dl), Dl["shape"]))
            else:
                e = np.abs(y.iloc[ci].values - observed(self.learners[meas].predict_cf(D.iloc[ci]), D["shape"].iloc[ci]))
            self.q[meas] = self._conformal_q(e, D["shape"].iloc[ci].values)
            # bootstrap learners for the gain interval
            if boot and meas in ac["boot_measures"] and ac["gain_interval"]["method"] == "bootstrap":
                self.boot[meas] = []
                pool = np.flatnonzero(fit_m & has)
                for b in range(ac["gain_interval"]["n_boot"]):
                    rb = np.sort(np.random.default_rng(seed + 100 + b).choice(
                        pool, size=min(ac["gain_interval"]["boot_rows"], len(pool)), replace=True))
                    self.boot[meas].append(Learner(kind, meas, self.cfg, with_wage, seed + 100 + b).fit(D, y, rb))
            log.info("advisor %-18s learner %-9s %s", meas, kind,
                     {k: {kk: round(vv, 4) for kk, vv in v.items() if kk != "n"} for k, v in self.selection[meas].items()
                      if k != "chosen"})
        return self

    def _conformal_q(self, e: np.ndarray, shapes: np.ndarray) -> dict:
        a = self.cfg["advisor"]["interval"]["alpha"]
        def q_of(x):
            n = len(x)
            return float(np.quantile(x, min(1.0, np.ceil((n + 1) * (1 - a)) / n))) if n else float("nan")
        out = {"all": q_of(e)}
        for s in sp.SHAPES:
            x = e[shapes == s]
            out[s] = q_of(x) if len(x) >= 50 else out["all"]
        return out

    # ---- prediction ----
    def outcomes(self, D: pd.DataFrame, meas: str) -> dict:
        P = self.learners[meas].predict_cf(D)
        qv = np.array([self.q[meas][s] for s in sp.SHAPES])
        if meas in self.quant:
            lo_m, hi_m = self.quant[meas]
            lo, hi = lo_m.predict_cf(D) - qv, hi_m.predict_cf(D) + qv
        else:
            lo, hi = P - qv, P + qv
        return {"point": P, "lo": lo, "hi": hi}

    def gains(self, D: pd.DataFrame, meas: str, current: pd.Series, outcomes: dict | None = None) -> dict:
        o = outcomes or self.outcomes(D, meas)
        cur_idx = current.map({s: i for i, s in enumerate(sp.SHAPES)}).values.astype(int)
        P = o["point"]
        g = P - P[np.arange(len(P)), cur_idx][:, None]
        lvl = self.cfg["advisor"]["gain_interval"]["level"]
        if self.boot.get(meas):
            G = np.stack([(lambda Q: Q - Q[np.arange(len(Q)), cur_idx][:, None])(b.predict_cf(D))
                          for b in self.boot[meas]])
            # bootstrap spread, centred on the main model's point estimate (so the point always lies inside)
            med = np.nanmedian(G, axis=0)
            lo = g - (med - np.nanquantile(G, (1 - lvl) / 2, axis=0))
            hi = g + (np.nanquantile(G, 1 - (1 - lvl) / 2, axis=0) - med)
        else:   # "prediction": difference of the two outcome intervals (very conservative)
            qv = np.array([self.q[meas][s] for s in sp.SHAPES])
            qc = qv[cur_idx][:, None]
            lo, hi = g - (qv[None, :] + qc), g + (qv[None, :] + qc)
        rows = np.arange(len(P))
        lo[rows, cur_idx], hi[rows, cur_idx] = 0.0, 0.0
        return {"gain": g, "lo": lo, "hi": hi}

    def advise_frame(self, D: pd.DataFrame, current: pd.Series) -> pd.DataFrame:
        ac = self.cfg["advisor"]
        meas = ac["decision_measure"]
        g = self.gains(D, meas, current)
        n_comp, level = comparable_counts(D, current, self.overlap, self.overlap_meta, self.cfg)
        recs = [decide(c, g["gain"][i], g["lo"][i], n_comp[i], ac["min_gain"], ac["overlap"]["min_n"],
                       ac["measures"][meas]["label"], level[i]) for i, c in enumerate(current.values)]
        out = pd.DataFrame({"current_shape": current.values, "recommendation": [r["recommendation"] for r in recs],
                            "target_shape": [r["target_shape"] for r in recs], "level": level})
        for j, s in enumerate(sp.SHAPES):
            out[f"gain_{s}"], out[f"gain_lo_{s}"], out[f"n_{s}"] = g["gain"][:, j], g["lo"][:, j], n_comp[:, j]
        return out

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "Advisor":
        return joblib.load(path)


# ---------------------------------------------------------------------------------------------------------------
# stages
def _paths(cfg: dict):
    d = C.ensure(cfg, "artifacts") / "advisor"
    d.mkdir(exist_ok=True)
    return d


def load_inputs(cfg: dict):
    from . import pipeline as P
    lab, feats = P.load_data(cfg)
    D, mref = advisor_frame(cfg, lab, feats)
    return D, mref


def stage_train(cfg: dict) -> dict:
    D, mref = load_inputs(cfg)
    masks = spl.split_masks(D, cfg)
    tr, va = masks["train"].values, masks["valid"].values
    adv = Advisor(cfg).fit(D, tr, va)
    adv.overlap, adv.overlap_meta = build_overlap(D[tr], cfg)
    out = _paths(cfg)
    adv.save(out / "advisor.joblib")
    write_json(mref.to_dict(), out / "measure_reference.json")
    meta = {"created": datetime.now(timezone.utc).isoformat(), "train_years": cfg["split"]["train_years"],
            "valid_years": cfg["split"]["valid_years"], "chosen": adv.chosen, "selection": adv.selection,
            "interval": cfg["advisor"]["interval"], "conformal_q": adv.q,
            "features": {m: advisor_columns(cfg, m) for m in MEASURES}, "rows": int(len(D)),
            "synthetic": bool(cfg.get("_synthetic", False)), "definitions_hash": sp.load_definitions(cfg)["hash"]}
    write_json(meta, out / "advisor_meta.json")
    return meta


def _coverage(adv: Advisor, D: pd.DataFrame, mask: np.ndarray) -> dict:
    res = {}
    for meas in MEASURES:
        y = adv.winsor[meas].apply(D["y_" + meas], D["_nic2"])
        idx = np.flatnonzero(mask & y.notna().values)
        Dv = D.iloc[idx]
        o = adv.outcomes(Dv, meas)
        p, lo, hi = (observed(o[k], Dv["shape"]) for k in ("point", "lo", "hi"))
        yv = y.iloc[idx].values
        res[meas] = {"n": int(len(idx)), "r2": float(r2_score(yv, p)), "mae": float(mean_absolute_error(yv, p)),
                     "coverage": float(((yv >= lo) & (yv <= hi)).mean()), "mean_width": float(np.mean(hi - lo)),
                     "target_coverage": 1 - adv.cfg["advisor"]["interval"]["alpha"], "learner": adv.chosen[meas]}
    return res


def _advice_summary(adv: Advisor, D: pd.DataFrame, mask: np.ndarray) -> dict:
    idx = np.flatnonzero(mask)
    A = adv.advise_frame(D.iloc[idx], D["shape"].iloc[idx])
    meas = adv.cfg["advisor"]["decision_measure"]
    g = np.stack([A[f"gain_{s}"].values for s in sp.SHAPES], 1)
    other = g[np.arange(len(g))[:, None], np.arange(4)[None, :]]
    cur = A["current_shape"].map({s: i for i, s in enumerate(sp.SHAPES)}).values
    mask_other = np.ones_like(other, dtype=bool)
    mask_other[np.arange(len(g)), cur] = False
    return {"n": int(len(A)), "move_share": float((A["recommendation"] == "MOVE_TO").mean()),
            "mean_abs_gain": float(np.nanmean(np.abs(other[mask_other]))),
            "target_mix": A.loc[A["recommendation"] == "MOVE_TO", "target_shape"].value_counts(normalize=True)
            .round(4).to_dict(), "measure": meas, "frame": A}


def matching_check(adv: Advisor, D: pd.DataFrame, mask: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Nearest neighbour of each other shape in the same NIC-2 x size x capital cell: does the sign of the observed
    gap agree with the model's predicted gap?"""
    from sklearn.neighbors import NearestNeighbors
    mc = cfg["advisor"]["matching"]
    meas = cfg["advisor"]["decision_measure"]
    y = adv.winsor[meas].apply(D["y_" + meas], D["_nic2"])
    idx = np.flatnonzero(mask & y.notna().values)
    if len(idx) > mc["max_rows"]:
        idx = np.sort(np.random.default_rng(cfg["seed"]).choice(idx, mc["max_rows"], replace=False))
    Dm = D.iloc[idx].reset_index(drop=True)
    ym = y.iloc[idx].values
    P = adv.learners[meas].predict_cf(Dm)
    cell = overlap_frame(Dm, adv.overlap_meta["size_cuts"],
                         adv.overlap_meta["cap_thresholds"]).astype(str).agg("|".join, axis=1).values
    Z = Dm[mc["features"]].astype(float)
    Z = ((Z - Z.mean()) / Z.std()).fillna(0.0).values
    rows = []
    for a in sp.SHAPES:
        for b in sp.SHAPES:
            if a == b:
                continue
            obs, mod = [], []
            for c in np.unique(cell):
                ia = np.flatnonzero((cell == c) & (Dm["shape"].values == a))
                ib = np.flatnonzero((cell == c) & (Dm["shape"].values == b))
                if len(ia) == 0 or len(ib) == 0:
                    continue
                nn = NearestNeighbors(n_neighbors=1).fit(Z[ib])
                j = ib[nn.kneighbors(Z[ia], return_distance=False)[:, 0]]
                obs.append(ym[j] - ym[ia])
                mod.append(P[ia, sp.SHAPES.index(b)] - P[ia, sp.SHAPES.index(a)])
            if obs:
                o, m = np.concatenate(obs), np.concatenate(mod)
                rows.append({"from": a, "to": b, "n_matched": int(len(o)), "matched_gap": float(np.mean(o)),
                             "matched_gap_se": float(np.std(o) / np.sqrt(len(o))), "model_gap": float(np.mean(m)),
                             "same_sign": bool(np.sign(np.mean(o)) == np.sign(np.mean(m)))})
    return pd.DataFrame(rows)


def _strata_shuffle(D: pd.DataFrame, mask: np.ndarray, seed: int, overlap_meta: dict) -> pd.Series:
    o = overlap_frame(D, overlap_meta["size_cuts"],
                      overlap_meta["cap_thresholds"]).astype(str).agg("|".join, axis=1)
    s = D["shape"].copy()
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(mask)
    for _, g in pd.Series(idx).groupby(o.values[idx]):
        v = s.values[g.values].copy()
        rng.shuffle(v)
        s.iloc[g.values] = v
    return s


def stage_evaluate(cfg: dict) -> dict:
    out = _paths(cfg)
    adv = Advisor.load(out / "advisor.joblib")
    D, _ = load_inputs(cfg)
    masks = spl.split_masks(D, cfg)
    tr, va = masks["train"].values, masks["valid"].values
    ac = cfg["advisor"]
    meas = ac["decision_measure"]
    res = {"validation": _coverage(adv, D, va)}
    main = _advice_summary(adv, D, va)
    A = main.pop("frame")
    res["advice_validation"] = main
    rep = C.ensure(cfg, "reports")

    # where does each shape do best? average counterfactual outcome by industry and size band (validation rows)
    Dv = D[va].reset_index(drop=True)
    P = adv.learners[meas].predict_cf(Dv)
    cell = pd.DataFrame({"nic2": Dv["_nic2"].astype(int).values,
                         "size_band": bm.size_band(Dv["_persons"], cfg["benchmark"]["size_bands"]).values})
    for j, s in enumerate(sp.SHAPES):
        cell[s] = P[:, j]
    A2 = A.reset_index(drop=True)
    cell["move"] = (A2["recommendation"] == "MOVE_TO").values
    best = cell.groupby(["nic2", "size_band"]).agg(n=("move", "size"), move_share=("move", "mean"),
                                                   **{s: (s, "mean") for s in sp.SHAPES}).reset_index()
    best["best_shape"] = best[sp.SHAPES].idxmax(axis=1)
    best["best_minus_worst"] = best[sp.SHAPES].max(axis=1) - best[sp.SHAPES].min(axis=1)
    best.to_csv(rep / "advisor_best_shape_by_cell.csv", index=False)
    bysize = cell.groupby("size_band")[sp.SHAPES].mean()
    res["mean_outcome_by_shape_and_size"] = bysize.round(4).to_dict(orient="index")
    res["best_shape_share_of_cells"] = best["best_shape"].value_counts(normalize=True).round(4).to_dict()
    res["recommendation_by_current_shape"] = pd.crosstab(A2["current_shape"], A2["recommendation"].where(
        A2["recommendation"] == "STAY", "MOVE_TO_" + A2["target_shape"].fillna(""))).to_dict(orient="index")

    # matching check
    mt = matching_check(adv, D, va, cfg)
    mt.to_csv(rep / "advisor_matching_check.csv", index=False)
    res["matching"] = {"pairs": int(len(mt)), "same_sign_share": float(mt["same_sign"].mean()) if len(mt) else None,
                       "corr_model_vs_matched": float(np.corrcoef(mt["model_gap"], mt["matched_gap"])[0, 1])
                       if len(mt) > 2 else None}

    # placebo: shapes shuffled within NIC-2 x size x capital strata (train rows), refit, re-advise
    Dp = D.copy()
    Dp["shape"] = _strata_shuffle(D, tr, ac["placebo"]["seed"], adv.overlap_meta)
    pl = Advisor(cfg).fit(Dp, tr, None, choose=adv.chosen, measures=[meas])
    pl.overlap, pl.overlap_meta = adv.overlap, adv.overlap_meta
    pv = _advice_summary(pl, D, va)
    pv.pop("frame")
    res["placebo"] = pv

    # sensitivity
    sens = {"main": {**main, "r2": res["validation"][meas]["r2"]}}
    for name, Dx, trx, kw in (
            ("with_wage_features", D, tr, {"with_wage": True}),
            ("exclude_covid_year", D, tr & ~D["_fy"].isin(cfg["split"]["covid_years"]).values, {}),
            ("quartile_cutoffs", None, tr, {})):
        if name == "quartile_cutoffs":
            cq = C.with_overrides(cfg, {"shapes": {"lo_q": 0.25, "hi_q": 0.75, "contract_q": 0.75}})
            from . import pipeline as P_
            base = pd.read_parquet(C.path(cfg, "processed") / "clean.parquet")
            defs_q = sp.fit_definitions(base, cq)
            lab, _ = P_.load_data(cfg)
            keep = lab["output_source"].values == ac["output_source"]
            Dx = D.copy()
            Dx["shape"] = sp.assign_shapes(lab[keep].reset_index(drop=True), defs_q).values
        a2 = Advisor(cfg).fit(Dx, trx, va, choose=adv.chosen, measures=[meas], **kw)
        a2.overlap, a2.overlap_meta = build_overlap(
            Dx[trx], cfg)
        s2 = _advice_summary(a2, Dx, va)
        s2.pop("frame")
        cov = _coverage_one(a2, Dx, va, meas)
        sens[name] = {**s2, "r2": cov["r2"]}
    res["sensitivity"] = sens
    write_json(res, out / "advisor_validation.json")
    pd.DataFrame([{"variant": k, **{kk: v[kk] for kk in ("r2", "move_share", "mean_abs_gain")},
                   "target_mix": v["target_mix"]} for k, v in sens.items()] +
                 [{"variant": "placebo", "r2": np.nan, "move_share": pv["move_share"],
                   "mean_abs_gain": pv["mean_abs_gain"], "target_mix": pv["target_mix"]}]
                 ).to_csv(rep / "advisor_sensitivity.csv", index=False)
    pd.DataFrame(res["validation"]).T.to_csv(rep / "advisor_validation.csv")
    return res


def _coverage_one(adv: Advisor, D: pd.DataFrame, mask: np.ndarray, meas: str) -> dict:
    y = adv.winsor[meas].apply(D["y_" + meas], D["_nic2"])
    idx = np.flatnonzero(mask & y.notna().values)
    p = observed(adv.learners[meas].predict_cf(D.iloc[idx]), D["shape"].iloc[idx])
    return {"r2": float(r2_score(y.iloc[idx], p)), "mae": float(mean_absolute_error(y.iloc[idx], p))}


def lock_path(cfg: dict):
    return _paths(cfg) / "final_test.json"


def stage_test_final(cfg: dict, force: bool = False) -> dict:
    """Refit on train + validation years with the learners chosen on validation; score the test year ONCE."""
    lp = lock_path(cfg)
    if lp.exists() and not force:
        log.warning("advisor test year already used (%s); not touching it again.", lp)
        return read_json(lp)
    adv0 = Advisor.load(_paths(cfg) / "advisor.joblib")
    D, _ = load_inputs(cfg)
    masks = spl.split_masks(D, cfg)
    trva, te = (masks["train"] | masks["valid"]).values, masks["test"].values
    adv = Advisor(cfg).fit(D, trva, None, choose=adv0.chosen, boot=True)
    adv.overlap, adv.overlap_meta = build_overlap(D[trva], cfg)
    test = _coverage(adv, D, te)
    adv_sum = _advice_summary(adv, D, te)
    adv_sum.pop("frame")
    val = read_json(_paths(cfg) / "advisor_validation.json")["validation"] if (
        _paths(cfg) / "advisor_validation.json").exists() else None
    payload = {"touched_at": datetime.now(timezone.utc).isoformat(), "test_years": cfg["split"]["test_years"],
               "refit_on_years": cfg["split"]["train_years"] + cfg["split"]["valid_years"], "chosen": adv.chosen,
               "test": test, "validation": val, "advice_test": adv_sum, "synthetic": bool(cfg.get("_synthetic", False))}
    write_json(payload, lp)
    adv.save(_paths(cfg) / "advisor_final.joblib")
    return payload


# ---------------------------------------------------------------------------------------------------------------
# single record (API / CLI)
WORKER_FIELDS = {"male": "p_male", "female": "p_female", "transgender": "p_trans", "contract": "p_contract",
                 "supervisory": "p_sup", "other": "p_other", "unpaid": "p_unpaid"}


def record_frame(rec: dict, cfg: dict) -> pd.DataFrame:
    r = dict(rec)
    for k, c in WORKER_FIELDS.items():
        r[c] = float(r.pop(k, 0) or 0)
    r["p_direct"] = r["p_male"] + r["p_female"] + r["p_trans"]
    r["p_total_workers"] = r["p_direct"] + r["p_contract"]
    if not r.get("persons"):
        r["persons"] = r["p_total_workers"] + r["p_sup"] + r["p_other"] + r["p_unpaid"]
    r.setdefault("fy", max(cfg["years"]))
    df = pd.DataFrame([r])
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def record_features(rec: dict, cfg: dict, ref: ft.IndustryReference, defs: dict
                    ) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """One record -> (raw frame d, advisor feature frame F, current shape by the frozen rule)."""
    d = record_frame(rec, cfg)
    for c in ("output_value", "input_value", "wages_total", "bonus", "pf", "welfare", "net_open", "gross_open",
              "gross_close", "gross_addition", "dep_year", "export_share", "import_value", "year_initial_production"):
        if c not in d.columns:
            d[c] = np.nan
    shape = sp.assign_shapes(d, defs).iloc[0]
    if shape is None:
        raise ValueError("cannot assign a shape: need at least one production worker (direct or contract)")
    F = ft.build_features(d, ref, cfg)
    F["shape"] = shape
    F["_nic2"], F["_persons"] = d["nic2"].values, d["persons"].values
    return d, F, shape


def advise_record(rec: dict, cfg: dict, adv: Advisor, ref: ft.IndustryReference, mref: MeasureReference,
                  defs: dict) -> dict:
    d, F, shape = record_features(rec, cfg, ref, defs)
    cur = pd.Series([shape])
    st = sp.structure(d).iloc[0]
    by_shape = {}
    for meas in MEASURES:
        o = adv.outcomes(F, meas)
        by_shape[meas] = {s: {"predicted": float(o["point"][0, j]), "interval": [float(o["lo"][0, j]),
                                                                                 float(o["hi"][0, j])]}
                          for j, s in enumerate(sp.SHAPES)}
    A = adv.advise_frame(F, cur).iloc[0]
    meas = cfg["advisor"]["decision_measure"]
    g = adv.gains(F, meas, cur)
    rec_ = decide(shape, g["gain"][0], g["lo"][0], np.array([A[f"n_{s}"] for s in sp.SHAPES]),
                  cfg["advisor"]["min_gain"], cfg["advisor"]["overlap"]["min_n"],
                  cfg["advisor"]["measures"][meas]["label"], A["level"])
    actual = None
    if pd.notna(d["output_value"].iloc[0]):
        actual = {k: (None if pd.isna(v) else float(v)) for k, v in mref.relative(d).iloc[0].items()}
    return {
        "current_shape": shape,
        "structure": {"base_share": float(st["base_share"]), "contract_share": float(st["contract_share"])},
        "decision_measure": meas,
        "predicted_outcomes_by_shape": by_shape,
        "gain_vs_current": {s: {"gain": float(g["gain"][0, j]), "interval": [float(g["lo"][0, j]),
                                                                             float(g["hi"][0, j])]}
                            for j, s in enumerate(sp.SHAPES)},
        "recommendation": rec_["recommendation"] if rec_["recommendation"] == "STAY" else "MOVE_TO",
        "target_shape": rec_["target_shape"],
        "reasons": rec_["reasons"],
        "n_comparable_by_shape": {s: int(A[f"n_{s}"]) for s in sp.SHAPES},
        "comparison_level": A["level"],
        "observed_measures": actual,
        "measures": cfg["advisor"]["measures"],
        "caveats": CAVEATS,
    }
