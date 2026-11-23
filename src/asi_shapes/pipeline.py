"""Orchestration of every stage. Each function reads and writes files so stages can be re-run independently."""
from __future__ import annotations

import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import benchmark as bm
from . import clean as clean_mod
from . import config as C
from . import evaluate as ev
from . import explain as ex
from . import features as ft
from . import harmonise as hm
from . import models as md
from . import shapes as sp
from . import split as spl
from . import synthetic as syn
from .utils import log, read_json, stable_hash, write_json

PRED_COLS = ["fy", "factory_id", "multiplier"]


# ---------------------------------------------------------------------------------------------------------------
def synthetic_cfg(cfg: dict) -> dict:
    """Config whose data/artifacts/reports live under runs/synthetic so real and synthetic work never mix."""
    root = Path(cfg["_root"]) / "runs" / "synthetic"
    out = C.with_overrides(cfg, {"paths": {k: str(root / v) for k, v in
                                           {"raw": "data/raw", "interim": "data/interim", "processed": "data/processed",
                                            "artifacts": "artifacts", "reports": "reports"}.items()}})
    for k in ("column_overrides", "crosswalk", "staff_crosswalk"):
        out["paths"][k] = str(C.path(cfg, k))
    out["_root"] = cfg["_root"]
    out["_synthetic"] = True
    return out


def _p(cfg: dict, key: str, name: str) -> Path:
    return C.ensure(cfg, key) / name


# ---------------------------------------------------------------------------------------------------------------
def stage_harmonise(cfg: dict) -> pd.DataFrame:
    return hm.harmonise_all(cfg)


def stage_clean(cfg: dict) -> pd.DataFrame:
    allt = pd.read_parquet(_p(cfg, "interim", "harmonised_all.parquet"))
    out, _ = clean_mod.clean(allt, cfg)
    out.to_parquet(_p(cfg, "processed", "clean.parquet"), index=False)
    return out


def stage_freeze(cfg: dict, force: bool = False) -> dict:
    df = pd.read_parquet(_p(cfg, "processed", "clean.parquet"))
    try:
        return sp.freeze_definitions(df, cfg, force=force)
    except FileExistsError:
        log.info("definitions already frozen - reusing (use --force to refit)")
        return sp.load_definitions(cfg)


def structure_columns(df: pd.DataFrame) -> pd.DataFrame:
    st = sp.structure(df)
    st["span_log"] = np.log1p(st["span"])
    den = st["base"] + df["p_sup"] + df["p_other"]
    st["sup_share"] = (df["p_sup"] / den).where(den > 0)
    return st


def stage_label(cfg: dict) -> pd.DataFrame:
    df = pd.read_parquet(_p(cfg, "processed", "clean.parquet"))
    defs = sp.load_definitions(cfg)
    lab = pd.concat([df, structure_columns(df)], axis=1)
    lab["shape"] = sp.assign_shapes(df, defs)
    lab["automation_stage"] = sp.automation_stage(df, defs, cfg)
    lab = lab[lab["shape"].notna()].reset_index(drop=True)
    ref = ft.IndustryReference.fit(lab, cfg)
    write_json(ref.to_dict(), _p(cfg, "artifacts", "industry_reference.json"))
    feats = ft.build_features(lab, ref, cfg)
    feats.insert(0, "factory_id", lab["factory_id"].values)
    lab.to_parquet(_p(cfg, "processed", "labelled.parquet"), index=False)
    feats.to_parquet(_p(cfg, "processed", "features.parquet"), index=False)
    log.info("labelled %d factories; shape mix: %s", len(lab), lab["shape"].value_counts(normalize=True).round(3).to_dict())
    return lab


def load_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    lab = pd.read_parquet(_p(cfg, "processed", "labelled.parquet"))
    feats = pd.read_parquet(_p(cfg, "processed", "features.parquet"))
    assert (lab["factory_id"].values == feats["factory_id"].values).all(), "labelled/features out of sync"
    return lab, feats


# ---------------------------------------------------------------------------------------------------------------
def _fit_eval(cfg: dict, lab: pd.DataFrame, feats: pd.DataFrame, cols: list[str], name: str, tr: np.ndarray,
              va: np.ndarray, y: pd.Series | None = None, seed: int | None = None):
    y = lab["shape"] if y is None else y
    ft.assert_no_leakage(cols)
    idx = spl.cap_rows(np.flatnonzero(tr), y, cfg["model"]["max_train_rows"], cfg["seed"]) \
        if tr.dtype == bool else spl.cap_rows(tr, y, cfg["model"]["max_train_rows"], cfg["seed"])
    X = feats[cols + ["winsor_group"]]
    model = md.make_model(name, cols, cfg, seed)
    model.fit(X.iloc[idx], y.iloc[idx])
    vidx = np.flatnonzero(va)
    proba, classes = ev.predict_frame(model, X.iloc[vidx])
    p = ev.align_proba(proba, classes)
    m = ev.metrics(y.iloc[vidx], p, sp.SHAPES, lab["multiplier"].iloc[vidx].values)
    return model, m


def stage_train(cfg: dict) -> dict:
    lab, feats = load_data(cfg)
    cols = ft.feature_sets(cfg)["all"]
    masks = spl.split_masks(lab, cfg)
    tr, va = masks["train"].values, masks["valid"].values
    out_dir = C.ensure(cfg, "artifacts") / "models"
    out_dir.mkdir(exist_ok=True)
    val_metrics, cv_metrics, fitted = {}, {}, {}
    for name in cfg["model"]["candidates"]:
        model, m = _fit_eval(cfg, lab, feats, cols, name, tr, va)
        val_metrics[name] = m
        fitted[name] = model
        joblib.dump(model, out_dir / f"{name}.joblib")
        log.info("%-8s valid macro-F1 %.3f  log-loss %.3f  ECE %.3f", name, m["macro_f1"], m["log_loss"], m["ece"])
        cv_metrics[name] = _state_cv(cfg, lab, feats, cols, name, tr)
    scores = {k: v["macro_f1"] for k, v in val_metrics.items()}
    rule_pick = md.pick_by_rule(scores, cfg["model"]["tolerance"])
    serving = rule_pick if cfg["model"]["serving"] == "auto" else cfg["model"]["serving"]
    joblib.dump(fitted[serving], out_dir / "serving.joblib")
    defs = sp.load_definitions(cfg)
    classes_mix = lab.loc[tr, "shape"].value_counts(normalize=True).round(4).to_dict()
    card = {
        "created": datetime.now(timezone.utc).isoformat(), "serving_model": serving, "rule_pick": rule_pick,
        "rule": f"simplest model within {cfg['model']['tolerance']} macro-F1 of the best on validation",
        "validation_macro_f1": scores, "features": cols, "classes": sp.SHAPES,
        "train_years": cfg["split"]["train_years"], "valid_years": cfg["split"]["valid_years"],
        "test_years": cfg["split"]["test_years"], "definitions_hash": defs["hash"],
        "train_class_mix": classes_mix, "gradient_boosting_backend": "lightgbm" if md.HAS_LGBM else "sklearn-hist",
        "synthetic": bool(cfg.get("_synthetic", False)),
        "intended_use": "Predict which workforce shape a factory's characteristics are associated with.",
        "not_for": ["causal claims about automation", "individual hiring or firing decisions",
                    "service-sector firms (ASI covers factories only)"],
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__}}
    write_json(val_metrics, _p(cfg, "artifacts", "validation_metrics.json"))
    write_json(cv_metrics, _p(cfg, "artifacts", "cv_metrics.json"))
    write_json(card, _p(cfg, "artifacts", "model_card.json"))
    return {"validation": val_metrics, "cv": cv_metrics, "card": card}


def _state_cv(cfg: dict, lab: pd.DataFrame, feats: pd.DataFrame, cols: list[str], name: str, tr: np.ndarray) -> dict:
    idx = spl.cap_rows(np.flatnonzero(tr), lab["shape"], cfg["model"]["cv_rows"], cfg["seed"] + 1)
    sub_l, sub_f = lab.iloc[idx].reset_index(drop=True), feats.iloc[idx].reset_index(drop=True)
    f1s = []
    for a, b in spl.state_cv(sub_l["state"], cfg["model"]["cv_folds"]):
        m = md.make_model(name, cols, cfg)
        X = sub_f[cols + ["winsor_group"]]
        m.fit(X.iloc[a], sub_l["shape"].iloc[a])
        proba, classes = ev.predict_frame(m, X.iloc[b])
        f1s.append(ev.metrics(sub_l["shape"].iloc[b], ev.align_proba(proba, classes), sp.SHAPES)["macro_f1"])
    return {"folds": len(f1s), "macro_f1_mean": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s))}


# ---------------------------------------------------------------------------------------------------------------
def stage_ablate(cfg: dict) -> pd.DataFrame:
    lab, feats = load_data(cfg)
    fsets = ft.feature_sets(cfg)
    masks = spl.split_masks(lab, cfg)
    tr, va = masks["train"].values, masks["valid"].values
    rows = []

    def add(name, m, note=""):
        rows.append({"variant": name, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "log_loss": m["log_loss"],
                     "ece": m["ece"], "n_valid": m["n"], "note": note})
        log.info("ablation %-26s macro-F1 %.3f", name, m["macro_f1"])

    for v in ("all", "automation_only", "no_wage", "no_year"):
        _, m = _fit_eval(cfg, lab, feats, fsets[v], "gb", tr, va)
        add(v, m)
    # formal training exists only from 2020-21, so compare on the same rows
    has = (feats["formal_training"] != "missing").values
    if (tr & has).sum() > 2000 and (va & has).sum() > 500:
        _, m0 = _fit_eval(cfg, lab, feats, fsets["all"], "gb", tr & has, va & has)
        _, m1 = _fit_eval(cfg, lab, feats, fsets["plus_formal_training"], "gb", tr & has, va & has)
        add("all (formal-training years only)", m0, "same rows as next line")
        add("plus_formal_training", m1, "rows with the variable only")
    else:
        rows.append({"variant": "plus_formal_training", "note": "skipped: too few rows with the variable"})
    covid = cfg["split"]["covid_years"]
    tr2 = tr & ~lab["fy"].isin(covid).values
    _, m = _fit_eval(cfg, lab, feats, fsets["all"], "gb", tr2, va)
    add("exclude_covid_years", m, f"train without {covid}")
    # quartile cut-offs: relabel with different frozen definitions (in memory only)
    cq = C.with_overrides(cfg, {"shapes": {"lo_q": 0.25, "hi_q": 0.75, "contract_q": 0.75}})
    base = pd.read_parquet(_p(cfg, "processed", "clean.parquet"))
    defs_q = sp.fit_definitions(base, cq)
    y_q = sp.assign_shapes(lab, defs_q)
    _, m = _fit_eval(cfg, lab, feats, fsets["all"], "gb", tr, va, y=y_q)
    add("quartile_cutoffs", m, "labels redefined with 25/75 percentiles; not comparable in level")
    out = pd.DataFrame(rows)
    out.to_csv(_p(cfg, "reports", "ablations.csv"), index=False)
    write_json(out.to_dict(orient="records"), _p(cfg, "artifacts", "ablations.json"))
    return out


# ---------------------------------------------------------------------------------------------------------------
def load_models(cfg: dict) -> dict:
    d = C.path(cfg, "artifacts") / "models"
    return {p.stem: joblib.load(p) for p in d.glob("*.joblib")}


def stage_explain(cfg: dict) -> dict:
    lab, feats = load_data(cfg)
    cols = ft.feature_sets(cfg)["all"]
    models = load_models(cfg)
    serving = models["serving"]
    va = spl.split_masks(lab, cfg)["valid"].values
    Xv, yv = feats[va].reset_index(drop=True), lab.loc[va, "shape"].reset_index(drop=True)
    imp = ex.permutation_importance(serving, Xv, yv, cols)
    nums = [c for c in imp["feature"] if c in ft.numeric_of(cols, cfg)][:5]
    pdp = {f: ex.partial_dependence(serving, Xv, f) for f in nums}
    out = {"permutation_importance": imp.to_dict(orient="records"),
           "baseline_macro_f1_for_importance": imp.attrs.get("baseline_macro_f1"), "partial_dependence": pdp,
           "shap": ex.shap_summary(serving, Xv)}
    if "logit" in models:
        out["logit"] = ex.logit_coefficients(models["logit"])
    if "tree" in models:
        _p(cfg, "reports", "tree_rulebook.txt").write_text(ex.tree_rulebook(models["tree"]))
    out["cluster_check"] = ev.cluster_check(lab, lab["shape"], cfg["seed"])
    sc = lab.groupby(["automation_stage", "shape"]).size().unstack(fill_value=0)
    out["shape_by_stage_share"] = (sc.div(sc.sum(axis=1), axis=0)).round(4).reset_index().to_dict(orient="records")
    write_json(out, _p(cfg, "artifacts", "importance.json"))
    imp.to_csv(_p(cfg, "reports", "permutation_importance.csv"), index=False)
    return out


def peer_frame(lab: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    d = lab[["fy", "nic2", "persons", "shape", "multiplier"]].copy()
    for c in bm.METRICS:
        d[c] = feats[c].values
    return d


def stage_benchmark(cfg: dict) -> pd.DataFrame:
    lab, feats = load_data(cfg)
    tab, meta = bm.build_peer_table(peer_frame(lab, feats), cfg)
    tab.to_csv(_p(cfg, "artifacts", "peer_benchmark.csv"), index=False)
    write_json(meta, _p(cfg, "artifacts", "peer_benchmark_meta.json"))
    return tab


def stage_migration(cfg: dict) -> dict:
    lab, _ = load_data(cfg)
    rows = []
    for fy, g in lab.groupby("fy"):
        w = g.groupby("shape")["multiplier"].sum()
        u = g["shape"].value_counts()
        for s in sp.SHAPES:
            rows.append({"year": cfg["year_labels"][int(fy)], "fy": int(fy), "shape": s, "n": int(u.get(s, 0)),
                         "share_unweighted": float(u.get(s, 0) / len(g)),
                         "share_weighted": float(w.get(s, 0.0) / w.sum())})
    mig = pd.DataFrame(rows)
    mig.to_csv(_p(cfg, "artifacts", "migration.csv"), index=False)
    st = lab.groupby(["fy", "automation_stage"])["multiplier"].sum().unstack(fill_value=0.0)
    stage_mix = st.div(st.sum(axis=1), axis=0).round(4)
    stage_mix.to_csv(_p(cfg, "artifacts", "automation_stage_mix.csv"))
    note = ("Repeated cross-sections: no factory can be followed across years in the public files, "
            "so these are shifts in the mix of shapes, not factories moving between shapes.")
    write_json({"shape_mix": mig.to_dict(orient="records"), "stage_mix": stage_mix.reset_index().to_dict(orient="records"),
                "note": note}, _p(cfg, "artifacts", "migration.json"))
    return {"table": mig, "note": note}


# ---------------------------------------------------------------------------------------------------------------
def stage_test_final(cfg: dict, force: bool = False) -> dict | None:
    if spl.test_is_locked(cfg) and not force:
        log.warning("test set already used (%s); not touching it again. Use --force to overwrite deliberately.",
                    spl.lock_path(cfg))
        return spl.read_lock(cfg)
    lab, feats = load_data(cfg)
    card = read_json(C.path(cfg, "artifacts") / "model_card.json")
    cols = card["features"]
    masks = spl.split_masks(lab, cfg)
    trva = (masks["train"] | masks["valid"]).values
    te = masks["test"].values
    model, m = _fit_eval(cfg, lab, feats, cols, card["serving_model"], trva, te)
    out_dir = C.ensure(cfg, "artifacts") / "models"
    joblib.dump(model, out_dir / "final.joblib")
    val = read_json(C.path(cfg, "artifacts") / "validation_metrics.json")[card["serving_model"]]
    payload = {"touched_at": datetime.now(timezone.utc).isoformat(), "model": card["serving_model"],
               "refit_on_years": cfg["split"]["train_years"] + cfg["split"]["valid_years"],
               "test_years": cfg["split"]["test_years"], "test": m,
               "validation_macro_f1": val["macro_f1"], "test_minus_validation_macro_f1": m["macro_f1"] - val["macro_f1"],
               "definitions_hash": card["definitions_hash"], "synthetic": bool(cfg.get("_synthetic", False))}
    spl.write_lock(cfg, payload)
    log.info("FINAL TEST macro-F1 %.3f (valid %.3f)", m["macro_f1"], val["macro_f1"])
    return payload


def stage_manifest(cfg: dict) -> dict:
    art = C.path(cfg, "artifacts")
    man = {"created": datetime.now(timezone.utc).isoformat(), "synthetic": bool(cfg.get("_synthetic", False)),
           "config_hash": stable_hash({k: v for k, v in cfg.items() if not k.startswith("_")}),
           "python": sys.version.split()[0], "sklearn": sklearn.__version__, "pandas": pd.__version__,
           "files": sorted(str(p.relative_to(art)) for p in art.rglob("*") if p.is_file())}
    if (art / "definitions.json").exists():
        man["definitions_hash"] = read_json(art / "definitions.json")["hash"]
    for nm, path in (("harmonised", "interim/harmonised_all.parquet"), ("labelled", "processed/labelled.parquet")):
        p = C.path(cfg, path.split("/")[0]) / path.split("/")[1]
        if p.exists():
            man[f"rows_{nm}"] = int(len(pd.read_parquet(p, columns=["fy"])))
    write_json(man, art / "manifest.json")
    return man


def run_all(cfg: dict, synthetic: bool = False, n_per_year: int | None = None, force: bool = False,
            fresh: bool = False) -> dict:
    if synthetic:
        if not cfg.get("_synthetic"):
            cfg = synthetic_cfg(cfg)
        root = C.path(cfg, "raw").parents[1]
        if fresh and root.exists():
            shutil.rmtree(root)
        syn.generate(cfg, n_per_year=n_per_year)
        force = True
    stage_harmonise(cfg)
    stage_clean(cfg)
    stage_freeze(cfg, force=force)
    stage_label(cfg)
    tr = stage_train(cfg)
    stage_ablate(cfg)
    stage_explain(cfg)
    stage_benchmark(cfg)
    stage_migration(cfg)
    final = stage_test_final(cfg, force=force)
    man = stage_manifest(cfg)
    return {"train": tr, "final": final, "manifest": man, "cfg": cfg}
