"""Explanations: permutation importance, partial dependence, SHAP (optional), logit coefficients, tree rulebook."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import export_text

from .evaluate import align_proba
from .models import feature_names
from .shapes import SHAPES
from .utils import log


def permutation_importance(model, X: pd.DataFrame, y: pd.Series, cols: list[str], n_repeats: int = 3,
                           n: int = 20000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if len(X) > n:
        sel = rng.choice(len(X), n, replace=False)
        X, y = X.iloc[sel].reset_index(drop=True), y.iloc[sel].reset_index(drop=True)
    classes = [str(c) for c in model.named_steps["clf"].classes_]
    base = f1_score(y, np.array(classes)[model.predict_proba(X).argmax(1)], average="macro")
    rows = []
    for c in cols:
        drops = []
        for r in range(n_repeats):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].values)
            if c == "nic2":
                Xp["winsor_group"] = Xp["nic2"]
            pred = np.array(classes)[model.predict_proba(Xp).argmax(1)]
            drops.append(base - f1_score(y, pred, average="macro"))
        rows.append({"feature": c, "macro_f1_drop": float(np.mean(drops)), "sd": float(np.std(drops))})
    out = pd.DataFrame(rows).sort_values("macro_f1_drop", ascending=False).reset_index(drop=True)
    out.attrs["baseline_macro_f1"] = float(base)
    return out


def partial_dependence(model, X: pd.DataFrame, feature: str, points: int = 12, n: int = 5000, seed: int = 0) -> dict:
    sub = X.sample(min(n, len(X)), random_state=seed).reset_index(drop=True)
    classes = [str(c) for c in model.named_steps["clf"].classes_]
    grid = np.unique(np.nanquantile(sub[feature].astype(float), np.linspace(0.05, 0.95, points)))
    curves = {c: [] for c in classes}
    for g in grid:
        Xg = sub.copy()
        Xg[feature] = g
        p = model.predict_proba(Xg).mean(axis=0)
        for c, v in zip(classes, p):
            curves[c].append(float(v))
    return {"feature": feature, "grid": [float(g) for g in grid], "mean_probability": curves}


def shap_summary(model, X: pd.DataFrame, n: int = 2000, seed: int = 0) -> dict | None:
    try:
        import shap
        est = model.named_steps["clf"]
        sub = X.sample(min(n, len(X)), random_state=seed)
        Z = model.named_steps["prep"].transform(sub)
        names = feature_names(model)
        sv = shap.TreeExplainer(est).shap_values(Z)
        classes = [str(c) for c in est.classes_]
        arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
        if arr.ndim == 3 and arr.shape[1] == len(classes) and arr.shape[2] == len(names):
            arr = arr.transpose(0, 2, 1)
        mean_abs = np.abs(arr).mean(axis=0)  # features x classes
        return {"features": names, "classes": classes,
                "mean_abs_shap": {c: [float(v) for v in mean_abs[:, j]] for j, c in enumerate(classes)}}
    except Exception as e:  # shap missing or model type unsupported
        log.warning("SHAP skipped: %s", e)
        return None


def logit_coefficients(model) -> dict:
    est = model.named_steps["clf"]
    names = feature_names(model)
    return {"features": names, "classes": [str(c) for c in est.classes_],
            "coef": {str(c): [float(v) for v in est.coef_[i]] for i, c in enumerate(est.classes_)}}


def tree_rulebook(model, max_depth: int = 4) -> str:
    return export_text(model.named_steps["clf"], feature_names=feature_names(model), max_depth=max_depth)
