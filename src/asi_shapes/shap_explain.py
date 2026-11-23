"""SHAP explanations for the web app (TreeExplainer on the fitted LightGBM models).

Three explanations per factory:
  1. outcome  - why the advisor predicts this value added per person for the factory as it is now
  2. gap      - why the recommended (or best alternative) shape differs from the current one FOR THIS FACTORY.
                SHAP values are additive, so gap = sum over inputs of [phi(target shape) - phi(current shape)];
                the "shape" row is the shape's own part, the other rows show how the factory's characteristics
                make the difference bigger or smaller (interactions).
  3. classifier - which characteristics push the shape classifier toward each shape.
One-hot and missing-indicator columns are summed back to the original input they came from.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import shapes as sp

LABELS = {
    "log_persons": "Size (persons engaged)", "rel_cap_pp": "Capital per person vs industry",
    "investment_rate": "Investment rate (additions / opening assets)", "pm_share": "Plant & machinery share of assets",
    "it_share": "Computers & software share of assets", "pm_invest_rate": "Plant & machinery investment rate",
    "rel_kwh_pp": "Electricity use per person vs industry", "basic_input_share": "Basic items share of inputs",
    "import_share": "Imported share of inputs", "export_share": "Export share of output", "age": "Factory age",
    "year_index": "Survey year (years since 2016-17)", "state_rel_wage": "State wage level vs national",
    "state_rel_size": "State typical factory size vs national", "nic2": "Industry (NIC 2-digit)",
    "type_of_org": "Type of organisation", "foreign_share": "Foreign share capital", "iso_cert": "ISO certification",
    "rd_unit": "R&D unit", "rural_urban": "Rural / urban", "shape": "Workforce shape",
    "rel_output_pp": "Output per person vs industry", "rel_wage_pp": "Labour cost per person vs industry",
    "labour_cost_share": "Labour cost share of output", "dep_rate": "Depreciation rate",
    "input_share": "Inputs / output", "formal_training": "Formal training",
}
_cache: dict = {}


def _explainer(model):
    import shap
    k = id(model)
    if k not in _cache:
        _cache[k] = shap.TreeExplainer(model)
    return _cache[k]


def _orig_names(names: list[str], cat_cols: list[str]) -> list[str]:
    out = []
    for n in names:
        if n.startswith("missingindicator_"):
            out.append(n[len("missingindicator_"):])
            continue
        hit = next((c for c in sorted(cat_cols, key=len, reverse=True) if n == c or n.startswith(c + "_")), None)
        out.append(hit or n)
    return out


def _grouped(pipe, X: pd.DataFrame, cols: list[str], cat_cols: list[str], est_key: str, cls: int | None = None):
    import shap  # noqa: F401
    prep = pipe.named_steps["prep"]
    Z = prep.transform(X)
    names = list(prep.named_steps["ct"].get_feature_names_out())
    est = pipe.named_steps[est_key]
    ex = _explainer(est)
    sv = ex.shap_values(Z)
    base = ex.expected_value
    if cls is not None:
        if isinstance(sv, list):
            sv = sv[cls]
        elif np.ndim(sv) == 3:
            sv = sv[:, :, cls]
        base = np.atleast_1d(base)[cls]
    base = float(np.atleast_1d(base)[0])
    orig = _orig_names(names, cat_cols)
    df = pd.DataFrame(np.asarray(sv), columns=orig)
    return base, df.T.groupby(level=0).sum().T


def _display(F: pd.DataFrame, c: str):
    if c not in F.columns:
        return None
    v = F[c].iloc[0]
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 4)
    return str(v)


def _table(contrib: pd.Series, F: pd.DataFrame, top: int) -> list[dict]:
    s = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
    rows = [{"feature": c, "label": LABELS.get(c, c), "value": _display(F, c), "shap": float(v)}
            for c, v in s.head(top).items()]
    rest = float(s.iloc[top:].sum()) if len(s) > top else 0.0
    if len(s) > top:
        rows.append({"feature": "_other", "label": f"{len(s) - top} other inputs", "value": None, "shap": rest})
    return rows


def explain_advice(adv, F: pd.DataFrame, current: str, target: str, cfg: dict, top: int = 10) -> dict:
    """F: one-row advisor frame (features + shape). target: recommended or best alternative shape."""
    meas = cfg["advisor"]["decision_measure"]
    L = adv.learners[meas]
    cat = list(cfg["advisor"]["categorical"]) + ["shape"]
    out = {"measure": meas, "measure_label": cfg["advisor"]["measures"][meas]["label"], "learner": L.kind,
           "current_shape": current, "target_shape": target}
    def x_for(s):
        X = F[L.cols + ["winsor_group"]].copy()
        if "shape" in L.cols:
            X["shape"] = s
        return X
    if L.kind == "s_learner":
        m = L.models["all"]
        b0, c0 = _grouped(m, x_for(current), L.cols, cat, "reg")
        b1, c1 = _grouped(m, x_for(target), L.cols, cat, "reg")
    else:
        b0, c0 = _grouped(L.models[current], x_for(current), L.cols, cat, "reg")
        b1, c1 = _grouped(L.models[target], x_for(target), L.cols, cat, "reg")
    c0, c1 = c0.iloc[0], c1.reindex(columns=c0.columns.union(c1.columns), fill_value=0.0).iloc[0]
    c0 = c0.reindex(c1.index, fill_value=0.0)
    out["outcome"] = {"base_value": b0, "prediction": float(b0 + c0.sum()), "contributions": _table(c0, F, top),
                      "note": "Base value = average prediction over the training data; each bar moves the prediction "
                              "up or down from it. Units: the decision measure (relative to the industry-year median)."}
    diff = c1 - c0
    gap_rows = _table(diff, F, top)
    if L.kind != "s_learner":
        gap_rows.insert(0, {"feature": "_base", "label": "Difference between the shape models' averages",
                            "value": None, "shap": float(b1 - b0)})
    out["gap"] = {"gap": float(b1 + c1.sum() - (b0 + c0.sum())), "contributions": gap_rows,
                  "note": f"Why {target} is predicted to differ from {current} for this factory. 'Workforce shape' is "
                          "the shape's own part; the other rows show how this factory's characteristics enlarge or "
                          "shrink the difference."}
    return out


def explain_classifier(model, feats: pd.DataFrame, cols: list[str], cfg: dict, top: int = 8) -> dict:
    X = feats[cols + ["winsor_group"]]
    proba = model.predict_proba(X)[0]
    classes = [str(c) for c in model.named_steps["clf"].classes_]
    cat = [c for c in cols if c in cfg["features"]["categorical"] or c == "formal_training"]
    out = {"probabilities": {c: float(p) for c, p in zip(classes, proba)}}
    k = int(np.argmax(proba))
    out["predicted"] = classes[k]
    per = {}
    for i, c in enumerate(classes):
        base, df = _grouped(model, X, cols, cat, "clf", cls=i)
        per[c] = {"base_value": base, "contributions": _table(df.iloc[0], feats, top)}
    out["by_shape"] = per
    out["note"] = ("SHAP values of the shape classifier (log-odds units). The classifier never sees worker counts; it "
                   "shows which shape factories with these characteristics usually have.")
    return out


def global_advisor_importance(adv, D: pd.DataFrame, cfg: dict, n: int = 2000, seed: int = 0) -> dict:
    meas = cfg["advisor"]["decision_measure"]
    L = adv.learners[meas]
    cat = list(cfg["advisor"]["categorical"]) + ["shape"]
    sub = D.sample(min(n, len(D)), random_state=seed)
    if L.kind == "s_learner":
        _, df = _grouped(L.models["all"], sub[L.cols + ["winsor_group"]], L.cols, cat, "reg")
    else:
        df = pd.concat([_grouped(L.models[s], sub[L.cols + ["winsor_group"]], L.cols, cat, "reg")[1]
                        for s in L.models]).fillna(0.0)
    imp = df.abs().mean().sort_values(ascending=False)
    shape_mean = {}
    if "shape" in df.columns:
        for s in sp.SHAPES:
            m = (sub["shape"].values == s)
            if m.any():
                shape_mean[s] = float(df.loc[m, "shape"].mean())
    return {"measure": meas, "n": int(len(sub)),
            "mean_abs_shap": [{"feature": c, "label": LABELS.get(c, c), "value": float(v)} for c, v in imp.items()],
            "mean_shape_contribution_by_actual_shape": shape_mean}
