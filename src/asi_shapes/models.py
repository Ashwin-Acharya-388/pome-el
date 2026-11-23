"""Preprocessing, candidate models and the selection rule."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .features import categorical_of, numeric_of

try:  # optional
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False

COMPLEXITY = {"baseline": 0, "logit": 1, "tree": 2, "rf": 3, "gb": 4}


class GroupWinsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric columns to [lo, hi] quantiles of their NIC-2 group (fitted on training rows only).
    Groups smaller than min_group_n use the global quantiles."""

    def __init__(self, cols=None, group_col="winsor_group", lo=0.01, hi=0.99, min_group_n=200):
        self.cols, self.group_col, self.lo, self.hi, self.min_group_n = cols, group_col, lo, hi, min_group_n

    def fit(self, X: pd.DataFrame, y=None):
        cols = list(self.cols or [])
        self.bounds_ = {}
        self.global_ = {c: (X[c].quantile(self.lo), X[c].quantile(self.hi)) for c in cols}
        for g, sub in X.groupby(self.group_col):
            if len(sub) >= self.min_group_n:
                self.bounds_[g] = {c: (sub[c].quantile(self.lo), sub[c].quantile(self.hi)) for c in cols}
        return self

    def transform(self, X: pd.DataFrame):
        X = X.copy()
        g = X[self.group_col]
        for c in list(self.cols or []):
            glo, ghi = self.global_[c]
            lo = g.map({k: v[c][0] for k, v in self.bounds_.items()}).astype(float).fillna(glo)
            hi = g.map({k: v[c][1] for k, v in self.bounds_.items()}).astype(float).fillna(ghi)
            X[c] = X[c].astype(float).clip(lower=lo, upper=hi)
        return X


def make_preprocessor(cols: list[str], cfg: dict, scale: bool) -> Pipeline:
    num, cat = numeric_of(cols, cfg), categorical_of(cols, cfg)
    wz = cfg["features"]["winsor"]
    steps = []
    num_pipe = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_pipe.append(("sc", StandardScaler()))
    transformers = []
    if num:
        transformers.append(("num", Pipeline(num_pipe), num))
    if cat:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False))]), cat))
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    wins = GroupWinsorizer(cols=num, lo=wz["lo"], hi=wz["hi"], min_group_n=wz["min_group_n"])
    steps = [("winsor", wins), ("ct", ct)] if num else [("ct", ct)]
    return Pipeline(steps)


def _gb(cfg: dict, seed: int, class_weight=None, params: dict | None = None, n_jobs: int = 2):
    p = {**cfg["model"]["gb"], **(params or {})}
    if HAS_LGBM:
        return LGBMClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                              num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
                              subsample=p.get("subsample", 0.8), subsample_freq=1,
                              colsample_bytree=p.get("colsample_bytree", 0.8), reg_lambda=p.get("reg_lambda", 0.0),
                              class_weight=class_weight, random_state=seed, n_jobs=n_jobs, verbose=-1)
    return HistGradientBoostingClassifier(max_iter=p["n_estimators"], learning_rate=p["learning_rate"],
                                          max_leaf_nodes=p["num_leaves"], class_weight=class_weight,
                                          random_state=seed)


def make_model(name: str, cols: list[str], cfg: dict, seed: int | None = None, class_weight=None,
               params: dict | None = None, n_jobs: int = 2) -> Pipeline:
    """class_weight / params / n_jobs default to the official settings (no class weights)."""
    seed = cfg["seed"] if seed is None else seed
    mc = cfg["model"]
    if name == "baseline":
        est, scale = DummyClassifier(strategy="prior"), False
    elif name == "logit":
        est, scale = LogisticRegression(max_iter=600, C=1.0, class_weight=class_weight), True
    elif name == "tree":
        est, scale = DecisionTreeClassifier(max_depth=mc["tree"]["max_depth"], class_weight=class_weight,
                                            min_samples_leaf=mc["tree"]["min_samples_leaf"], random_state=seed), False
    elif name == "rf":
        r = mc["rf"]
        est, scale = RandomForestClassifier(n_estimators=r["n_estimators"], min_samples_leaf=r["min_samples_leaf"],
                                            max_depth=r["max_depth"], n_jobs=n_jobs, class_weight=class_weight,
                                            random_state=seed), False
    elif name == "gb":
        est, scale = _gb(cfg, seed, class_weight, params, n_jobs), False
    else:
        raise ValueError(name)
    return Pipeline([("prep", make_preprocessor(cols, cfg, scale)), ("clf", est)])


def pick_by_rule(scores: dict[str, float], tolerance: float) -> str:
    """Simplest model whose macro-F1 is within `tolerance` of the best (baseline is never picked)."""
    cand = {k: v for k, v in scores.items() if k != "baseline"}
    best = max(cand.values())
    ok = [k for k, v in cand.items() if v >= best - tolerance]
    return sorted(ok, key=lambda k: COMPLEXITY[k])[0]


def feature_names(model: Pipeline) -> list[str]:
    return list(model.named_steps["prep"].named_steps["ct"].get_feature_names_out())
