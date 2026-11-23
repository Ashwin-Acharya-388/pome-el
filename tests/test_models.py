import numpy as np
import pandas as pd
import pytest

from asi_shapes import config as C
from asi_shapes import evaluate as ev
from asi_shapes import features as ft
from asi_shapes import models as md
from asi_shapes import shapes as sp


def test_pick_by_rule_prefers_simple_within_tolerance():
    s = {"baseline": 0.15, "logit": 0.40, "tree": 0.33, "rf": 0.405, "gb": 0.41}
    assert md.pick_by_rule(s, 0.01) == "logit"        # logit within 0.01 of the best (gb) and simplest
    assert md.pick_by_rule(s, 0.001) == "gb"
    assert md.pick_by_rule({"baseline": 0.9, "tree": 0.3, "gb": 0.31}, 0.05) == "tree"   # baseline never picked


def test_group_winsorizer_clips_within_group_and_uses_train_bounds():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"v": np.r_[rng.normal(0, 1, 500), rng.normal(100, 1, 500)],
                      "winsor_group": ["a"] * 500 + ["b"] * 500})
    w = md.GroupWinsorizer(cols=["v"], lo=0.01, hi=0.99, min_group_n=100).fit(X)
    test = pd.DataFrame({"v": [1000.0, -1000.0, 1000.0], "winsor_group": ["a", "a", "b"]})
    out = w.transform(test)
    assert out["v"].iloc[0] < 5 and out["v"].iloc[1] > -5          # group a clipped to its own range
    assert 95 < out["v"].iloc[2] < 110                              # group b clipped to its own range
    unknown = w.transform(pd.DataFrame({"v": [1e6], "winsor_group": ["zzz"]}))
    assert unknown["v"].iloc[0] < 200                               # falls back to global bounds


def test_metrics_perfect_and_calibration():
    y = pd.Series(["pyramid", "column", "diamond", "contract_hollow"] * 5)
    proba = np.eye(4)[y.map({c: i for i, c in enumerate(sp.SHAPES)}).values]
    m = ev.metrics(y, proba, sp.SHAPES)
    assert m["macro_f1"] == 1.0 and m["accuracy"] == 1.0 and m["ece"] == 0.0 and m["brier"] == 0.0
    uni = np.full((20, 4), 0.25)
    mu = ev.metrics(y, uni, sp.SHAPES)
    assert abs(mu["log_loss"] - np.log(4)) < 1e-9 and abs(mu["brier"] - 0.75) < 1e-9


def test_align_proba_reorders_and_pads():
    p = np.array([[0.1, 0.9]])
    out = ev.align_proba(p, ["diamond", "pyramid"])
    assert out.tolist() == [[0.9, 0.0, 0.1, 0.0]]


def test_every_candidate_trains_and_predicts(run):
    cfg = run["cfg"]
    lab = pd.read_parquet(C.path(cfg, "processed") / "labelled.parquet")
    f = pd.read_parquet(C.path(cfg, "processed") / "features.parquet")
    cols = ft.feature_sets(cfg)["all"]
    sub = np.arange(0, 3000)
    for name in cfg["model"]["candidates"]:
        m = md.make_model(name, cols, cfg)
        m.fit(f.iloc[sub][cols + ["winsor_group"]], lab["shape"].iloc[sub])
        p = m.predict_proba(f.iloc[3000:3200][cols + ["winsor_group"]])
        assert p.shape == (200, 4) and np.allclose(p.sum(axis=1), 1)


def test_models_beat_baseline_on_validation(run):
    v = run["res"]["train"]["validation"]
    assert v["gb"]["macro_f1"] > v["baseline"]["macro_f1"] + 0.10
    assert v["logit"]["macro_f1"] > v["baseline"]["macro_f1"] + 0.10
    for k in ("macro_f1", "log_loss", "brier", "ece", "per_class_recall", "confusion_matrix"):
        assert k in v["gb"]


def test_serving_choice_recorded(run):
    card = run["res"]["train"]["card"]
    assert card["serving_model"] == "gb"
    assert card["rule_pick"] in {"logit", "tree", "rf", "gb"}
    assert card["synthetic"] is True


def test_state_grouped_cv_reported(run):
    cv = run["res"]["train"]["cv"]
    assert set(cv) >= {"logit", "gb"} and cv["gb"]["folds"] >= 2


def test_sklearn_fallback_when_lightgbm_missing(run, monkeypatch):
    cfg = run["cfg"]
    monkeypatch.setattr(md, "HAS_LGBM", False)
    cols = ft.feature_sets(cfg)["all"]
    lab = pd.read_parquet(C.path(cfg, "processed") / "labelled.parquet").head(2500)
    f = pd.read_parquet(C.path(cfg, "processed") / "features.parquet").head(2500)
    m = md.make_model("gb", cols, cfg)
    assert type(m.named_steps["clf"]).__name__ == "HistGradientBoostingClassifier"
    m.fit(f[cols + ["winsor_group"]], lab["shape"])
    assert m.predict_proba(f[cols + ["winsor_group"]].head(10)).shape == (10, 4)
