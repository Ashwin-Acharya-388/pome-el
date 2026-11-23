import numpy as np
import pandas as pd
import pytest

from asi_shapes import config as C
from asi_shapes import features as ft


def test_feature_sets_clean(cfg):
    for name, cols in ft.feature_sets(cfg).items():
        ft.assert_no_leakage(cols)
        assert not any(c.startswith("p_") for c in cols), name


def test_guard_catches_label_columns():
    for bad in ("base_share", "contract_share", "p_contract", "span", "automation_stage", "shape"):
        with pytest.raises(AssertionError):
            ft.assert_no_leakage(["log_persons", bad])


def test_features_ignore_worker_counts(run):
    """Changing the worker-category counts must not change any feature: only persons engaged (size) enters."""
    cfg = run["cfg"]
    lab = pd.read_parquet(C.path(cfg, "processed") / "labelled.parquet").head(2000)
    ref = ft.IndustryReference.from_dict(__import__("json").loads(
        (C.path(cfg, "artifacts") / "industry_reference.json").read_text()))
    f1 = ft.build_features(lab, ref, cfg)
    tweaked = lab.copy()
    for c in ("p_male", "p_female", "p_contract", "p_sup", "p_other", "p_direct", "base_share", "contract_share"):
        tweaked[c] = tweaked[c] * 3
    f2 = ft.build_features(tweaked, ref, cfg)
    pd.testing.assert_frame_equal(f1, f2)


def test_no_label_leak_in_model_inputs(run):
    cfg = run["cfg"]
    card = __import__("json").loads((C.path(cfg, "artifacts") / "model_card.json").read_text())
    ft.assert_no_leakage(card["features"])
    assert "cin" not in card["features"] and "formal_training" not in card["features"]


def test_money_levels_are_relative_not_nominal(run):
    """Within an industry-year the relative capital level is centred near zero in every year (no inflation drift)."""
    cfg = run["cfg"]
    lab = pd.read_parquet(C.path(cfg, "processed") / "labelled.parquet")
    f = pd.read_parquet(C.path(cfg, "processed") / "features.parquet")
    med = f.groupby("fy")["rel_cap_pp"].median()
    assert med.abs().max() < 0.05
