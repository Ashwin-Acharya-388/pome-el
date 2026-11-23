import numpy as np
import pandas as pd
import pytest

from asi_shapes import config as C
from asi_shapes import shapes as sp
from asi_shapes.pipeline import stage_freeze


def _defs(floor=0.10):
    g = {"all": {"n": 999, "lo": 0.60, "hi": 0.80, "chi": 0.40, "cap_med": 1.0, "inv_med": 0.05, "base_med": 0.7}}
    return {"groups": g, "nic2_to_group": {"17": "all"}, "params": {"contract_floor": floor}}


def _row(direct, contract, sup, other):
    return {"p_direct": direct, "p_contract": contract, "p_sup": sup, "p_other": other, "nic2": 17.0}


def test_four_shapes_and_strict_inequalities():
    df = pd.DataFrame([
        _row(90, 0, 5, 5),      # base share .90 > .80, no contract            -> pyramid
        _row(70, 0, 15, 15),    # .70 in between                               -> column
        _row(50, 0, 25, 25),    # .50 < .60                                    -> diamond
        _row(40, 40, 10, 10),   # contract share .5 > .40                      -> contract_hollow
        _row(80, 0, 10, 10),    # base share exactly .80 (not >)               -> column
        _row(60, 0, 20, 20),    # base share exactly .60 (not <)               -> column
        _row(60, 40, 10, 10),   # contract share .40 exactly (not >)           -> NOT hollow
    ])
    out = sp.assign_shapes(df, _defs()).tolist()
    assert out == ["pyramid", "column", "diamond", "contract_hollow", "column", "column", "pyramid"]


def test_contract_floor():
    df = pd.DataFrame([_row(95, 5, 0, 0)])          # contract share 0.05
    d = _defs(floor=0.0)
    d["groups"]["all"]["chi"] = 0.01
    assert sp.assign_shapes(df, d).iloc[0] == "contract_hollow"
    d["params"]["contract_floor"] = 0.10            # floor stops tiny contract shares counting as hollow
    assert sp.assign_shapes(df, d).iloc[0] != "contract_hollow"


def test_zero_base_or_missing_gives_no_label():
    df = pd.DataFrame([_row(0, 0, 3, 3), _row(5, 0, 0, 0)])
    out = sp.assign_shapes(df, _defs())
    assert out.iloc[0] is None
    assert out.iloc[1] == "pyramid"                  # only base staff -> base share 1.0


def test_definitions_frozen_and_use_base_period_only(run):
    cfg = run["cfg"]
    clean = pd.read_parquet(C.path(cfg, "processed") / "clean.parquet")
    d1 = sp.fit_definitions(clean, cfg)
    later = clean.copy()
    later.loc[later["fy"] >= 2019, "p_contract"] *= 5   # change only post-base-period rows
    d2 = sp.fit_definitions(later, cfg)
    assert d1["hash"] == d2["hash"]
    assert sp.load_definitions(cfg)["hash"] == d1["hash"]
    with pytest.raises(FileExistsError):
        sp.freeze_definitions(clean, cfg, force=False)


def test_group_fallbacks(run):
    d = sp.load_definitions(run["cfg"])
    assert set(d["nic2_to_group"]) == {str(i) for i in range(10, 34)}
    assert all(v in d["groups"] for v in d["nic2_to_group"].values())
    assert "all" in d["groups"]


def test_all_four_shapes_present_and_labels_follow_rule(run):
    cfg = run["cfg"]
    lab = pd.read_parquet(C.path(cfg, "processed") / "labelled.parquet")
    assert set(lab["shape"].unique()) == set(sp.SHAPES)
    # base period shares: top-tercile rule should give roughly a third hollow (before the floor)
    base = lab[lab["fy"].isin(cfg["shapes"]["base_period"])]
    assert 0.25 < (base["shape"] == "contract_hollow").mean() < 0.45
    # re-deriving labels from the stored definitions reproduces them exactly
    again = sp.assign_shapes(lab, sp.load_definitions(cfg))
    assert (again == lab["shape"]).all()


def test_automation_stage_range(run):
    lab = pd.read_parquet(C.path(run["cfg"], "processed") / "labelled.parquet")
    assert set(lab["automation_stage"].unique()) <= {0, 1, 2, 3}
    mix = lab.groupby("fy")["automation_stage"].mean()
    assert mix.iloc[-1] > mix.iloc[0]       # synthetic drift: automation rises over time
