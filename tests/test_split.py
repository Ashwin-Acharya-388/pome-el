import json

import numpy as np
import pandas as pd

from asi_shapes import config as C
from asi_shapes import pipeline as P
from asi_shapes import split as spl


def test_temporal_masks(run):
    cfg = run["cfg"]
    lab = pd.read_parquet(C.path(cfg, "processed") / "labelled.parquet")
    m = spl.split_masks(lab, cfg)
    assert not (m["train"] & m["valid"]).any() and not (m["train"] & m["test"]).any() and not (m["valid"] & m["test"]).any()
    assert lab.loc[m["train"], "fy"].max() < lab.loc[m["valid"], "fy"].min() < lab.loc[m["test"], "fy"].min()
    rest = ~(m["train"] | m["valid"] | m["test"])
    # rows outside the three splits may only be later years added after the one-time test (e.g. 2024-25)
    assert (lab.loc[rest, "fy"] > lab.loc[m["test"], "fy"].max()).all()


def test_exclude_covid():
    df = pd.DataFrame({"fy": [2019, 2020, 2021, 2022, 2023]})
    cfg = C.load_config()
    m = spl.split_masks(df, cfg, exclude_years=[2020])
    assert m["train"].tolist() == [True, False, True, False, False]


def test_state_cv_holds_out_whole_states():
    states = pd.Series(np.repeat(np.arange(12), 50))
    seen = set()
    for a, b in spl.state_cv(states, 4):
        assert set(states.iloc[a]).isdisjoint(set(states.iloc[b]))
        seen |= set(states.iloc[b])
    assert seen == set(range(12))


def test_cap_rows_stratified():
    strata = pd.Series(["a"] * 9000 + ["b"] * 1000)
    idx = spl.cap_rows(np.arange(10000), strata, 1000, 0)
    assert 950 <= len(idx) <= 1050
    share_b = (strata.iloc[idx] == "b").mean()
    assert 0.08 < share_b < 0.12
    assert len(spl.cap_rows(np.arange(100), strata.iloc[:100], 1000, 0)) == 100


def test_test_set_is_touched_once(run):
    cfg = run["cfg"]
    assert spl.test_is_locked(cfg)
    p = spl.lock_path(cfg)
    before = p.read_text()
    again = P.stage_test_final(cfg, force=False)           # must not recompute
    assert p.read_text() == before
    assert again["test"]["macro_f1"] == json.loads(before)["test"]["macro_f1"]


def test_test_metrics_were_not_used_for_selection(run):
    """The model card's validation scores come from the validation year only and predate the test lock."""
    cfg = run["cfg"]
    card = json.loads((C.path(cfg, "artifacts") / "model_card.json").read_text())
    lock = json.loads(spl.lock_path(cfg).read_text())
    assert card["created"] < lock["touched_at"]
    assert lock["refit_on_years"] == cfg["split"]["train_years"] + cfg["split"]["valid_years"]
    assert lock["test_years"] == cfg["split"]["test_years"]
