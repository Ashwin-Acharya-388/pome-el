import json

import joblib
import numpy as np
import pandas as pd
import pytest

from asi_shapes import benchmark as bm
from asi_shapes import config as C
from asi_shapes import features as ft
from asi_shapes import whatif as wi

BODY = {"nic2": 17, "persons": 300.0, "gross_close": 4e8, "output_value": 9e8, "gross_open": 3.6e8,
        "gross_addition": 3e7, "net_close": 2e8, "wages_total": 6e7, "input_value": 6e8, "fy": 2023}


@pytest.fixture(scope="module")
def parts(run):
    cfg = run["cfg"]
    art = C.path(cfg, "artifacts")
    model = joblib.load(art / "models" / "final.joblib")
    ref = ft.IndustryReference.from_dict(json.loads((art / "industry_reference.json").read_text()))
    return cfg, model, ref


def test_whatif_identity(parts):
    cfg, model, ref = parts
    out = wi.whatif(model, ref, BODY, cfg, 1.0, 1.0)
    assert all(abs(v) < 1e-12 for v in out["delta"].values())
    assert abs(sum(out["baseline"].values()) - 1) < 1e-9


def test_scenario_scales_only_capital_fields():
    r = wi.apply_scenario(BODY, capital_mult=2.0, invest_mult=3.0)
    assert r["gross_close"] == 8e8 and r["gross_open"] == 7.2e8 and r["net_close"] == 4e8
    assert r["gross_addition"] == 9e7
    assert r["persons"] == BODY["persons"] and r["output_value"] == BODY["output_value"]


def test_capital_scaling_raises_capital_intensity_feature_and_moves_probabilities(parts):
    cfg, model, ref = parts
    base = wi.predict_record(model, ref, BODY, cfg)
    big = wi.predict_record(model, ref, wi.apply_scenario(BODY, 4.0), cfg)
    assert big["features"]["rel_cap_pp"] > base["features"]["rel_cap_pp"] + 1.0
    assert big["features"]["log_persons"] == base["features"]["log_persons"]
    assert max(abs(big["probabilities"][s] - base["probabilities"][s]) for s in base["probabilities"]) > 1e-4
    out = wi.whatif(model, ref, BODY, cfg, 2.0, curve=[1, 2, 4])
    assert len(out["curve"]) == 3 and "caveat" in out


def test_size_and_cap_bands():
    s = bm.size_band(pd.Series([10, 49, 50, 199, 200, 999, 1000, 5000]), [0, 50, 200, 1000])
    assert s.tolist() == ["0-49", "0-49", "50-199", "50-199", "200-999", "200-999", "1000+", "1000+"]
    c = bm.cap_band(pd.Series([-1.0, 0.0, 1.0]), [-0.3, 0.3])
    assert c.tolist() == ["low", "mid", "high"]


def test_benchmark_table_and_fallback(run):
    cfg = run["cfg"]
    art = C.path(cfg, "artifacts")
    tab = pd.read_csv(art / "peer_benchmark.csv")
    meta = json.loads((art / "peer_benchmark_meta.json").read_text())
    assert set(tab["level"]) == {"L0", "L1", "L2", "L3"}
    assert (tab[tab["level"] == "L0"]["n"] > 0).all()
    res = bm.query_peers(tab, meta, nic2=17, persons=300, rel_cap_pp=0.2)
    assert res["level"] in {"L3", "L2", "L1", "L0"} and len(res["peers"]) >= 2
    assert all(p["n"] >= meta["min_n_per_shape"] for p in res["peers"])
    # impossible group falls back to a broader level but still answers
    far = bm.query_peers(tab, meta, nic2=99, persons=1e7, rel_cap_pp=50.0)
    assert far["level"] == "L0"


def test_migration_is_repeated_cross_section(run):
    cfg = run["cfg"]
    mig = pd.read_csv(C.path(cfg, "artifacts") / "migration.csv")
    assert len(mig) == len(cfg["years"]) * 4
    assert np.allclose(mig.groupby("fy")["share_weighted"].sum(), 1.0)
    assert np.allclose(mig.groupby("fy")["share_unweighted"].sum(), 1.0)
    note = json.loads((C.path(cfg, "artifacts") / "migration.json").read_text())["note"]
    assert "not factories moving" in note
