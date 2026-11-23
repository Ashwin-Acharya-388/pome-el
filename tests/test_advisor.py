"""Structure advisor: decision rule, overlap, placebo, zero self-gap, separate feature sets, API."""
import json

import numpy as np
import pandas as pd
import pytest

from asi_shapes import advisor as AD
from asi_shapes import config as C
from asi_shapes import features as ft
from asi_shapes.shapes import SHAPES


@pytest.fixture(scope="session")
def adv_run(run):
    cfg = C.with_overrides(run["cfg"], {"advisor": {"gb": {"n_estimators": 60}, "max_train_rows": 20000,
                                                     "gain_interval": {"n_boot": 3, "boot_rows": 3000},
                                                     "overlap": {"min_n": 10}, "matching": {"max_rows": 2000}}})
    meta = AD.stage_train(cfg)
    res = AD.stage_evaluate(cfg)
    adv = AD.Advisor.load(C.path(cfg, "artifacts") / "advisor" / "advisor.joblib")
    D, _ = AD.load_inputs(cfg)
    return {"cfg": cfg, "meta": meta, "res": res, "adv": adv, "D": D}


# ---- decision rule (pure) -------------------------------------------------------------------------------------
def test_never_moves_to_shape_without_overlap():
    gain = np.array([0.0, 0.2, 0.5, 0.1])          # diamond has the largest gain ...
    lo = np.array([0.0, 0.1, 0.4, 0.05])
    n = np.array([100, 100, 5, 100])               # ... but only 5 comparable diamond factories
    r = AD.decide("pyramid", gain, lo, n, min_gain=0.05, min_n=30)
    assert r["recommendation"] == "MOVE_TO" and r["target_shape"] == "column"
    assert any("diamond: not considered" in x for x in r["reasons"])


def test_stay_when_interval_includes_zero():
    r = AD.decide("pyramid", np.array([0.0, 0.3, 0.3, 0.3]), np.array([0.0, -0.01, -0.2, 0.0]),
                  np.array([100] * 4), min_gain=0.05, min_n=30)
    assert r["recommendation"] == "STAY" and r["target_shape"] is None


def test_stay_when_gain_below_minimum_or_own_shape_unsupported():
    assert AD.decide("column", np.array([0.01, 0, 0.02, 0.03]), np.array([0.005, 0, 0.01, 0.01]),
                     np.array([100] * 4), 0.05, 30)["recommendation"] == "STAY"
    assert AD.decide("column", np.array([0.5, 0, 0.5, 0.5]), np.array([0.4, 0, 0.4, 0.4]),
                     np.array([100, 3, 100, 100]), 0.05, 30)["recommendation"] == "STAY"


def test_advice_wording_never_says_cut():
    r = AD.decide("pyramid", np.array([0.0, 0.0, 0.3, 0.0]), np.array([0.0, 0.0, 0.2, 0.0]),
                  np.array([100] * 4), 0.05, 30)
    text = " ".join(r["reasons"] + AD.CAVEATS).lower()
    assert "cut workers" not in text.replace("not advice to cut workers", "")
    assert "association" in " ".join(AD.CAVEATS).lower() and "not modelled" in " ".join(AD.CAVEATS)


# ---- feature sets ---------------------------------------------------------------------------------------------
def test_feature_sets_are_separate_and_guarded(cfg):
    for m in AD.MEASURES:
        cols = AD.advisor_columns(cfg, m)
        assert "shape" in cols and not any(c.startswith("p_") for c in cols)
        assert not (set(cols) & AD.OUTCOME_COMPONENTS)
    for cols in ft.feature_sets(cfg).values():          # classifier guard unchanged and still strict
        ft.assert_no_leakage(cols)
        assert "shape" not in cols
    with pytest.raises(AssertionError):
        AD.assert_advisor_inputs_ok(["log_persons", "shape", "base_share"], "gva_pp")
    with pytest.raises(AssertionError):
        AD.assert_advisor_inputs_ok(["rel_wage_pp", "shape"], "labour_cost_share")
    with pytest.raises(AssertionError):
        ft.assert_no_leakage(["log_persons", "shape"])


# ---- fitted advisor on the synthetic run ----------------------------------------------------------------------
def test_counterfactual_with_current_shape_is_zero(adv_run):
    adv, D = adv_run["adv"], adv_run["D"].head(500)
    meas = adv_run["cfg"]["advisor"]["decision_measure"]
    g = adv.gains(D, meas, D["shape"])
    cur = D["shape"].map({s: i for i, s in enumerate(SHAPES)}).values
    r = np.arange(len(D))
    assert np.allclose(g["gain"][r, cur], 0) and np.allclose(g["lo"][r, cur], 0)


def test_advice_respects_overlap_and_interval(adv_run):
    adv, D, cfg = adv_run["adv"], adv_run["D"].head(1500), adv_run["cfg"]
    A = adv.advise_frame(D, D["shape"])
    mv = A[A["recommendation"] == "MOVE_TO"]
    mn = cfg["advisor"]["overlap"]["min_n"]
    for _, r in mv.iterrows():
        assert r[f"n_{r['target_shape']}"] >= mn
        assert r[f"gain_lo_{r['target_shape']}"] > 0 and r[f"gain_{r['target_shape']}"] >= cfg["advisor"]["min_gain"]


def test_placebo_gains_near_zero(adv_run):
    pl, main = adv_run["res"]["placebo"], adv_run["res"]["advice_validation"]
    assert pl["mean_abs_gain"] < 0.05
    assert pl["mean_abs_gain"] <= main["mean_abs_gain"] + 0.02


def test_validation_report_has_coverage(adv_run):
    v = adv_run["res"]["validation"]
    assert set(v) == set(AD.MEASURES)
    for m in v.values():
        assert 0.0 <= m["coverage"] <= 1.0 and np.isfinite(m["mae"])


def test_advise_api(adv_run):
    from fastapi.testclient import TestClient
    from asi_shapes.api import create_app
    c = TestClient(create_app(adv_run["cfg"]))
    body = {"nic2": 17, "fy": 2022, "male": 150, "female": 40, "contract": 30, "supervisory": 10, "other": 15,
            "net_close": 2e8, "net_open": 1.8e8, "gross_addition": 2e7, "output_value": 9e8, "input_value": 6e8,
            "wages_total": 6e7}
    r = c.post("/advise", json=body)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["current_shape"] in SHAPES and j["recommendation"] in ("STAY", "MOVE_TO")
    assert set(j["predicted_outcomes_by_shape"]["gva_pp"]) == set(SHAPES) and j["caveats"]
    assert j["gain_vs_current"][j["current_shape"]]["gain"] == 0.0
    assert c.get("/advise/schema").status_code == 200
    assert c.post("/advise", json={**body, "male": 0, "female": 0, "contract": 0}).status_code == 422
    assert c.post("/predict", json={"nic2": 24, "persons": 80, "gross_close": 5e7, "output_value": 1e8}).status_code == 200


# ---- web app: ASI-coded input, SHAP explanations --------------------------------------------------------------
def test_asi_input_mapping(cfg):
    from asi_shapes import asi_input as AI
    rec, warn = AI.to_record(AI.EXAMPLE, cfg)
    assert rec["nic2"] == 13 and rec["contract"] == 25 and rec["supervisory"] == 9
    assert rec["wages_total"] == sum(v for k, v in AI.EXAMPLE.items() if k.endswith("_EI8"))
    assert rec["input_value"] == AI.EXAMPLE["H23_HI6"] + AI.EXAMPLE["I7_II6"]
    assert rec["kwh"] == AI.EXAMPLE["H15_HI5"] + AI.EXAMPLE["H16_HI5"]
    assert rec["energy_cost"] == sum(AI.EXAMPLE.get(f"H{r}_HI6", 0) for r in range(15, 20))
    assert warn == []
    for bad in ({**AI.EXAMPLE, "a5": 45201}, {**AI.EXAMPLE, "E1_EI6": 0, "E2_EI6": 0, "E5_EI6": 0},
                {**AI.EXAMPLE, "C10_c_113": 0}, {**AI.EXAMPLE, "F10": -5}, {**AI.EXAMPLE, "bonus": "x"}):
        with pytest.raises(AI.InputError):
            AI.to_record(bad, cfg)
    spec = AI.form_spec(cfg)
    assert {f["key"] for f in spec["fields"]} >= {"a5", "C10_c_113", "E5_EI6", "J12_J113"}


def test_shap_explanations_add_up(adv_run):
    from asi_shapes import asi_input as AI
    from asi_shapes import shap_explain as SX
    cfg, adv = adv_run["cfg"], adv_run["adv"]
    art = C.path(cfg, "artifacts")
    ref = ft.IndustryReference.from_dict(json.loads((art / "industry_reference.json").read_text()))
    defs = json.loads((art / "definitions.json").read_text())
    rec, _ = AI.to_record(AI.EXAMPLE, cfg)
    d, F, shape = AD.record_features(rec, cfg, ref, defs)
    target = next(s for s in SHAPES if s != shape)
    e = SX.explain_advice(adv, F, shape, target, cfg, top=100)
    meas = cfg["advisor"]["decision_measure"]
    P = adv.learners[meas].predict_cf(F)[0]
    assert abs(e["outcome"]["prediction"] - P[SHAPES.index(shape)]) < 1e-4
    assert abs(sum(r["shap"] for r in e["outcome"]["contributions"]) + e["outcome"]["base_value"]
               - P[SHAPES.index(shape)]) < 1e-4
    assert abs(e["gap"]["gap"] - (P[SHAPES.index(target)] - P[SHAPES.index(shape)])) < 1e-4
    assert not any(r["feature"].startswith(("onehot", "missingindicator")) for r in e["outcome"]["contributions"])


def test_web_endpoints(adv_run):
    from fastapi.testclient import TestClient
    from asi_shapes import asi_input as AI
    from asi_shapes.api import create_app
    c = TestClient(create_app(adv_run["cfg"]))
    assert c.get("/app/").status_code == 200 and "Factory Structure Advisor" in c.get("/app/").text
    assert c.get("/api/form").status_code == 200 and c.get("/api/example").status_code == 200
    r = c.post("/api/advise_asi", json={"record": AI.EXAMPLE})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["recommendation"] in ("STAY", "MOVE_TO") and j["current_shape"] in SHAPES
    assert j["shap_advice"]["gap"]["contributions"] and j["shap_classifier"]["predicted"] in SHAPES
    assert j["explained_alternative"] != j["current_shape"]
    assert c.post("/api/advise_asi", json={"record": {**AI.EXAMPLE, "a5": 45201}}).status_code == 422
    assert c.get("/api/model_info").status_code == 200
