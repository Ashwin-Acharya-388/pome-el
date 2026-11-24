import numpy as np
import pandas as pd

from asi_shapes import evolution as EV

SC = {"diamond": 0.08, "diamond_x_capital": 0.06, "pyramid": -0.04, "contract_hollow": -0.02, "confound_u": 0.15}
ZERO = {k: 0.0 for k in SC}


def _frame(shapes, cap):
    F = pd.DataFrame({"shape": shapes, "rel_cap_pp": cap})
    for j, s in enumerate(EV.SH):
        F["tau_" + s] = EV.true_tau(F, SC)[:, j]
    return F


def test_true_tau_column_is_zero_and_diamond_grows_with_capital():
    t = EV.true_tau(pd.DataFrame({"rel_cap_pp": [-1.0, 0.0, 1.0]}), SC)
    assert np.allclose(t[:, EV.SH.index("column")], 0.0)
    d = t[:, EV.SH.index("diamond")]
    assert d[0] < d[1] < d[2]


def test_truth_advice_moves_only_when_gain_clears_min_gain():
    F = _frame(["pyramid", "diamond", "column"], [0.0, 0.0, -1.0])
    T = EV.truth_advice(F, 0.05)
    assert T["true_rec"].tolist() == ["MOVE_TO", "STAY", "STAY"]   # column at low capital: diamond gain 0.02 < 0.05
    assert T["true_target"].iloc[0] == "diamond"


def test_no_effect_world_never_says_move():
    F = pd.DataFrame({"shape": ["pyramid", "column"], "rel_cap_pp": [2.0, 2.0]})
    for j, s in enumerate(EV.SH):
        F["tau_" + s] = EV.true_tau(F, ZERO)[:, j]
    assert (EV.truth_advice(F, 0.05)["true_rec"] == "STAY").all()


def test_replay_site_endpoints():
    """The React site and its data endpoints are served (skipped until `replay` and the frontend build have run)."""
    import pytest
    from asi_shapes import config as C
    cfg = C.load_config()
    rdir = C.path(cfg, "artifacts") / "advisor" / "replay"
    spa = __import__("pathlib").Path(EV.__file__).parent / "web_app" / "index.html"
    if not (rdir / "meta.json").exists() or not spa.exists():
        pytest.skip("replay data or frontend build missing")
    from fastapi.testclient import TestClient
    from asi_shapes.api import create_app
    c = TestClient(create_app(cfg))
    m = c.get("/api/replay/meta").json()
    assert m["advised_years"] and all(y not in m["locked_years"] for y in m["advised_years"])
    if m.get("test_year_shown"):   # the test year may be shown only after the one-time final test
        assert (rdir.parent / "final_test.json").exists()
    pages = [s for s in m["schemes"] if s["page"]]
    assert pages and all(s["difference"] > 0 for s in pages)
    d = c.get(f"/api/replay/scheme/{pages[0]['scheme']}").json()
    assert d["groups"] and all(r["year"] not in m["locked_years"] for r in d["groups"][0]["series"])
    assert c.get("/api/replay/scheme/..%2Fmeta").status_code == 404
    assert c.get("/api/replay/scheme/state_size").status_code == 404
    for u in ("/", "/by/state"):
        r = c.get(u)
        assert r.status_code == 200 and '<div id="root">' in r.text
