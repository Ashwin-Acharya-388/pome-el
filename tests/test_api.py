import pytest
from fastapi.testclient import TestClient

from asi_shapes.api import create_app

BODY = {"nic2": 17, "persons": 300, "gross_close": 4e8, "output_value": 9e8, "gross_open": 3.6e8,
        "gross_addition": 3e7, "net_close": 2e8, "wages_total": 6e7, "input_value": 6e8, "fy": 2023}


@pytest.fixture(scope="module")
def client(run):
    return TestClient(create_app(run["cfg"]))


def test_health_and_meta(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["synthetic"] is True
    m = client.get("/meta").json()
    assert m["shapes"] == ["pyramid", "column", "diamond", "contract_hollow"]
    assert m["model_file"] == "final.joblib"


def test_predict(client):
    r = client.post("/predict", json=BODY)
    assert r.status_code == 200
    j = r.json()
    assert abs(sum(j["probabilities"].values()) - 1) < 1e-6
    assert j["predicted"] in j["probabilities"] and "caveat" in j


def test_predict_minimal_input_and_validation(client):
    r = client.post("/predict", json={"nic2": 24, "persons": 80, "gross_close": 5e7, "output_value": 1e8})
    assert r.status_code == 200
    assert client.post("/predict", json={"nic2": 99, "persons": 1, "gross_close": 1, "output_value": 1}).status_code == 422
    assert client.post("/predict", json={"nic2": 17, "persons": -5, "gross_close": 1, "output_value": 1}).status_code == 422


def test_whatif_and_benchmark(client):
    r = client.post("/whatif", json={"factory": BODY, "capital_mult": 2.0, "curve": [1, 2, 4]})
    assert r.status_code == 200 and len(r.json()["curve"]) == 3
    b = client.post("/benchmark", json={"factory": BODY})
    assert b.status_code == 200 and b.json()["level"] in {"L0", "L1", "L2", "L3"}
    assert client.post("/benchmark", json={"factory": BODY, "shape": "nonsense"}).status_code == 422


def test_reference_endpoints(client):
    for ep in ("/definitions", "/schema", "/migration", "/importance"):
        assert client.get(ep).status_code == 200
    d = client.get("/definitions").json()
    assert "frozen" in d["plain_language"] and d["frozen_cutoffs"]["hash"]


def test_503_without_model(tmp_path):
    from conftest import make_cfg
    app = create_app(make_cfg(tmp_path))
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "no_model"
    assert c.post("/predict", json=BODY).status_code == 503
