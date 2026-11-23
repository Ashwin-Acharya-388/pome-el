import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asi_shapes import config as C  # noqa: E402
from asi_shapes import pipeline as P  # noqa: E402


def make_cfg(tmp: Path, **overrides) -> dict:
    base = P.synthetic_cfg(C.load_config())
    paths = {k: str(tmp / v) for k, v in {"raw": "data/raw", "interim": "data/interim", "processed": "data/processed",
                                          "artifacts": "artifacts", "reports": "reports"}.items()}
    cfg = C.with_overrides(base, {"paths": paths, **overrides})
    cfg["model"]["rf"]["n_estimators"] = 40
    cfg["model"]["gb"]["n_estimators"] = 120
    cfg["model"]["cv_rows"] = 6000
    return cfg


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    """Whole pipeline once on small SYNTHETIC data; every test reads from this run."""
    tmp = tmp_path_factory.mktemp("run")
    cfg = make_cfg(tmp)
    res = P.run_all(cfg, synthetic=True, n_per_year=1500)
    return {"cfg": cfg, "res": res, "tmp": tmp}


@pytest.fixture(scope="session")
def cfg(run):
    return run["cfg"]
