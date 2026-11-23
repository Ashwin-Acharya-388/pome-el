import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from asi_shapes import config as C


def test_artifacts_written(run):
    cfg = run["cfg"]
    art = C.path(cfg, "artifacts")
    for f in ("definitions.json", "model_card.json", "validation_metrics.json", "cv_metrics.json", "final_test.json",
              "peer_benchmark.csv", "migration.csv", "importance.json", "manifest.json", "industry_reference.json",
              "ablations.json"):
        assert (art / f).exists(), f
    for m in ("baseline", "logit", "tree", "rf", "gb", "serving", "final"):
        assert (art / "models" / f"{m}.joblib").exists(), m
    rep = C.path(cfg, "reports")
    for f in ("cleaning_log.csv", "column_resolution.csv", "staff_recode_qa.csv", "ablations.csv"):
        assert (rep / f).exists(), f


def test_definitions_hash_consistent(run):
    cfg = run["cfg"]
    art = C.path(cfg, "artifacts")
    d = json.loads((art / "definitions.json").read_text())["hash"]
    assert json.loads((art / "model_card.json").read_text())["definitions_hash"] == d
    assert json.loads((art / "final_test.json").read_text())["definitions_hash"] == d
    assert json.loads((art / "manifest.json").read_text())["definitions_hash"] == d


def test_cleaning_log_accounts_for_every_drop(run):
    cfg = run["cfg"]
    log = pd.read_csv(C.path(cfg, "reports") / "cleaning_log.csv")
    lab = pd.read_parquet(C.path(cfg, "processed") / "clean.parquet")
    last = log.groupby("year")["after"].last().sum()
    assert last == len(lab)
    assert (log["before"] - log["after"] == log["dropped"]).all()


def test_ablation_table(run):
    ab = pd.read_csv(C.path(run["cfg"], "reports") / "ablations.csv")
    v = set(ab["variant"])
    assert {"all", "automation_only", "no_wage", "no_year", "exclude_covid_years", "quartile_cutoffs"} <= v


def test_test_year_never_in_training(run):
    cfg = run["cfg"]
    lock = json.loads((C.path(cfg, "artifacts") / "final_test.json").read_text())
    assert set(lock["refit_on_years"]).isdisjoint(set(lock["test_years"]))
    assert lock["synthetic"] is True


def test_cli_inspect_and_help(run):
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "asi_shapes.cli", "--help"], capture_output=True, text=True,
                       cwd=root, env={"PYTHONPATH": str(root / "src"), "PATH": "/usr/bin:/usr/local/bin"})
    assert r.returncode == 0 and "run-all" in r.stdout and "test-final" in r.stdout
