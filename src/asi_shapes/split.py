"""Temporal splits, state-grouped CV, stratified row caps, and the test-set lock."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import config as C
from .utils import read_json, write_json


def split_masks(df: pd.DataFrame, cfg: dict, exclude_years: list[int] | None = None) -> dict[str, pd.Series]:
    s = cfg["split"]
    m = {"train": df["fy"].isin(s["train_years"]), "valid": df["fy"].isin(s["valid_years"]),
         "test": df["fy"].isin(s["test_years"])}
    if exclude_years:
        m["train"] = m["train"] & ~df["fy"].isin(exclude_years)
    return m


def cap_rows(idx: np.ndarray, strata: pd.Series, n: int, seed: int) -> np.ndarray:
    """Stratified random subsample of positional indices down to n rows (all rows if already <= n)."""
    if len(idx) <= n:
        return idx
    rng = np.random.default_rng(seed)
    s = strata.iloc[idx]
    keep = []
    frac = n / len(idx)
    for _, grp in pd.Series(np.arange(len(idx)), index=s.values).groupby(level=0):
        pos = grp.values
        k = max(1, int(round(len(pos) * frac)))
        keep.append(rng.choice(pos, size=min(k, len(pos)), replace=False))
    return np.sort(idx[np.concatenate(keep)])


def state_cv(states: pd.Series, folds: int):
    """GroupKFold by state: every fold is evaluated on states the model never saw."""
    n_states = states.nunique()
    k = max(2, min(folds, n_states))
    gkf = GroupKFold(n_splits=k)
    yield from gkf.split(np.zeros(len(states)), groups=states.values)


def lock_path(cfg: dict):
    return C.path(cfg, "artifacts") / "final_test.json"


def test_is_locked(cfg: dict) -> bool:
    return lock_path(cfg).exists()


def write_lock(cfg: dict, payload: dict) -> None:
    write_json(payload, lock_path(cfg))


def read_lock(cfg: dict) -> dict:
    return read_json(lock_path(cfg))
