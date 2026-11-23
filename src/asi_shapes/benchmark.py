"""Peer benchmark: how do factories of each shape perform against peers of the same industry, size and capital depth?

Association, not causation: shapes are chosen by managers for reasons we cannot see.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import weighted_median

METRICS = ["rel_output_pp", "rel_wage_pp", "labour_cost_share", "rel_cap_pp", "investment_rate"]
LEVELS = [("L3", ["nic2", "size_band", "cap_band"]), ("L2", ["nic2", "size_band"]), ("L1", ["nic2"]), ("L0", [])]


def size_band(persons: pd.Series, cuts: list[int]) -> pd.Series:
    edges = list(cuts) + [np.inf]
    labels = [f"{int(a)}-{int(b) - 1}" if np.isfinite(b) else f"{int(a)}+" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(persons, bins=edges, labels=labels, right=False).astype(str)


def cap_band(rel_cap: pd.Series, thresholds: list[float]) -> pd.Series:
    lo, hi = thresholds
    return pd.Series(np.where(rel_cap < lo, "low", np.where(rel_cap > hi, "high", "mid")), index=rel_cap.index)


def build_peer_table(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """df needs: fy, nic2 (numeric), persons, shape, multiplier, and the METRICS columns."""
    bc = cfg["benchmark"]
    d = df[df["fy"].isin(bc["years"])].dropna(subset=["shape", "rel_cap_pp"]).copy()
    cuts = bc["size_bands"]
    thr = [float(d["rel_cap_pp"].quantile(1 / 3)), float(d["rel_cap_pp"].quantile(2 / 3))]
    d["size_band"] = size_band(d["persons"], cuts)
    d["cap_band"] = cap_band(d["rel_cap_pp"], thr)
    d["nic2"] = d["nic2"].astype(int).astype(str)
    rows = []
    for lvl, keys in LEVELS:
        grp = d.groupby(keys + ["shape"]) if keys else d.groupby("shape")
        for k, sub in grp:
            k = k if isinstance(k, tuple) else (k,)
            rec = {"level": lvl, **{kk: vv for kk, vv in zip(keys + ["shape"], k)}}
            rec["n"] = int(len(sub))
            rec["weighted_n"] = float(sub["multiplier"].sum())
            for m in METRICS:
                rec[m] = weighted_median(sub[m].values, sub["multiplier"].values)
            rows.append(rec)
    tab = pd.DataFrame(rows)
    meta = {"size_cuts": cuts, "cap_thresholds": thr, "years": bc["years"], "min_n_per_shape": bc["min_n_per_shape"]}
    return tab, meta


def query_peers(tab: pd.DataFrame, meta: dict, nic2: int, persons: float, rel_cap_pp: float,
                own_shape: str | None = None) -> dict:
    mn = meta["min_n_per_shape"]
    sb = size_band(pd.Series([persons]), meta["size_cuts"]).iloc[0]
    cb = cap_band(pd.Series([rel_cap_pp]), meta["cap_thresholds"]).iloc[0]
    vals = {"nic2": str(int(nic2)), "size_band": sb, "cap_band": cb}
    chosen = None
    for lvl, keys in LEVELS:
        sub = tab[tab["level"] == lvl]
        for k in keys:
            sub = sub[sub[k] == vals[k]]
        ok = sub[sub["n"] >= mn]
        # usable if at least two shapes have enough peers (otherwise nothing to compare)
        if ok["shape"].nunique() >= 2 and (own_shape is None or own_shape in set(ok["shape"])):
            chosen = (lvl, keys, ok)
            break
    if chosen is None:
        return {"level": None, "message": "not enough peers at any level", "peers": []}
    lvl, keys, ok = chosen
    peers = ok.drop(columns=["level"]).to_dict(orient="records")
    out = {"level": lvl, "group": {k: vals[k] for k in keys}, "peers": peers,
           "caveat": "Medians of factories of the same industry-year ratio; associations, not causal effects."}
    if own_shape is not None:
        mine = ok[ok["shape"] == own_shape]
        best = ok.loc[ok["rel_output_pp"].idxmax()]
        if len(mine):
            out["own_shape"] = own_shape
            out["output_per_person_gap_vs_best_peer_shape_log_pts"] = float(
                best["rel_output_pp"] - mine.iloc[0]["rel_output_pp"])
            out["best_peer_shape"] = str(best["shape"])
    return out
