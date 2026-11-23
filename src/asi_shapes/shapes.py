"""Workforce-shape definitions: structure measures, frozen cut-offs, shape labels, automation stage.

Shape logic (all cut-offs fitted ONCE on the base period, per 2-digit NIC, then frozen):
  base      = direct workers (male + female + transgender) + contract workers
  base_share     = base / (base + supervisory/managerial + other employees)      (unpaid excluded)
  contract_share = contract / base
  contract_hollow : contract_share > max(p67 of contract_share, contract_floor)
  pyramid         : base_share > p67 of base_share
  diamond         : base_share < p33 of base_share
  column          : otherwise
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .features import capital_measures
from .utils import log, read_json, stable_hash, weighted_quantile, write_json

SHAPES = ["pyramid", "column", "diamond", "contract_hollow"]
BASE_YEAR = 2016


def structure(df: pd.DataFrame) -> pd.DataFrame:
    base = df["p_direct"] + df["p_contract"]
    denom = base + df["p_sup"] + df["p_other"]
    out = pd.DataFrame(index=df.index)
    out["base"] = base
    out["base_share"] = (base / denom).where(denom > 0)
    out["contract_share"] = (df["p_contract"] / base).where(base > 0)
    out["span"] = base / np.maximum(df["p_sup"], 1.0)
    return out


def _cap_int_real(df: pd.DataFrame, cfg: dict) -> pd.Series:
    pi = df["fy"].map(cfg["automation"]["price_index"]).astype(float)
    return (capital_measures(df, cfg)["close"] / df["persons"]) / pi


def _inv_rate(df: pd.DataFrame, cfg: dict | None = None) -> pd.Series:
    k = capital_measures(df, cfg)
    return (k["addition"] / k["open"]).where(k["open"] > 0)


def _band_of(nic2: int, bands: dict) -> str | None:
    for name, (lo, hi) in bands.items():
        if lo <= nic2 <= hi:
            return name
    return None


def fit_definitions(df: pd.DataFrame, cfg: dict) -> dict:
    sc = cfg["shapes"]
    base = df[df["fy"].isin(sc["base_period"])].copy()
    if base.empty:
        raise ValueError(f"No rows in base period {sc['base_period']}")
    st = structure(base)
    base = pd.concat([base, st], axis=1)
    base["cap_int_real"] = _cap_int_real(base, cfg)
    base["inv_rate"] = _inv_rate(base, cfg)
    w_all = base["multiplier"] if sc["weighted_cutoffs"] else None

    def stats(sub: pd.DataFrame) -> dict:
        w = sub["multiplier"] if sc["weighted_cutoffs"] else None
        q = lambda col, p: weighted_quantile(sub[col].values, p, None if w is None else w.values)
        return {"n": int(len(sub)), "lo": q("base_share", sc["lo_q"]), "hi": q("base_share", sc["hi_q"]),
                "chi": q("contract_share", sc["contract_q"]), "cap_med": q("cap_int_real", 0.5),
                "inv_med": q("inv_rate", 0.5), "base_med": q("base_share", 0.5)}

    groups: dict[str, dict] = {"all": stats(base)}
    bands = {k: list(v) for k, v in sc["nic_bands"].items()}
    for name, (lo, hi) in bands.items():
        sub = base[base["nic2"].between(lo, hi)]
        if len(sub) >= sc["min_group_n"]:
            groups[f"band:{name}"] = stats(sub)
    for n2 in sorted(base["nic2"].dropna().unique()):
        sub = base[base["nic2"] == n2]
        if len(sub) >= sc["min_group_n"]:
            groups[f"nic{int(n2)}"] = stats(sub)
    nic_map = {}
    lo_all, hi_all = cfg["clean"]["nic2_range"]
    for n2 in range(lo_all, hi_all + 1):
        if f"nic{n2}" in groups:
            nic_map[str(n2)] = f"nic{n2}"
        else:
            b = _band_of(n2, bands)
            nic_map[str(n2)] = f"band:{b}" if b and f"band:{b}" in groups else "all"
    body = {"base_period": sc["base_period"],
            "params": {k: sc[k] for k in ("lo_q", "hi_q", "contract_q", "contract_floor", "min_group_n",
                                         "weighted_cutoffs")},
            "price_index": cfg["automation"]["price_index"],
            "capital_basis": (cfg.get("capital") or {}).get("basis", "gross"), "nic_bands": bands, "groups": groups,
            "nic2_to_group": nic_map}
    body["hash"] = stable_hash(body)
    return body


def freeze_definitions(df: pd.DataFrame, cfg: dict, force: bool = False) -> dict:
    p = C.ensure(cfg, "artifacts") / "definitions.json"
    if p.exists() and not force:
        raise FileExistsError(f"{p} already exists: shape definitions are frozen. Use --force to overwrite deliberately.")
    d = fit_definitions(df, cfg)
    write_json(d, p)
    log.info("froze definitions %s (%d groups) -> %s", d["hash"], len(d["groups"]), p)
    return d


def load_definitions(cfg: dict) -> dict:
    p = C.path(cfg, "artifacts") / "definitions.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `freeze` first.")
    return read_json(p)


def _lookup(df: pd.DataFrame, defs: dict, keys: list[str]) -> pd.DataFrame:
    g = df["nic2"].map(lambda v: defs["nic2_to_group"].get(str(int(v)), "all") if pd.notna(v) else "all")
    tab = pd.DataFrame({k: {name: s[k] for name, s in defs["groups"].items()} for k in keys})
    return tab.reindex(g.values).set_index(df.index)


def assign_shapes(df: pd.DataFrame, defs: dict) -> pd.Series:
    """Shape label per factory. Needs p_* columns and nic2. Strict inequalities, frozen cut-offs."""
    st = structure(df)
    p = _lookup(df, defs, ["lo", "hi", "chi"])
    floor = defs["params"]["contract_floor"]
    bs, cs = st["base_share"], st["contract_share"]
    hollow = (cs > np.maximum(p["chi"], floor)) & (st["base"] > 0)
    pyr = bs > p["hi"]
    dia = bs < p["lo"]
    lab = np.select([hollow, pyr, dia], ["contract_hollow", "pyramid", "diamond"], "column")
    out = pd.Series(lab, index=df.index, dtype="object")
    out[bs.isna() | cs.isna()] = None
    return out


def automation_stage(df: pd.DataFrame, defs: dict, cfg: dict) -> pd.Series:
    """0-3 points: capital intensity above, investment rate above, base share below base-period industry medians.
    Uses base share, so it is for REPORTING only and never a model input."""
    p = _lookup(df, defs, ["cap_med", "inv_med", "base_med"])
    st = structure(df)
    pts = (_cap_int_real(df, cfg) > p["cap_med"]).astype(int)
    pts += (_inv_rate(df, cfg) > p["inv_med"]).astype(int)
    pts += (st["base_share"] < p["base_med"]).astype(int)
    return pts
