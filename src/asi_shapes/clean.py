"""Sample selection. Every filter is counted per year and written to reports/cleaning_log.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features import capital_measures
from .utils import log


def clean(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    cc = cfg["clean"]
    steps: list[tuple[str, pd.Series]] = []
    d = df.copy()

    def add(name: str, mask: pd.Series):
        steps.append((name, mask.fillna(False)))

    if cc["keep_open_only"] and d["status"].notna().any():
        add("status == 1 (open)", d["status"] == 1)
    add("has Block E rows", d["has_block_e"])
    if cc["single_unit_only"] and d["n_units"].notna().any():
        add("single-unit return", d["n_units"].fillna(1) == 1)
    lo, hi = cc["nic2_range"]
    add(f"manufacturing NIC {lo}-{hi}", d["nic2"].between(lo, hi))
    add(f"persons engaged >= {cc['min_persons']}", d["persons"] >= cc["min_persons"])
    add("base workforce > 0 (direct + contract)", (d["p_direct"] + d["p_contract"]) > 0)
    add("multiplier > 0", d["multiplier"] > 0)
    if cc["require_positive_capital"]:
        basis = (cfg.get("capital") or {}).get("basis", "gross")
        k = capital_measures(d, cfg)
        add(f"{basis} closing capital > 0", k["close"] > 0)
        add("opening capital >= 0 and addition >= 0", (k["open"].fillna(0) >= 0) & (k["addition"].fillna(0) >= 0))
    if cc["require_output"]:
        add("output value > 0", d["output_value"] > 0)
    if cc["min_months_operation"] and d["months_operation"].notna().any():
        add(f"months of operation >= {cc['min_months_operation']}", d["months_operation"] >= cc["min_months_operation"])

    rows = []
    keep = pd.Series(True, index=d.index)
    for name, m in steps:
        before = keep.groupby(d["fy"]).sum()
        keep &= m
        after = keep.groupby(d["fy"]).sum()
        for fy in before.index:
            rows.append({"step": name, "year": cfg["year_labels"][int(fy)], "before": int(before[fy]),
                         "after": int(after[fy]), "dropped": int(before[fy] - after[fy])})
    out = d[keep].reset_index(drop=True)
    rep = C.ensure(cfg, "reports")
    logdf = pd.DataFrame(rows)
    logdf.to_csv(rep / "cleaning_log.csv", index=False)
    log.info("cleaning: %d -> %d factories", len(d), len(out))
    return out, logdf
