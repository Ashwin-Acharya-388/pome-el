"""Web/API input in ASI column codes (2023-24 schedule layout) -> the internal factory record.

Field keys are the ASI variable names of the 2023-24 unit-level files. Items of the long blocks (C, E, H, I, J) carry
their row number: `E5_EI6` = Block E, row 5 (workers through contractors), EI6 (average number of persons worked).
Row meanings were verified on the real files (see config/config.yaml `block_totals`, `block_rows`, and the
staff-category crosswalk for the 10-item 2023-24 Block E layout).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as C

E_ROWS_2023 = {1: ("male", "Male workers, directly employed"), 2: ("female", "Female workers, directly employed"),
               3: ("transgender", "Transgender workers, directly employed"),
               5: ("contract", "Workers employed through contractors"),
               7: ("supervisory", "Supervisory and managerial staff"), 8: ("other", "Other employees"),
               9: ("unpaid", "Unpaid family members / proprietors / co-op members")}

# key, block, label, type, unit, required, help
FIELDS: list[dict] = [
    {"key": "fy", "block": "A", "label": "Survey year (yr)", "type": "year", "required": True,
     "help": "Financial year of the return"},
    {"key": "a5", "block": "A", "label": "Industry code as per return (5-digit NIC-2008)", "type": "int",
     "required": True, "help": "e.g. 13921. Manufacturing = divisions 10-33"},
    {"key": "a7", "block": "A", "label": "State code", "type": "select", "help": "Used for state labour-market context"},
    {"key": "a9", "block": "A", "label": "Sector", "type": "select"},
    {"key": "a11", "block": "A", "label": "Number of units covered by the return", "type": "int",
     "help": "The models were trained on single-unit returns (1)"},
    {"key": "bonus", "block": "A", "label": "Bonus", "type": "money"},
    {"key": "pf", "block": "A", "label": "Contribution to provident & other funds", "type": "money"},
    {"key": "welfare", "block": "A", "label": "Workmen & staff welfare expenses", "type": "money"},
    {"key": "expshare", "block": "A", "label": "Share (%) of products directly exported", "type": "pct"},
    {"key": "b02", "block": "B", "label": "Type of organisation", "type": "select"},
    {"key": "b04", "block": "B", "label": "ISO 14000 certification", "type": "select"},
    {"key": "b05", "block": "B", "label": "Year of initial production", "type": "int"},
    {"key": "b08", "block": "B", "label": "Foreign entities in share capital", "type": "select"},
    {"key": "b09", "block": "B", "label": "R&D unit in the factory", "type": "select"},
    {"key": "C10_c_112", "block": "C", "label": "Total fixed assets (row 10): net value, opening", "type": "money"},
    {"key": "C10_c_113", "block": "C", "label": "Total fixed assets (row 10): net value, closing", "type": "money",
     "required": True},
    {"key": "C10_c_15", "block": "C", "label": "Total fixed assets (row 10): actual addition during the year",
     "type": "money", "help": "Capital investment"},
    {"key": "C10_c_19", "block": "C", "label": "Total fixed assets (row 10): depreciation during the year",
     "type": "money"},
    {"key": "C3_c_113", "block": "C", "label": "Plant & machinery (row 3): net value, closing", "type": "money"},
    {"key": "C3_c_15", "block": "C", "label": "Plant & machinery (row 3): actual addition", "type": "money"},
    {"key": "C5_c_113", "block": "C", "label": "Computer equipment & software (row 5): net value, closing",
     "type": "money"},
]
for r, (_, lab) in E_ROWS_2023.items():
    FIELDS.append({"key": f"E{r}_EI6", "block": "E", "label": f"{lab} (row {r}): average number of persons worked",
                   "type": "count", "required": r in (1, 5)})
for r, (_, lab) in E_ROWS_2023.items():
    FIELDS.append({"key": f"E{r}_EI8", "block": "E", "label": f"{lab} (row {r}): wages/salaries", "type": "money"})
FIELDS += [
    {"key": "F2A", "block": "F", "label": "Repair & maintenance of buildings and other construction", "type": "money"},
    {"key": "F2B", "block": "F", "label": "Repair & maintenance of other fixed assets", "type": "money"},
    {"key": "F6", "block": "F", "label": "Rent paid for plant & machinery and other fixed assets", "type": "money"},
    {"key": "F7", "block": "F", "label": "Expenses on research & development", "type": "money"},
    {"key": "F8", "block": "F", "label": "Rent paid for buildings", "type": "money"},
    {"key": "F9", "block": "F", "label": "Rent paid for land / royalties", "type": "money"},
    {"key": "F10", "block": "F", "label": "Interest paid", "type": "money"},
    {"key": "H23_HI6", "block": "H", "label": "Total inputs, indigenous (row 23): purchase value", "type": "money"},
    {"key": "H12_HI6", "block": "H", "label": "Total basic items (row 12): purchase value", "type": "money"},
    {"key": "H15_HI6", "block": "H", "label": "Electricity own generated (row 15): value", "type": "money"},
    {"key": "H16_HI6", "block": "H", "label": "Electricity purchased and consumed (row 16): value", "type": "money"},
    {"key": "H17_HI6", "block": "H", "label": "Petrol, diesel, oil, lubricants (row 17): value", "type": "money"},
    {"key": "H18_HI6", "block": "H", "label": "Coal (row 18): value", "type": "money"},
    {"key": "H19_HI6", "block": "H", "label": "Other fuel (row 19): value", "type": "money"},
    {"key": "H15_HI5", "block": "H", "label": "Electricity own generated (row 15): quantity, kWh", "type": "qty"},
    {"key": "H16_HI5", "block": "H", "label": "Electricity purchased and consumed (row 16): quantity, kWh", "type": "qty"},
    {"key": "I7_II6", "block": "I", "label": "Total imported inputs (row 7): purchase value", "type": "money"},
    {"key": "J12_J113", "block": "J", "label": "Total products & by-products (row 12): ex-factory value",
     "type": "money", "help": "Needed for the observed performance; the advice itself does not need it"},
]
SELECT_MAP = {"a7": "a7", "a9": "a9", "b02": "b02", "b04": "b04", "b08": "b08", "b09": "b09"}
BLOCK_TITLES = {"A": "Block A - Identification and labour-related costs", "B": "Block B - Owner details",
                "C": "Block C - Fixed assets", "E": "Block E - Employment (2023-24 layout, 10 rows)",
                "F": "Block F - Other expenses", "H": "Block H - Indigenous inputs", "I": "Block I - Imported inputs",
                "J": "Block J - Products and by-products"}


def value_labels(cfg: dict) -> dict:
    p = C.path(cfg, "crosswalk").parent / "asi_2023_24_value_labels.json"
    return json.loads(p.read_text())["fields"] if p.exists() else {}


def form_spec(cfg: dict) -> dict:
    vl = value_labels(cfg)
    fields = []
    for f in FIELDS:
        f = dict(f)
        f.setdefault("required", False)
        if f["type"] == "select":
            f["options"] = vl.get(SELECT_MAP[f["key"]], {}).get("values", {})
        if f["type"] == "year":
            f["options"] = {str(k): v for k, v in cfg["year_labels"].items()}
        fields.append(f)
    return {"fields": fields, "blocks": BLOCK_TITLES,
            "note": "Field keys are ASI 2023-24 variable names; long-block items carry their row number "
                    "(e.g. E5_EI6 = Block E row 5, average persons worked). Rupee values as reported (Rs)."}


class InputError(ValueError):
    pass


def _f(rec: dict, k: str) -> float | None:
    v = rec.get(k)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise InputError(f"{k}: '{v}' is not a number")
    if np.isnan(x):
        return None
    return x


def _sum(rec, keys):
    vals = [_f(rec, k) for k in keys]
    return None if all(v is None for v in vals) else float(sum(v or 0.0 for v in vals))


def to_record(rec: dict, cfg: dict) -> tuple[dict, list[str]]:
    """ASI-coded input -> internal advisor record. Returns (record, warnings)."""
    warn: list[str] = []
    for f in FIELDS:
        if f["key"] in rec and f["type"] in ("money", "count", "qty") and (_f(rec, f["key"]) or 0) < 0:
            raise InputError(f"{f['key']}: must not be negative")
    nic5 = _f(rec, "a5")
    if nic5 is None:
        raise InputError("a5 (5-digit NIC code) is required")
    nic2 = int(nic5 // 1000)
    lo, hi = cfg["clean"]["nic2_range"]
    if not lo <= nic2 <= hi:
        raise InputError(f"a5 = {int(nic5)} is division {nic2}; only manufacturing divisions {lo}-{hi} are covered")
    fy = int(_f(rec, "fy") or max(cfg["years"]))
    out: dict = {"nic2": nic2, "fy": fy}
    for code, nm in (("a7", "state"), ("a9", "rural_urban"), ("b02", "type_of_org"), ("b04", "iso_cert"),
                     ("b05", "year_initial_production"), ("b08", "foreign_share"), ("b09", "rd_unit"),
                     ("expshare", "export_share"), ("bonus", "bonus"), ("pf", "pf"), ("welfare", "welfare")):
        v = _f(rec, code)
        if v is not None:
            out[nm] = v
    for r, (nm, _) in E_ROWS_2023.items():
        out[nm] = _f(rec, f"E{r}_EI6") or 0.0
    if out["male"] + out["female"] + out["transgender"] + out["contract"] <= 0:
        raise InputError("Block E: at least one production worker is needed (rows 1, 2, 3 or 5, EI6)")
    w = _sum(rec, [f"E{r}_EI8" for r in E_ROWS_2023])
    if w is not None:
        out["wages_total"] = w
    m = {"net_open": "C10_c_112", "net_close": "C10_c_113", "gross_addition": "C10_c_15", "dep_year": "C10_c_19",
         "pm_net_close": "C3_c_113", "pm_addition": "C3_c_15", "it_net_close": "C5_c_113",
         "f_rep_building": "F2A", "f_rep_other": "F2B", "f_rent_pm": "F6", "f_rd_exp": "F7", "f_rent_building": "F8",
         "f_rent_land": "F9", "f_interest": "F10", "input_indigenous": "H23_HI6", "input_basic": "H12_HI6",
         "input_imported": "I7_II6", "output_value": "J12_J113"}
    for nm, code in m.items():
        v = _f(rec, code)
        if v is not None:
            out[nm] = v
    if not (out.get("net_close") or 0) > 0:
        raise InputError("C10_c_113 (net closing value of total fixed assets) must be positive")
    e = _sum(rec, [f"H{r}_HI6" for r in range(15, 20)])
    if e is not None:
        out["energy_cost"] = e
    k = _sum(rec, ["H15_HI5", "H16_HI5"])
    if k is not None:
        out["kwh"] = k
    if "input_indigenous" in out or "input_imported" in out:
        out["input_value"] = out.get("input_indigenous", 0.0) + out.get("input_imported", 0.0)
        out["import_value"] = out.get("input_imported", 0.0)
    units = _f(rec, "a11")
    if units is not None and units != 1:
        warn.append("a11 > 1: this is a joint return; the models were trained on single-unit returns only.")
    if fy not in cfg["years"]:
        warn.append(f"Year {fy} is outside the training window; the latest industry medians are used.")
    if "output_value" not in out:
        warn.append("J12_J113 not given: observed performance cannot be shown (the advice does not need it).")
    if "net_open" not in out:
        warn.append("C10_c_112 not given: investment rate cannot be computed and is treated as missing.")
    return out, warn


EXAMPLE = {  # made-up, typical-looking textile factory; NOT a real ASI record
    "fy": 2023, "a5": 13921, "a7": 33, "a9": 2, "a11": 1, "bonus": 2400000, "pf": 3100000, "welfare": 900000,
    "expshare": 20, "b02": 7, "b04": 2, "b05": 2009, "b08": 2, "b09": 3,
    "C10_c_112": 152000000, "C10_c_113": 160000000, "C10_c_15": 21000000, "C10_c_19": 13000000,
    "C3_c_113": 98000000, "C3_c_15": 15000000, "C5_c_113": 1200000,
    "E1_EI6": 140, "E2_EI6": 60, "E3_EI6": 0, "E5_EI6": 25, "E7_EI6": 9, "E8_EI6": 14, "E9_EI6": 0,
    "E1_EI8": 30800000, "E2_EI8": 10200000, "E5_EI8": 4500000, "E7_EI8": 10800000, "E8_EI8": 5600000,
    "F2A": 800000, "F2B": 2600000, "F6": 0, "F7": 0, "F8": 1200000, "F9": 0, "F10": 6400000,
    "H23_HI6": 410000000, "H12_HI6": 330000000, "H16_HI6": 21000000, "H17_HI6": 2500000, "H18_HI6": 0,
    "H19_HI6": 1500000, "H15_HI5": 0, "H16_HI5": 2600000, "I7_II6": 18000000, "J12_J113": 560000000,
}
