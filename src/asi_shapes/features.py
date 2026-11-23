"""Leakage-safe features.

Allowed:  size (persons engaged), money ratios, capital/output/wage levels RELATIVE to the same NIC-2 x year
          median, investment rate, asset age, input/import structure, ownership and sector descriptors.
Never:    worker / contract / supervisory / other counts or shares, span of control, wages by category, shape,
          automation stage (all of these are built from, or can reveal, the label).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_BUILDING_COLUMNS = {"p_male", "p_female", "p_trans", "p_direct", "p_contract", "p_sup", "p_other", "p_unpaid",
                          "p_total_workers", "base", "base_share", "contract_share", "span", "shape",
                          "automation_stage", "rep_direct", "rep_total_workers", "rep_total_emp"}
REF_COLS = ["log_cap_pp", "log_output_pp", "log_wage_pp", "log_kwh_pp"]
STATE_COLS = ["log_wage_pp", "log_persons"]


def _log(s: pd.Series) -> pd.Series:
    return np.log(s.where(s > 0))


def catstr(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce").round()
    return v.astype("Int64").astype("string").fillna("missing").astype(str)


class IndustryReference:
    """Median log money levels per (year, NIC-2); fallbacks: latest year of that NIC-2, then global latest year."""

    def __init__(self, table: dict[str, dict[str, float]], latest: dict[str, dict[str, float]],
                 global_: dict[str, float], state: dict[str, dict[str, float]] | None = None):
        self.table, self.latest, self.global_ = table, latest, global_
        # state x year medians relative to the national median of that year (labour-market context; label-free)
        self.state = state or {}

    @classmethod
    def fit(cls, raw: pd.DataFrame, cfg: dict | None = None) -> "IndustryReference":
        d = pd.DataFrame({"fy": raw["fy"], "nic2": raw["nic2"]})
        pers = raw["persons"]
        d["log_cap_pp"] = _log(capital_measures(raw, cfg)["close"] / pers)
        d["log_output_pp"] = _log(raw["output_value"] / pers)
        lab = _labour_cost(raw)
        d["log_wage_pp"] = _log(lab / pers)
        d["log_kwh_pp"] = _log(_col(raw, "kwh") / pers)
        g = d.groupby(["fy", "nic2"])[REF_COLS].median()
        table = {f"{int(fy)}|{int(n)}": {c: float(v) for c, v in row.items() if pd.notna(v)}
                 for (fy, n), row in g.iterrows()}
        last = int(d["fy"].max())
        latest = {str(int(n)): {c: float(v) for c, v in row.items() if pd.notna(v)}
                  for (fy, n), row in g.iterrows() if int(fy) == last}
        glob = d[d["fy"] == last][REF_COLS].median()
        state = {}
        if "state" in raw.columns:
            s = pd.DataFrame({"fy": raw["fy"], "state": pd.to_numeric(raw["state"], errors="coerce"),
                              "log_wage_pp": d["log_wage_pp"], "log_persons": _log(pers)})
            nat = s.groupby("fy")[STATE_COLS].median()
            gs = s.groupby(["fy", "state"])[STATE_COLS].median()
            for (fy, st), row in gs.iterrows():
                state[f"{int(fy)}|{int(st)}"] = {c: float(row[c] - nat.loc[fy, c]) for c in STATE_COLS
                                                 if pd.notna(row[c])}
        return cls(table, latest, {c: float(v) for c, v in glob.items() if pd.notna(v)}, state)

    def to_dict(self) -> dict:
        return {"table": self.table, "latest": self.latest, "global": self.global_, "state": self.state}

    @classmethod
    def from_dict(cls, d: dict) -> "IndustryReference":
        return cls(d["table"], d["latest"], d["global"], d.get("state"))

    def apply_state(self, fy: pd.Series, state: pd.Series) -> pd.DataFrame:
        """Relative state labour-market context; 0 (= national median) when unknown."""
        st = pd.to_numeric(state, errors="coerce")
        keys = [f"{int(y)}|{int(s)}" if pd.notna(y) and pd.notna(s) else "" for y, s in zip(fy.values, st.values)]
        out = pd.DataFrame([{c: self.state.get(k, {}).get(c, 0.0) for c in STATE_COLS} for k in keys],
                           index=fy.index)
        return out

    def apply(self, fy: pd.Series, nic2: pd.Series) -> pd.DataFrame:
        keys = pd.DataFrame({"fy": fy.values, "nic2": nic2.values})
        uniq = keys.drop_duplicates()
        rows = []
        for y, n in zip(uniq["fy"].values, uniq["nic2"].values):
            row = None
            if pd.notna(y) and pd.notna(n):
                row = self.table.get(f"{int(y)}|{int(n)}") or self.latest.get(str(int(n)))
            row = row or self.global_
            rows.append({c: row.get(c, self.global_.get(c, np.nan)) for c in REF_COLS})
        u = pd.concat([uniq.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
        out = keys.merge(u, on=["fy", "nic2"], how="left")[REF_COLS]
        out.index = fy.index
        return out


def _col(d: pd.DataFrame, c: str) -> pd.Series:
    if c not in d.columns:
        return pd.Series(np.nan, index=d.index, dtype="float64")
    return pd.to_numeric(d[c], errors="coerce").astype("float64")


def capital_measures(d: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Capital stock (close/open) and additions on the basis set in config `capital.basis`.

    `net` (used for the real ASI run): about 47% of open factories report Block C on a net-value basis only
    (gross opening/closing blank), so the stock is the NET value of fixed assets for every factory. A record without
    a net value (API input) falls back to its gross value. `gross`: the original gross-value definitions.
    Returns columns close, open, addition, dep_year.
    """
    basis = ((cfg or {}).get("capital") or {}).get("basis", "gross")
    out = pd.DataFrame(index=d.index)
    if basis == "net":
        out["close"] = _col(d, "net_close").where(lambda s: s > 0).fillna(_col(d, "gross_close"))
        out["open"] = _col(d, "net_open").fillna(_col(d, "gross_open"))
    else:
        out["close"] = _col(d, "gross_close")
        out["open"] = _col(d, "gross_open")
    out["addition"] = _col(d, "gross_addition")
    out["dep_year"] = _col(d, "dep_year")
    return out


def _labour_cost(d: pd.DataFrame) -> pd.Series:
    sup = d[["bonus", "pf", "welfare"]].fillna(0).sum(axis=1) if {"bonus", "pf", "welfare"} <= set(d.columns) else 0.0
    return d["wages_total"] + sup


def build_features(raw: pd.DataFrame, ref: IndustryReference, cfg: dict) -> pd.DataFrame:
    """raw: harmonised/cleaned factory rows (or an API record). Returns feature frame (aligned index) with the
    model columns plus helper columns fy, nic2_num, winsor_group."""
    d = raw
    pers = d["persons"].astype(float)
    f = pd.DataFrame(index=d.index)
    f["log_persons"] = _log(pers)
    k = capital_measures(d, cfg)
    cap_pp = k["close"] / pers
    out_pp = d["output_value"] / pers
    lab = _labour_cost(d)
    r = ref.apply(d["fy"], d["nic2"])
    f["rel_cap_pp"] = _log(cap_pp) - r["log_cap_pp"]
    f["rel_output_pp"] = _log(out_pp) - r["log_output_pp"]
    f["rel_wage_pp"] = _log(lab / pers) - r["log_wage_pp"]
    f["labour_cost_share"] = (lab / d["output_value"]).where(d["output_value"] > 0)
    f["investment_rate"] = (k["addition"] / k["open"]).where(k["open"] > 0)
    f["dep_rate"] = (k["dep_year"] / k["open"]).where(k["open"] > 0)
    gc = _col(d, "gross_close")
    f["net_to_gross"] = (_col(d, "net_close") / gc).where(gc > 0)
    f["input_share"] = (d["input_value"] / d["output_value"]).where(d["output_value"] > 0)
    f["import_share"] = (d["import_value"].fillna(0) / d["input_value"]).where(d["input_value"] > 0)
    f["export_share"] = (d["export_share"] / 100.0).clip(0, 1)
    yip = pd.to_numeric(d["year_initial_production"], errors="coerce")
    yip = yip.where((yip > 1800) & (yip <= d["fy"] + 1))
    f["age"] = (d["fy"] - yip).clip(0, 150)
    f["year_index"] = d["fy"] - 2016
    f["nic2"] = catstr(d["nic2"])
    for c in ("type_of_org", "foreign_share", "iso_cert", "rd_unit", "rural_urban", "formal_training"):
        f[c] = catstr(d[c]) if c in d.columns else "missing"
    # ---- extended set (used by `improve` only) ----
    nc = k["close"]
    f["pm_share"] = (_col(d, "pm_net_close") / nc).where(nc > 0).clip(0, 1.5)
    f["it_share"] = (_col(d, "it_net_close") / nc).where(nc > 0).clip(0, 1.5)
    f["pm_invest_rate"] = (_col(d, "pm_addition") / k["open"]).where(k["open"] > 0)
    f["rel_kwh_pp"] = _log(_col(d, "kwh") / pers) - r["log_kwh_pp"]
    outv = _col(d, "output_value")
    share = lambda num: (num / outv).where(outv > 0)
    f["energy_share"] = share(_col(d, "energy_cost"))
    ind = _col(d, "input_indigenous")
    f["basic_input_share"] = (_col(d, "input_basic") / ind).where(ind > 0)
    f["rd_share"] = share(_col(d, "f_rd_exp"))
    f["repair_share"] = share(_col(d, "f_rep_building").fillna(0) + _col(d, "f_rep_other").fillna(0)).where(
        _col(d, "f_rep_building").notna() | _col(d, "f_rep_other").notna())
    f["rent_share"] = share(_col(d, "f_rent_pm").fillna(0) + _col(d, "f_rent_building").fillna(0)).where(
        _col(d, "f_rent_pm").notna() | _col(d, "f_rent_building").notna())
    f["interest_share"] = share(_col(d, "f_interest"))
    sc = ref.apply_state(d["fy"], d["state"] if "state" in d.columns else pd.Series(np.nan, index=d.index))
    f["state_rel_wage"] = sc["log_wage_pp"].values
    f["state_rel_size"] = sc["log_persons"].values
    f["fy"] = d["fy"].values
    f["winsor_group"] = f["nic2"]
    return f.replace([np.inf, -np.inf], np.nan)


def feature_sets(cfg: dict) -> dict[str, list[str]]:
    fc = cfg["features"]
    core, wage, cat = list(fc["numeric_core"]), list(fc["numeric_wage"]), list(fc["categorical"])
    allf = core + wage + cat
    return {
        "all": allf,
        "automation_only": list(fc["automation_only"]),
        "no_wage": core + cat,
        "no_year": [c for c in allf if c != "year_index"],
        "plus_formal_training": allf + ["formal_training"],
        "extended": allf + list(fc.get("numeric_extra", [])),
        "automation_extended": list(fc["automation_only"]) + list(fc.get("automation_extra", [])),
    }


def numeric_of(cols: list[str], cfg: dict) -> list[str]:
    fc = cfg["features"]
    num = set(fc["numeric_core"]) | set(fc["numeric_wage"]) | set(fc.get("numeric_extra", []))
    return [c for c in cols if c in num]


def categorical_of(cols: list[str], cfg: dict) -> list[str]:
    return [c for c in cols if c not in numeric_of(cols, cfg)]


def assert_no_leakage(cols: list[str]) -> None:
    bad = [c for c in cols if c in LABEL_BUILDING_COLUMNS or c.startswith("p_")]
    if bad:
        raise AssertionError(f"Label-building columns used as features: {bad}")
