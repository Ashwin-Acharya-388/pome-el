"""Turn the raw ASI blocks of one year into one standardised factory-year table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import io as aio
from .crosswalk import OPTIONAL_BLOCKS, ColumnResolutionError, Resolver, staff_map
from .utils import log

DERIVED = {"direct_workers_subtotal": "rep_direct", "total_workers": "rep_total_workers",
           "total_employees": "rep_total_emp"}
BASE_CATS = ["male_workers_direct", "female_workers_direct", "transgender_workers_direct", "contract_workers",
             "supervisory_managerial_staff", "other_employees", "unpaid_family_proprietor_coop"]
SHORT = {"male_workers_direct": "male", "female_workers_direct": "female", "transgender_workers_direct": "trans",
         "contract_workers": "contract", "supervisory_managerial_staff": "sup", "other_employees": "other",
         "unpaid_family_proprietor_coop": "unpaid"}


F_COLS = ["f_rep_building", "f_rep_other", "f_op_exp", "f_insurance", "f_rent_pm", "f_rd_exp", "f_rent_building",
          "f_rent_land", "f_interest"]


class RecodeError(RuntimeError):
    pass


def _renamed(df: pd.DataFrame, mapping: dict[str, str], keep: list[str] | None = None) -> pd.DataFrame:
    inv = {v: k for k, v in mapping.items()}
    out = df[list(inv)].rename(columns=inv)
    return out[[c for c in out.columns if keep is None or c in keep]]


def nic2_from(nic5: pd.Series | None, nic4: pd.Series | None) -> pd.Series:
    """Numeric NIC-2008 division. 5-digit codes //1000 (codes < 10000 are divisions 01-09), 4-digit //100."""
    def f(s, div, floor):
        v = aio.to_num(s)
        out = np.floor(v / div)
        return out.where(v >= floor, 0.0).where(v.notna())
    r = None
    if nic5 is not None:
        r = f(nic5, 1000, 10000)
    if nic4 is not None:
        r4 = f(nic4, 100, 1000)
        r = r4 if r is None else r.fillna(r4)
    return r.astype("float64")


def detect_total_row(df: pd.DataFrame, sno: str, val: str, min_factories: int = 20) -> tuple[bool, float | None]:
    """True if the highest row number holds the sum of the other rows (derived total, would double count)."""
    s = pd.to_numeric(df[sno], errors="coerce")
    if s.notna().sum() == 0:
        return False, None
    cand = s.max()
    v = pd.to_numeric(df[val], errors="coerce")
    is_c = s == cand
    cand_vals = df.loc[is_c].assign(_v=v[is_c]).groupby("dsl")["_v"].sum()
    others = df.loc[~is_c & s.notna()].assign(_v=v[~is_c & s.notna()]).groupby("dsl")["_v"].sum()
    j = pd.concat([cand_vals.rename("c"), others.rename("o")], axis=1).dropna()
    j = j[(j["c"].abs() + j["o"].abs()) > 0]
    if len(j) < min_factories:
        return False, cand
    rel = (j["c"] - j["o"]).abs() / np.maximum(j["o"].abs(), 1.0)
    return bool((rel < 0.01).mean() >= 0.90), float(cand)


def apply_block_total(d: pd.DataFrame, sno: str, val: str, spec: dict | None, min_match: float,
                      label: str, block: str, notes: list, qa: list | None = None) -> pd.DataFrame | None:
    """Keep only the configured grand-total row of a long block, if the data confirm it.

    `spec` = {"total": row number, "parts": [row numbers] or "others"}. The total is accepted when it equals the
    sum of its parts (0.5% / Rs 2 tolerance) for at least `min_match` of factories with non-zero values.
    Factories without a total row keep their part rows. Returns None (caller falls back) if not confirmed.
    """
    if not spec or sno not in d.columns:
        return None
    tot = float(spec["total"])
    parts = spec.get("parts", "others")
    s = pd.to_numeric(d[sno], errors="coerce")
    v = pd.to_numeric(d[val], errors="coerce").fillna(0.0)
    if not (s == tot).any():
        notes.append(f"{label}: block {block} has no row {int(tot)}; configured total not used")
        return None
    t = v[s == tot].groupby(d.loc[s == tot, "dsl"]).sum()
    pm = (s != tot) if parts == "others" else s.isin([float(x) for x in parts])
    comp = v[pm].groupby(d.loc[pm, "dsl"]).sum().reindex(t.index).fillna(0.0)
    nz = (t.abs() + comp.abs()) > 0
    match = float(np.isclose(t[nz], comp[nz], rtol=0.005, atol=2.0).mean()) if nz.any() else np.nan
    has_tot = d["dsl"].isin(t.index)
    row = {"year": label, "block": block, "total_row": int(tot), "parts": str(parts), "factories": int(d["dsl"].nunique()),
           "with_total_row": int(t.size), "nonzero": int(nz.sum()), "match_share": match}
    if not (match >= min_match):
        row["used"] = False
        if qa is not None:
            qa.append(row)
        notes.append(f"{label}: block {block} row {int(tot)} matched its parts for only {match:.1%} -> generic detector")
        return None
    row["used"] = True
    if qa is not None:
        qa.append(row)
    notes.append(f"{label}: block {block} uses total row {int(tot)} (= {parts}; matches {match:.1%} of "
                 f"{int(nz.sum())} factories); {int((~has_tot).groupby(d['dsl']).all().sum())} factories without it use their part rows")
    return pd.concat([d[s == tot], d[~has_tot & pm]])


def year_spec(cfg: dict, key: str, fy: int) -> dict:
    """cfg[key] with the per-year override cfg[key + '_by_year'][fy] merged in, block by block (layouts that
    changed in a given year, e.g. the 14-row Block C of 2024-25)."""
    base = dict(cfg.get(key, {}))
    for blk, spec in (cfg.get(key + "_by_year", {}) or {}).get(int(fy), {}).items():
        base[blk] = spec
    return base


def row_sums(d: pd.DataFrame, sno: str, specs: dict | None) -> pd.DataFrame:
    """Per-factory sums of selected row numbers, e.g. {"kwh": {"rows": [15, 16], "field": "qty", "unit": 28}}.
    Factories present in the block but without the row get 0."""
    out = pd.DataFrame(index=pd.Index(d["dsl"].unique(), name="dsl"))
    for nm, sp_ in (specs or {}).items():
        f = sp_["field"]
        if f not in d.columns:
            out[nm] = np.nan
            continue
        m = pd.to_numeric(d[sno], errors="coerce").isin([float(r) for r in sp_["rows"]])
        if "unit" in sp_ and "unit" in d.columns:
            m &= pd.to_numeric(d["unit"], errors="coerce") == float(sp_["unit"])
        v = pd.to_numeric(d.loc[m, f], errors="coerce")
        out[nm] = v.groupby(d.loc[m, "dsl"]).sum().reindex(out.index).fillna(0.0)
    return out


def _long_sum(cfg, res, fy, block, notes, name, tqa=None, extra: dict | None = None) -> pd.Series | None:
    df = aio.read_block(cfg, fy, block)
    if df is None:
        notes.append(f"block {block} missing for {cfg['year_labels'][fy]}")
        return None
    try:
        mp, lg = res.resolve(df, block, fy)
    except ColumnResolutionError as e:
        notes.append(f"{e} -> block ignored")
        return None
    d = _renamed(df, mp)
    d["dsl"] = aio.key_str(d["dsl"])
    d["value"] = aio.to_num(d["value"])
    if extra is not None and "item" in d.columns:
        rs = row_sums(d, "item", year_spec(cfg, "block_rows", fy).get(block))
        if len(rs.columns):
            extra[block] = rs
    if "item" in d.columns:
        txt = d["item"].astype("string").str.upper().str.contains("TOTAL", na=False)
        if txt.any():
            d = d[~txt]
            notes.append(f"block {block}: dropped {int(txt.sum())} rows labelled TOTAL")
        d["item_n"] = aio.to_num(d["item"])
        bt = year_spec(cfg, "block_totals", fy)
        kept = apply_block_total(d, "item_n", "value", bt.get(block), bt.get("min_match", 0.9),
                                 cfg["year_labels"][fy], block, notes, tqa)
        if kept is not None:
            d = kept
        else:
            tot, cand = detect_total_row(d.rename(columns={"item_n": "sno"}), "sno", "value")
            if tot:
                d = d[d["item_n"] != cand]
                notes.append(f"block {block}: detected derived total row {cand}, dropped")
    return d.groupby("dsl")["value"].sum(min_count=1).rename(name)


def harmonise_year(cfg: dict, fy: int, res: Resolver | None = None,
                   tqa: list | None = None) -> tuple[pd.DataFrame, list, list, list]:
    """Returns (table, column_resolution_log, staff_recode_qa_rows, notes). `tqa` collects block-total checks."""
    res = res or Resolver(cfg)
    label = cfg["year_labels"][int(fy)]
    notes: list[str] = []
    rlog: list[dict] = []
    qa: list[dict] = []

    # ---- Block A -----------------------------------------------------------------------------
    a_raw = aio.read_block(cfg, fy, "A")
    if a_raw is None:
        raise FileNotFoundError(f"No Block A file found for {label} under {aio.year_dir(cfg, fy) or C.path(cfg, 'raw')}")
    mp, lg = res.resolve(a_raw, "A", fy)
    rlog += lg
    a = _renamed(a_raw, mp)
    a["dsl"] = aio.key_str(a["dsl"])
    n0 = len(a)
    a = a.drop_duplicates("dsl", keep="first")
    if len(a) < n0:
        notes.append(f"{label}: {n0 - len(a)} duplicate DSL rows dropped in Block A")
    for c in a.columns:
        if c != "dsl":
            a[c] = aio.to_num(a[c])
    # multiplier sanity: documented as 8-decimal numbers, check it is not an unscaled integer
    m = a["multiplier"]
    if m.notna().any() and (m.dropna() % 1 == 0).mean() > 0.99 and m.median() >= 1e6:
        a["multiplier"] = m / 1e8
        notes.append(f"{label}: multiplier looked like integers scaled by 1e8 -> divided by 1e8")
    a["nic2"] = nic2_from(a.get("nic5_return"), a.get("nic4_frame"))
    a["nic4"] = np.floor(aio.to_num(a["nic5_return"]) / 10) if "nic5_return" in a else a.get("nic4_frame")
    for c in ("n_units", "status", "scheme", "rural_urban", "export_share", "cost_of_production", "bonus", "pf",
              "welfare", "days_total"):
        if c not in a.columns:
            a[c] = np.nan
    a["fy"] = int(fy)
    a["year_label"] = label
    t = a

    # ---- Block B -----------------------------------------------------------------------------
    b_raw = aio.read_block(cfg, fy, "B")
    bcols = ["type_of_org", "iso_cert", "year_initial_production", "months_operation", "foreign_share", "rd_unit",
             "formal_training"]
    if b_raw is not None:
        mp, lg = res.resolve(b_raw, "B", fy)
        rlog += lg
        b = _renamed(b_raw, mp)
        b["dsl"] = aio.key_str(b["dsl"])
        b = b.drop_duplicates("dsl")[["dsl"] + [c for c in bcols if c in b.columns]]
        for c in b.columns:
            if c != "dsl":
                b[c] = aio.to_num(b[c])
        t = t.merge(b, on="dsl", how="left")
    else:
        notes.append(f"{label}: Block B missing")
    for c in bcols:
        if c not in t.columns:
            t[c] = np.nan

    # ---- Block C -----------------------------------------------------------------------------
    c_raw = aio.read_block(cfg, fy, "C")
    if c_raw is None:
        raise FileNotFoundError(f"No Block C file found for {label}")
    mp, lg = res.resolve(c_raw, "C", fy)
    rlog += lg
    c = _renamed(c_raw, mp)
    c["dsl"] = aio.key_str(c["dsl"])
    ccols = [x for x in ["gross_open", "gross_addition", "gross_close", "net_open", "net_close", "dep_year"]
             if x in c.columns]
    for x in ccols + ["asset_sno"]:
        c[x] = aio.to_num(c[x])
    c_rows = row_sums(c, "asset_sno", year_spec(cfg, "block_rows", fy).get("C"))
    bt = year_spec(cfg, "block_totals", fy)
    kept = apply_block_total(c, "asset_sno", "gross_close", bt.get("C"), bt.get("min_match", 0.9), label, "C",
                             notes, tqa)
    if kept is not None:
        c = kept
    else:
        is_total, cand = detect_total_row(c, "asset_sno", "gross_close")
        if is_total:
            c = c[c["asset_sno"] != cand]
            notes.append(f"{label}: Block C row {int(cand)} is a derived total; dropped to avoid double counting")
    capital = c.groupby("dsl")[ccols].sum(min_count=1)
    t = t.merge(capital, left_on="dsl", right_index=True, how="left")
    if len(c_rows.columns):
        t = t.merge(c_rows, left_on="dsl", right_index=True, how="left")
    for x in ["gross_open", "gross_addition", "gross_close", "net_open", "net_close", "dep_year"]:
        if x not in t.columns:
            t[x] = np.nan

    # ---- Block E (staff recode) -------------------------------------------------------------
    e_raw = aio.read_block(cfg, fy, "E")
    if e_raw is None:
        raise FileNotFoundError(f"No Block E file found for {label}")
    mp, lg = res.resolve(e_raw, "E", fy)
    rlog += lg
    e = _renamed(e_raw, mp)
    e["dsl"] = aio.key_str(e["dsl"])
    for x in e.columns:
        if x != "dsl":
            e[x] = aio.to_num(e[x])
    n_items = C.staff_items(cfg, fy)
    mx = int(e["staff_sno"].max())
    if (n_items == 9 and mx > 9) or (n_items == 10 and mx < 10):
        raise RecodeError(f"{label}: config says {n_items} staff items but the highest row number in Block E is {mx}. "
                          f"Fix staff_layout in config.yaml.")
    smap = staff_map(cfg, n_items)
    e["cat"] = e["staff_sno"].map(smap)
    unmapped = int(e["cat"].isna().sum())
    if unmapped:
        notes.append(f"{label}: {unmapped} Block E rows with unmapped staff row number dropped")
        e = e[e["cat"].notna()]
    e = e.drop_duplicates(["dsl", "cat"], keep="first")
    pers = e.pivot(index="dsl", columns="cat", values="avg_persons")
    for cat in list(smap.values()):
        if cat not in pers.columns:
            pers[cat] = np.nan
    base_present = pers[[c_ for c_ in BASE_CATS if c_ in pers.columns]].fillna(0.0)
    for cat in BASE_CATS:
        if cat not in base_present.columns:
            base_present[cat] = 0.0
    out = pd.DataFrame(index=pers.index)
    for cat in BASE_CATS:
        out["p_" + SHORT[cat]] = base_present[cat]
    out["p_direct"] = out["p_male"] + out["p_female"] + out["p_trans"]
    out["p_total_workers"] = out["p_direct"] + out["p_contract"]
    out["persons"] = out["p_total_workers"] + out["p_sup"] + out["p_other"] + out["p_unpaid"]
    for std, nm in DERIVED.items():
        out[nm] = pers[std] if std in pers.columns else np.nan
    if "wages" in e.columns:
        w = e[e["cat"].isin(BASE_CATS)].groupby("dsl")["wages"].sum(min_count=1)
        out["wages_total"] = w
    else:
        out["wages_total"] = np.nan
    if "mandays_total" in e.columns:
        out["mandays_total"] = e[e["cat"].isin(BASE_CATS)].groupby("dsl")["mandays_total"].sum(min_count=1)
    else:
        out["mandays_total"] = np.nan
    tol = cfg["recode_qa"]["tolerance"]
    worst = 0.0
    for rec, rep in (("p_direct", "rep_direct"), ("p_total_workers", "rep_total_workers"), ("persons", "rep_total_emp")):
        sub = out[out[rep].notna()]
        if len(sub) == 0:
            qa.append({"year": label, "check": rec, "n": 0, "mismatch_share": np.nan, "status": "no reported row"})
            continue
        bad = ((sub[rec] - sub[rep]).abs() > np.maximum(tol * sub[rep].abs(), 1.0)).mean()
        worst = max(worst, float(bad))
        qa.append({"year": label, "check": rec, "n": len(sub), "mismatch_share": float(bad),
                   "status": "FAIL" if bad > cfg["recode_qa"]["fail"] else
                   ("WARN" if bad > cfg["recode_qa"]["warn"] else "ok")})
    if worst > cfg["recode_qa"]["fail"]:
        raise RecodeError(f"{label}: recomputed worker totals disagree with Block E totals for {worst:.0%} of "
                          f"factories; the staff-category recode is probably wrong. See reports/staff_recode_qa.csv")
    keep_e = [c_ for c_ in out.columns if c_ not in DERIVED.values()] + list(DERIVED.values())
    t = t.merge(out[keep_e], left_on="dsl", right_index=True, how="left")

    # ---- Blocks H, I, J ---------------------------------------------------------------------
    extra: dict = {}
    for blk, nm in (("H", "input_indigenous"), ("I", "input_imported"), ("J", "output_j")):
        s = _long_sum(cfg, res, fy, blk, notes, nm, tqa, extra)
        t = t.merge(s, left_on="dsl", right_index=True, how="left") if s is not None else t.assign(**{nm: np.nan})
    for blk, rs in extra.items():
        t = t.merge(rs, left_on="dsl", right_index=True, how="left")
    for blk, specs in cfg.get("block_rows", {}).items():
        for nm in specs:
            if nm not in t.columns:
                t[nm] = np.nan

    # ---- Block F (other expenses; one row per factory, optional) ----------------------------
    f_raw = aio.read_block(cfg, fy, "F")
    fcols = [c_ for c_ in F_COLS]
    if f_raw is not None:
        try:
            mp, lg = res.resolve(f_raw, "F", fy)
            rlog += lg
            f = _renamed(f_raw, mp)
            f["dsl"] = aio.key_str(f["dsl"])
            f = f.drop_duplicates("dsl")
            for x in f.columns:
                if x != "dsl":
                    f[x] = aio.to_num(f[x])
            f = f.rename(columns={x: "f_" + x for x in f.columns if x != "dsl"})
            t = t.merge(f[["dsl"] + [x for x in fcols if x in f.columns]], on="dsl", how="left")
        except ColumnResolutionError as ex:
            notes.append(f"{ex} -> block F ignored")
    else:
        notes.append(f"{label}: Block F missing")
    for x in fcols:
        if x not in t.columns:
            t[x] = np.nan
    inp = t[["input_indigenous", "input_imported"]]
    t["input_value"] = inp.sum(axis=1, min_count=1)
    t["import_value"] = t["input_imported"]
    use_j = t["output_j"].notna() & (t["output_j"] > 0)
    t["output_value"] = np.where(use_j, t["output_j"], t["cost_of_production"])
    t["output_source"] = np.where(use_j, "J", np.where(t["cost_of_production"].notna(), "costop", "none"))
    t["factory_id"] = t["fy"].astype(str) + "_" + t["dsl"].astype(str)
    t["has_block_e"] = t["persons"].notna()
    return t.reset_index(drop=True), rlog, qa, notes


def inspect_year(cfg: dict, fy: int, res: Resolver | None = None) -> list[dict]:
    """Quick report for `asi-shapes inspect`: files, rows, and which standard columns resolve."""
    res = res or Resolver(cfg)
    rows = []
    files = aio.list_block_files(cfg, fy)
    for blk in "ABCEFHIJ":
        fl = files.get(blk)
        if not fl:
            rows.append({"year": cfg["year_labels"][fy], "block": blk, "files": 0, "rows_sample": 0,
                         "status": "optional, absent" if blk in OPTIONAL_BLOCKS else "MISSING (required)",
                         "unresolved_required": "", "columns": ""})
            continue
        df = aio.read_table(fl[0], nrows=2000)
        try:
            res.resolve(df, blk, fy)
            st, miss = "ok", ""
        except ColumnResolutionError as ex:
            st, miss = "UNRESOLVED", str(ex).split("could not resolve ")[1].split(". Columns")[0]
        rows.append({"year": cfg["year_labels"][fy], "block": blk, "files": len(fl), "rows_sample": len(df),
                     "status": st, "unresolved_required": miss, "columns": ";".join(map(str, df.columns))})
    return rows


def harmonise_all(cfg: dict, years: list[int] | None = None) -> pd.DataFrame:
    res = Resolver(cfg)
    out_dir = C.ensure(cfg, "interim")
    rep = C.ensure(cfg, "reports")
    frames, rlog, qa, notes, tqa = [], [], [], [], []
    for fy in years or cfg["years"]:
        if aio.year_dir(cfg, fy) is None:
            log.warning("no raw folder for %s - skipped", cfg["year_labels"][fy])
            notes.append(f"{cfg['year_labels'][fy]}: no raw folder, skipped")
            continue
        t, rl, q, n = harmonise_year(cfg, fy, res, tqa)
        t.to_parquet(out_dir / f"harmonised_{fy}.parquet", index=False)
        frames += [t]
        rlog += rl
        qa += q
        notes += n
        log.info("harmonised %s: %d factories", cfg["year_labels"][fy], len(t))
    pd.DataFrame(rlog).to_csv(rep / "column_resolution.csv", index=False)
    pd.DataFrame(qa).to_csv(rep / "staff_recode_qa.csv", index=False)
    pd.DataFrame({"note": notes}).to_csv(rep / "harmonise_notes.csv", index=False)
    pd.DataFrame(tqa).to_csv(rep / "block_totals_qa.csv", index=False)
    if not frames:
        raise FileNotFoundError("No raw ASI year folders found. Put files in data/raw/<2016-17>/ or run make-synthetic.")
    allt = pd.concat(frames, ignore_index=True)
    allt.to_parquet(out_dir / "harmonised_all.parquet", index=False)
    return allt
