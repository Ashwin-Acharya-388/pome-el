"""Year-by-year replay of the advisor on REAL ASI data, summarised for groups of similar factories (for the website).

For every year y = first+1 .. last unlocked year, the advisor is trained ONLY on years < y and advises every factory
of year y (the same rule as the app: gain >= min_gain, lower end of the gain range > 0, >= 30 comparable factories).
PSL is masked, so factories cannot be followed; groups of similar factories are followed instead, under several
grouping schemes (industry, state, size, automation level, ownership, export orientation, industry x size).
For each group and year: shape mix, median real value added per person (2016-17 prices, WPI-deflated), share advised
to move, and, from y to y+1, whether the group moved toward the shape it was advised and how its value added grew.
The test year (split.test_years) is shown only when replay.include_test_year is true, i.e. after `advisor-test-final`
has run: it is then reported, never used to choose anything.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import advisor as av
from . import benchmark as bm
from . import config as C
from . import evolution as ev
from . import shapes as sp
from .utils import log, write_json

SH = sp.SHAPES
NIC2 = {10: "Food products", 11: "Beverages", 12: "Tobacco products", 13: "Textiles", 14: "Wearing apparel",
        15: "Leather products", 16: "Wood products", 17: "Paper products", 18: "Printing & recorded media",
        19: "Coke & refined petroleum", 20: "Chemicals", 21: "Pharmaceuticals", 22: "Rubber & plastics",
        23: "Non-metallic minerals", 24: "Basic metals", 25: "Fabricated metal products",
        26: "Computers, electronics & optical", 27: "Electrical equipment", 28: "Machinery & equipment",
        29: "Motor vehicles", 30: "Other transport equipment", 31: "Furniture", 32: "Other manufacturing",
        33: "Repair & installation of machinery"}          # NIC-2008 division names
OWNERSHIP = {"1": "Proprietorship & partnership", "2": "Proprietorship & partnership", "3": "Proprietorship & partnership",
             "4": "Government companies", "5": "Government companies", "6": "Public limited companies",
             "7": "Private limited companies", "8": "Co-operatives & others", "9": "Co-operatives & others"}


def _out(cfg: dict):
    d = C.ensure(cfg, "artifacts") / "advisor" / "replay"
    d.mkdir(parents=True, exist_ok=True)
    return d


def hidden_years(cfg: dict) -> set:
    """Years kept off the site: the test year, unless it is released after the one-time final test."""
    if cfg["replay"].get("include_test_year"):
        lock = C.path(cfg, "artifacts") / "advisor" / "final_test.json"
        if not lock.exists():
            raise RuntimeError("replay.include_test_year needs the one-time `advisor-test-final` to have run first")
        return set()
    return set(cfg["split"]["test_years"])


def factory_frame(cfg: dict) -> pd.DataFrame:
    """Advisor frame + real value added per person + grouping keys (row-aligned with advisor.load_inputs)."""
    from . import pipeline as P
    lab, feats = P.load_data(cfg)
    D, mref = av.advisor_frame(cfg, lab, feats)
    keep = lab["output_source"].values == cfg["advisor"]["output_source"]
    L = lab[keep].reset_index(drop=True)
    raw = av.raw_measures(L)
    pi = cfg["automation"]["price_index"]
    defl = L["fy"].map(lambda y: pi.get(int(y), np.nan)).values
    D["log_real_va_pp"] = raw["log_gva_pp"].values - np.log(defl)
    D["real_va_pp_lakh"] = np.exp(D["log_real_va_pp"]) / 1e5
    base = D["fy"].isin(cfg["shapes"]["base_period"])
    lo, hi = D.loc[base, "rel_cap_pp"].quantile([1 / 3, 2 / 3]).values      # fixed on the shape-definition years
    D["g_automation"] = np.where(D["rel_cap_pp"] < lo, "Low", np.where(D["rel_cap_pp"] > hi, "High", "Medium"))
    D.loc[D["rel_cap_pp"].isna(), "g_automation"] = np.nan
    D["g_size"] = bm.size_band(D["_persons"], cfg["benchmark"]["size_bands"]).values
    D["g_industry"] = D["_nic2"].round().astype("Int64").astype(str)
    D["g_state"] = pd.to_numeric(D["_state"], errors="coerce").round().astype("Int64").astype(str)
    D["g_ownership"] = D["type_of_org"].astype(str).map(OWNERSHIP)
    D["g_export"] = np.where(D["export_share"].fillna(0) > 0, "Exporters", "Non-exporters")
    D["g_industry_size"] = D["g_industry"] + "|" + D["g_size"]
    D["g_industry_automation"] = D["g_industry"] + "|" + D["g_automation"].astype(str)
    D["g_state_size"] = D["g_state"] + "|" + D["g_size"]
    D["g_industry_state_size"] = D["g_industry"] + "|" + D["g_state"] + "|" + D["g_size"]
    return D


def rolling_advice(cfg: dict, D: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    """Advice for each year y from a model trained on years < y (cached per year)."""
    out = _out(cfg)
    fy = D["fy"].values
    years = sorted(y for y in set(fy) if y not in hidden_years(cfg))
    meas = cfg["advisor"]["decision_measure"]
    parts = []
    for y in years[1:]:
        f = out / f"advice_{y}.parquet"
        if f.exists() and not force:
            parts.append(pd.read_parquet(f))
            continue
        train = fy < y
        choose = None if len(set(fy[train])) > 1 else {meas: "s_learner"}   # one training year: no inner validation
        adv = ev.fit_window(cfg, D, train, choose=choose)
        m = np.flatnonzero(fy == y)
        A = ev.advise(adv, D.iloc[m])
        g = np.stack([A[f"gain_{s}"].values for s in SH], 1)
        t = A["target_shape"].map({s: i for i, s in enumerate(SH)})
        best = np.where(t.notna(), g[np.arange(len(g)), t.fillna(0).astype(int).values], 0.0)
        P = pd.DataFrame({"row": m, "recommendation": A["recommendation"].values,
                          "target_shape": A["target_shape"].values, "gain_target": best,
                          "gain_diamond": A["gain_diamond"].values, "learner": adv.chosen[meas], "trained_to": y - 1})
        P.to_parquet(f)
        parts.append(P)
        log.info("replay: advised %d factories of %d with a model trained on years < %d (%s); move share %.3f",
                 len(P), y, y, adv.chosen[meas], (P["recommendation"] == "MOVE_TO").mean())
    A = pd.concat(parts, ignore_index=True).set_index("row")
    return A


SCHEMES = {
    "industry": {"title": "Industry", "col": "g_industry", "what": "NIC-2008 manufacturing division"},
    "state": {"title": "State", "col": "g_state", "what": "state where the factory is located"},
    "size": {"title": "Factory size", "col": "g_size", "what": "persons engaged"},
    "automation": {"title": "Automation level", "col": "g_automation",
                   "what": "capital per person compared with the factory's industry (thirds, fixed on 2016-17..2018-19)"},
    "ownership": {"title": "Ownership", "col": "g_ownership", "what": "type of organisation (ASI Block B item 2)"},
    "export": {"title": "Export orientation", "col": "g_export", "what": "whether the factory exports any output"},
    "industry_size": {"title": "Industry × size", "col": "g_industry_size", "what": "industry and size band together"},
    "industry_automation": {"title": "Industry × automation", "col": "g_industry_automation",
                            "what": "industry and automation level together"},
    "state_size": {"title": "State × size", "col": "g_state_size", "what": "state and size band together"},
    "industry_state_size": {"title": "Industry × state × size", "col": "g_industry_state_size",
                            "what": "industry, state and size band together (the most similar factories)"},
}


def _labels(cfg: dict) -> dict:
    from pathlib import Path
    lab = json.load(open(Path(cfg["_root"]) / "config" / "reference" / "asi_2023_24_value_labels.json"))["fields"]
    return {"state": lab["a7"]["values"]}


def group_label(scheme: str, key: str, labels: dict) -> str:
    def ind(k):
        return NIC2.get(int(k), f"NIC {k}") if k.isdigit() else k
    if scheme == "industry":
        return ind(key)
    if scheme == "state":
        return labels["state"].get(key, f"State code {key}")
    if scheme == "size":
        return f"{key} persons"
    if scheme == "automation":
        return f"{key} automation"
    if scheme == "state_size":
        a, b = key.split("|")
        return f"{labels['state'].get(a, f'State code {a}')} · {b} persons"
    if scheme == "industry_state_size":
        a, b, c = key.split("|")
        return f"{ind(a)} · {labels['state'].get(b, f'State code {b}')} · {c}"
    if scheme in ("industry_size", "industry_automation"):
        a, b = key.split("|")
        return f"{ind(a)} · {b + ' persons' if scheme == 'industry_size' else b + ' automation'}"
    return key


def _r(x, k=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), k)


def build_scheme(D: pd.DataFrame, A: pd.DataFrame, scheme: str, cfg: dict, labels: dict) -> dict:
    rp = cfg["replay"]
    col = SCHEMES[scheme]["col"]
    F = D[["fy", col, "shape", "log_real_va_pp", "real_va_pp_lakh", "y_gva_pp"]].copy()
    F = F.join(A[["recommendation", "target_shape", "gain_target"]])
    F = F[F[col].notna() & (F[col].astype(str) != "nan") & ~F["fy"].isin(hidden_years(cfg))]
    years = sorted(F["fy"].unique().tolist())
    groups, pooled = [], []
    for key, G in F.groupby(col):
        series = []
        for y in years:
            g = G[G["fy"] == y]
            n = len(g)
            row = {"year": int(y), "n": int(n)}
            if n >= rp["min_n"]:
                va = g["log_real_va_pp"].dropna()
                row |= {"shape_mix": {s: _r((g["shape"] == s).mean()) for s in SH},
                        "va_lakh": _r(np.exp(va.median()) / 1e5, 3) if len(va) else None,
                        "log_va": _r(va.median()) if len(va) else None,
                        "va_vs_industry": _r(g["y_gva_pp"].median())}
                if g["recommendation"].notna().any():
                    mv = g["recommendation"] == "MOVE_TO"
                    tm = g.loc[mv, "target_shape"].value_counts(normalize=True)
                    row |= {"move_share": _r(mv.mean()),
                            "target_mix": {s: _r(tm.get(s, 0.0)) for s in SH},
                            "mean_gain_movers": _r(g.loc[mv, "gain_target"].mean()) if mv.any() else None}
                    row["advice"] = (f"MOVE_TO:{tm.idxmax()}" if mv.mean() >= rp["majority"] and len(tm) else "STAY")
            series.append(row)
        # transitions y -> y+1 (advice made at y by a model trained on years < y)
        trans = []
        for a, b in zip(series[:-1], series[1:]):
            if "advice" not in a or "shape_mix" not in b or a.get("log_va") is None or b.get("log_va") is None:
                continue
            adv = a["advice"]
            tgt = adv.split(":")[1] if adv.startswith("MOVE_TO") else None
            d_share = (b["shape_mix"][tgt] - a["shape_mix"][tgt]) if tgt else None
            t = {"from": a["year"], "to": b["year"], "advice": adv, "target": tgt,
                 "d_share_target": _r(d_share), "moved_toward": bool(d_share is not None and d_share > 0),
                 "va_growth": _r(b["log_va"] - a["log_va"]), "n": int(min(a["n"], b["n"]))}
            trans.append(t)
            pooled.append(t)
        valid = [s for s in series if s.get("va_lakh") is not None]
        if len(valid) < rp["min_years"]:
            continue
        mv = [t for t in trans if t["target"]]
        fol = [t["va_growth"] for t in mv if t["moved_toward"]]
        non = [t["va_growth"] for t in mv if not t["moved_toward"]]
        first, last = valid[0], valid[-1]
        groups.append({
            "key": str(key), "label": group_label(scheme, str(key), labels), "series": series, "transitions": trans,
            "summary": {"factories_per_year": int(np.median([s["n"] for s in valid])),
                        "first_year": first["year"], "last_year": last["year"],
                        "va_first": first["va_lakh"], "va_last": last["va_lakh"],
                        "va_growth_pct": _r((np.exp(last["log_va"] - first["log_va"]) - 1) * 100, 1),
                        "diamond_first": first["shape_mix"]["diamond"], "diamond_last": last["shape_mix"]["diamond"],
                        "latest_advice": next((s["advice"] for s in reversed(series) if "advice" in s), None),
                        "latest_move_share": next((s["move_share"] for s in reversed(series) if "move_share" in s), None),
                        "advised_years": len(mv), "followed_years": len(fol),
                        "growth_when_followed": _r(np.mean(fol)) if fol else None,
                        "growth_when_not_followed": _r(np.mean(non)) if non else None}})
    P = pd.DataFrame(pooled)
    mvp = P[P["target"].notna()] if len(P) else P
    w = lambda x: float(np.average(x["va_growth"], weights=x["n"])) if len(x) else float("nan")
    fol, non = (mvp[mvp["moved_toward"]], mvp[~mvp["moved_toward"]]) if len(mvp) else (mvp, mvp)
    diff = w(fol) - w(non)
    # bootstrap over group-years for a simple uncertainty range on the difference
    rng = np.random.default_rng(cfg["seed"])
    bs = []
    for _ in range(rp["n_boot"]):
        if len(fol) < 2 or len(non) < 2:
            break
        bs.append(w(fol.sample(len(fol), replace=True, random_state=int(rng.integers(1e9))))
                  - w(non.sample(len(non), replace=True, random_state=int(rng.integers(1e9)))))
    summ = {"scheme": scheme, **{k: v for k, v in SCHEMES[scheme].items() if k != "col"}, "groups": len(groups),
            "group_years_advised_move": int(len(mvp)), "followed": int(len(fol)), "not_followed": int(len(non)),
            "growth_followed": _r(w(fol)), "growth_not_followed": _r(w(non)), "difference": _r(diff),
            "difference_lo": _r(np.quantile(bs, 0.05)) if bs else None,
            "difference_hi": _r(np.quantile(bs, 0.95)) if bs else None,
            "share_groups_advised_move_latest": _r(np.mean([g["summary"]["latest_advice"] not in (None, "STAY")
                                                            for g in groups])) if groups else None}
    groups.sort(key=lambda g: -(g["summary"]["factories_per_year"]))
    return {"summary": summ, "years": [int(y) for y in years], "groups": groups}


def stage_replay(cfg: dict, force: bool = False) -> dict:
    D = factory_frame(cfg)
    A = rolling_advice(cfg, D, force=force)
    labels = _labels(cfg)
    out = _out(cfg)
    summaries = []
    for s in SCHEMES:
        res = build_scheme(D, A, s, cfg, labels)
        write_json(res, out / f"scheme_{s}.json")
        summaries.append(res["summary"])
        log.info("replay scheme %-20s %s", s, res["summary"])
    rp = cfg["replay"]
    for s in summaries:   # page: following the advice went with faster growth, with enough group-years each way
        enough = s["followed"] >= rp["min_group_years"] and s["not_followed"] >= rp["min_group_years"] \
            and s["groups"] >= rp["min_groups"]
        s["page"] = bool(enough and s["difference"] is not None and s["difference"] > 0
                         and s["scheme"] in rp.get("site_pages", list(SCHEMES)))
        s["strength"] = ("clear" if s["page"] and s["difference_lo"] is not None and s["difference_lo"] > 0
                         else "suggestive" if s["page"] else "none")
    adv_years = sorted(int(y) for y in A.join(D["fy"])["fy"].unique())
    data_years = sorted(int(y) for y in set(D["fy"]) if y not in hidden_years(cfg))
    meta = {"schemes": summaries, "advised_years": adv_years, "data_years": data_years,
            "locked_years": sorted(hidden_years(cfg)), "test_year_shown": bool(cfg["replay"].get("include_test_year")),
            "rule": {"min_gain": cfg["advisor"]["min_gain"], "min_n": cfg["advisor"]["overlap"]["min_n"],
                     "gain_level": cfg["advisor"]["gain_interval"]["level"], "measure": "log value added per person"},
            "min_n_group": rp["min_n"], "majority": rp["majority"], "shapes": SH,
            "move_share_by_year": A.join(D["fy"]).groupby("fy")["recommendation"]
            .apply(lambda r: round(float((r == "MOVE_TO").mean()), 4)).to_dict(),
            "learner_by_year": A.join(D["fy"]).groupby("fy")["learner"].first().to_dict()}
    write_json(meta, out / "meta.json")
    return meta
