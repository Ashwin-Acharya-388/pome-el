"""SYNTHETIC ASI-style data generator (pipeline testing only; results on it are NOT findings).

It reproduces the verified structural features of the real ASI files:
  * one file per block, rows per staff category (Block E) and per asset type (Block C), long H/I/J blocks
  * per-year column naming styles (2016-17 descriptive; 2018-19 upper-case; others lower-case codes;
    2020-21 and the E/H/I/J names of the middle years are GUESSES, as they are unverified)
  * 9-item staff layout up to 2022-23, 10-item (transgender row added) in 2023-24, with derived total rows
  * Block B with 12 variables, 13 from 2020-21 (formal training)
  * ~83% of factories open (closed ones have no Block E/C rows), ~90% single-unit returns, census/sample multiplier
  * DSL identifiers that are unique only within a year (no panel)
  * Block C total row present in all years except 2019-20 (tests the double-count detector)
  * Latent automation propensity that raises capital intensity and thins the base over time.
The latent structure is intentionally learnable but noisy, so metrics should look plausible, not perfect.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .utils import log, write_json

STYLE = {2016: "desc", 2017: "low", 2018: "up", 2019: "low", 2020: "low", 2021: "low", 2022: "low", 2023: "low", 2024: "low"}
N_ASSET = 7


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _params(seed: int) -> dict:
    r = np.random.default_rng(seed)
    nic = np.arange(10, 34)
    p = r.dirichlet(np.ones(len(nic)) * 2.0)
    k = len(nic)
    return {"nic": nic, "p": p,
            "cap_base": r.normal(11.9, 0.55, k), "out_base": r.normal(12.9, 0.45, k),
            "wage_base": r.normal(11.7, 0.25, k), "bs_mean": np.clip(r.normal(0.78, 0.05, k), 0.6, 0.9),
            "ct": r.uniform(-2.0, -0.3, k), "fem": r.uniform(0.02, 0.45, k), "size_mu": r.normal(3.9, 0.35, k)}


def names(block: str, fy: int) -> dict[str, str]:
    st = STYLE[fy]
    if block == "A":
        d = {"year": "yr", "blk": "blk", "dsl": "a1", "psl": "a2", "scheme": "a3", "nic4": "a4", "nic5": "a5",
             "state": "a7", "district": "a8", "rural": "a9", "ro": "a10", "n_units": "a11", "status": "a12",
             "bonus": "bonus", "pf": "pf", "welfare": "welfare", "mwdays": "mwdays", "nwdays": "nwdays",
             "wdays": "wdays", "costop": "costop", "expshare": "expshare", "mult": "mult"}
        if st == "desc":
            d.update({"dsl": "dsl", "psl": "psl", "scheme": "scheme", "nic4": "ind_cd_frame",
                      "nic5": "ind_cd_return", "state": "state_cd", "district": "district_cd",
                      "rural": "rural_urban_cd", "ro": "ro_sro_cd", "n_units": "no_of_units", "status": "unit_status"})
    elif block == "B":
        d = {"dsl": "ab01", "org": "b02", "cin": "b03", "iso": "b04", "yip": "b05", "accf": "b06f", "acct": "b06t",
             "months": "b07", "foreign": "b08", "rd": "b09", "train": "b11"}
        if st == "desc":
            d.update({"dsl": "dsl", "org": "type_of_org", "cin": "cin", "iso": "ISO_cert", "yip": "yr_initial_production",
                      "accf": "acc_yr_from", "acct": "acc_yr_to", "months": "no_mths_op", "foreign": "share_cap",
                      "rd": "RandD"})
    elif block == "C":
        d = {"dsl": "ac01", "sno": "c_11", "go": "c_13", "gr": "c_14", "ga": "c_15", "gd": "c_16", "gc": "c_17",
             "d0": "c_18", "dy": "c_19", "da": "c_110", "de": "c_111", "no": "c_112", "nc": "c_113"}
        if st == "desc":
            d = {"dsl": "DSL", "sno": "sno", "go": "GrossValueOpening", "gr": "GrossValueAddDueToReval",
                 "ga": "GrossValueActualAddition", "gd": "GrossValueDedAdj", "gc": "GrossValueClose",
                 "d0": "DepUpToYearBeg", "dy": "DepProvidedDuringtheYear", "da": "DepAdjustment",
                 "de": "DepUptoyearend", "no": "NVO", "nc": "NVC"}
    elif block == "E":
        d = {"dsl": "AE01", "sno": "EI1", "mmf": "EI3", "mnm": "EI4", "mt": "EI5", "avg": "EI6", "mp": "EI7", "w": "EI8"}
        if st == "desc":
            d = {"dsl": "DSL", "sno": "Sno", "mmf": "MandaysWorkedManuf", "mnm": "MandaysWorkedNonManu",
                 "mt": "MandaysWorkedTotal", "avg": "AvgNoofPersonsWorked", "mp": "NoofMandaysPaidfor",
                 "w": "wagesSalary"}
    elif block == "H":
        d = {"dsl": "DSL" if st == "desc" else "ah01", "item": "h11", "value": "h16"}
    elif block == "I":
        d = {"dsl": "DSL" if st == "desc" else "ai01", "item": "i11", "value": "i16"}
    elif block == "J":
        d = {"dsl": "DSL" if st == "desc" else "aj01", "item": "j11", "value": "j17"}
    else:
        raise ValueError(block)
    if st == "up":
        d = {k: v.upper() for k, v in d.items()}
    return d


def _gen_year(cfg: dict, fy: int, n: int, prm: dict, rng: np.random.Generator) -> dict:
    pi = cfg["automation"]["price_index"][fy]
    k = len(prm["nic"])
    # --- industry and size ---------------------------------------------------------------
    nonmfg = rng.random(n) < 0.03
    ix = rng.choice(k, size=n, p=prm["p"])
    nic2 = np.where(nonmfg, rng.choice([35, 36, 38], size=n), prm["nic"][ix])
    P = np.clip(np.round(np.exp(rng.normal(prm["size_mu"][ix], 1.0))), 8, 20000).astype(int)
    logP = np.log(P)
    auto = rng.normal(0, 1, n) + 0.12 * (fy - 2016) + 0.25 * (logP - 3.9)
    log_cap_pp = prm["cap_base"][ix] + 0.55 * auto + rng.normal(0, 0.5, n)
    inv = np.clip(0.04 + 0.05 * _sig(1.2 * auto) + rng.normal(0, 0.03, n), 0.0, None)
    lumpy = rng.random(n) < 0.12
    inv = np.where(lumpy, inv + rng.uniform(0.2, 0.8, n), inv)
    log_out_pp = prm["out_base"][ix] + 0.35 * (log_cap_pp - prm["cap_base"][ix]) + rng.normal(0, 0.45, n)
    # --- structure -------------------------------------------------------------------------
    bs = np.clip(prm["bs_mean"][ix] - 0.07 * auto + rng.normal(0, 0.07, n), 0.30, 0.97)
    cs = _sig(prm["ct"][ix] + 0.25 * auto + 0.2 * (logP - 3.9) + rng.normal(0, 0.9, n))
    unpaid = np.where(P > 20, rng.poisson(0.5, n), 0)
    paid = np.maximum(P - unpaid, 2)
    base_n = np.clip(np.round(paid * bs), 1, paid - 1).astype(int)
    nonbase = paid - base_n
    sup = np.round(nonbase * rng.uniform(0.3, 0.5, n)).astype(int)
    oth = nonbase - sup
    contract = np.round(base_n * cs).astype(int)
    direct = base_n - contract
    trans = (rng.binomial(direct, 0.003) if fy >= 2023 else np.zeros(n, int))
    female = rng.binomial(direct - trans, prm["fem"][ix] * (nic2 < 34))
    male = direct - female - trans
    persons = {"male": male, "female": female, "trans": trans, "contract": contract, "sup": sup, "other": oth,
               "unpaid": unpaid}
    # --- wages, mandays --------------------------------------------------------------------
    wpp = np.exp(prm["wage_base"][ix] + 0.15 * auto + rng.normal(0, 0.25, n)) * pi
    mult_c = {"male": 1.0, "female": 0.95, "trans": 1.0, "contract": 0.75, "sup": 2.4, "other": 1.5, "unpaid": 0.0}
    wages = {c: persons[c] * wpp * mult_c[c] * np.exp(rng.normal(0, 0.1, n)) for c in persons}
    days = rng.uniform(240, 310, n)
    # --- money -----------------------------------------------------------------------------
    gc = np.exp(log_cap_pp) * P * pi
    go = gc / (1 + inv - 0.02)
    ga = inv * go
    gd = 0.02 * go
    d0 = go * rng.uniform(0.3, 0.6, n)
    dy = 0.06 * go
    da = 0.01 * go
    de = d0 + dy - da
    net_o, net_c = go - d0, gc - de
    output = np.exp(log_out_pp) * P * pi
    # --- identifiers & admin ----------------------------------------------------------------
    dsl = rng.permutation(np.arange(n)) + 1000 * (fy - 2015) + 100000
    open_ = rng.random(n) < 0.834
    sample = (P < 200) & (rng.random(n) < 0.75)
    mult = np.where(sample, np.round(rng.uniform(1.5, 25, n), 8), 1.0)
    tot_w = sum(wages.values())
    a = pd.DataFrame({"yr": fy, "blk": "A", "dsl": dsl, "psl": rng.integers(10**7, 10**8, n), "scheme": np.where(sample, 2, 1),
                      "nic4": nic2 * 100 + rng.integers(0, 99, n)})
    a["nic5"] = a["nic4"] * 10 + rng.integers(0, 9, n)
    a["state"] = rng.integers(1, 36, n)
    a["district"] = rng.integers(1, 30, n)
    a["rural"] = rng.choice([1, 2], size=n, p=[0.3, 0.7])
    a["ro"] = rng.integers(1, 40, n)
    a["n_units"] = np.where(rng.random(n) < 0.9, 1, rng.integers(2, 5, n))
    a["status"] = np.where(open_, 1, rng.choice([2, 3], size=n))
    a["bonus"], a["pf"], a["welfare"] = 0.08 * tot_w, 0.06 * tot_w, 0.02 * tot_w
    a["mwdays"], a["nwdays"], a["wdays"] = days.round(), 0, days.round()
    a["costop"] = output * 0.92
    a["expshare"] = np.where(rng.random(n) < 0.6, 0, rng.uniform(0, 100, n).round(1))
    a["mult"] = mult
    # --- Block B -----------------------------------------------------------------------------
    age = np.clip(rng.gamma(2.0, 9.0, n) + 2 * (logP - 3.9), 0, 80).round()
    b = pd.DataFrame({"dsl": dsl, "org": rng.choice(np.arange(1, 8), size=n, p=[.05, .30, .05, .30, .20, .05, .05]),
                      "cin": np.where(rng.random(n) < 0.4, np.char.add("U", rng.integers(10**7, 10**8, n).astype(str)), ""),
                      "iso": rng.choice([1, 2], size=n, p=[0.12, 0.88]),
                      "yip": np.where(rng.random(n) < 0.02, np.nan, fy - age),
                      "accf": fy * 10000 + 401, "acct": (fy + 1) * 10000 + 331,
                      "months": np.where(rng.random(n) < 0.93, 12, rng.integers(6, 12, n)),
                      "foreign": rng.choice([1, 2], size=n, p=[0.05, 0.95]),
                      "rd": rng.choice([1, 2, 3], size=n, p=[0.03, 0.07, 0.90])})
    if fy >= 2020:
        b["train"] = np.where(rng.random(n) < np.clip(0.25 + 0.1 * (logP - 3.9), 0.05, 0.9), 1, 2)
    # --- Block C ------------------------------------------------------------------------------
    sh = rng.dirichlet([2, 1, 1, 3, 1, 1, 1], size=n)
    crow = []
    cm = open_
    for j in range(N_ASSET):
        crow.append(pd.DataFrame({"dsl": dsl[cm], "sno": j + 1, "go": go[cm] * sh[cm, j], "gr": 0.0,
                                  "ga": ga[cm] * sh[cm, j], "gd": gd[cm] * sh[cm, j], "gc": gc[cm] * sh[cm, j],
                                  "d0": d0[cm] * sh[cm, j], "dy": dy[cm] * sh[cm, j], "da": da[cm] * sh[cm, j],
                                  "de": de[cm] * sh[cm, j], "no": net_o[cm] * sh[cm, j], "nc": net_c[cm] * sh[cm, j]}))
    if fy != 2019:
        crow.append(pd.DataFrame({"dsl": dsl[cm], "sno": N_ASSET + 1, "go": go[cm], "gr": 0.0, "ga": ga[cm],
                                  "gd": gd[cm], "gc": gc[cm], "d0": d0[cm], "dy": dy[cm], "da": da[cm],
                                  "de": de[cm], "no": net_o[cm], "nc": net_c[cm]}))
    c = pd.concat(crow, ignore_index=True)
    # --- Block E ------------------------------------------------------------------------------
    n_items = C.staff_items(cfg, fy)
    order = (["male", "female", "trans", "DIRECT", "contract", "WORKERS", "sup", "other", "unpaid", "TOTAL"]
             if n_items == 10 else
             ["male", "female", "DIRECT", "contract", "WORKERS", "sup", "other", "unpaid", "TOTAL"])
    direct_p = male + female + trans
    totw_p = direct_p + contract
    tot_p = totw_p + sup + oth + unpaid
    pers_all = {**persons, "DIRECT": direct_p, "WORKERS": totw_p, "TOTAL": tot_p}
    wag_all = {**wages, "DIRECT": wages["male"] + wages["female"] + wages["trans"],
               "WORKERS": wages["male"] + wages["female"] + wages["trans"] + wages["contract"], "TOTAL": tot_w}
    erow = []
    em = open_
    for i, cat in enumerate(order, start=1):
        p_, w_ = pers_all[cat][em], wag_all[cat][em]
        erow.append(pd.DataFrame({"dsl": dsl[em], "sno": i, "mmf": p_ * days[em], "mnm": 0.0, "mt": p_ * days[em],
                                  "avg": p_.astype(float), "mp": p_ * days[em], "w": w_}))
    e = pd.concat(erow, ignore_index=True)
    # --- Blocks H, I, J -----------------------------------------------------------------------
    in_share = np.clip(rng.normal(0.68, 0.08, n), 0.3, 0.95)
    imp_share = np.where(rng.random(n) < 0.7, 0.0, rng.beta(0.7, 3, n))
    inp = in_share * output
    jr, hr, ir = [], [], []
    for blk, tot, rows, maxk in (("J", output, jr, 3), ("H", inp * (1 - imp_share), hr, 3), ("I", inp * imp_share, ir, 2)):
        kk = rng.integers(1, maxk + 1, n)
        for r_ in range(maxk):
            m = open_ & (kk > r_) & (tot > 0)
            share = np.where(kk == 1, 1.0, 1.0 / kk)
            rows.append(pd.DataFrame({"dsl": dsl[m], "item": rng.integers(10**6, 9 * 10**6, int(m.sum())),
                                      "value": tot[m] * share[m]}))
    truth = pd.DataFrame({"fy": fy, "dsl": dsl.astype(str), "nic2": nic2, "auto": auto, "bs_true": bs, "cs_true": cs,
                          "open": open_})
    return {"A": a, "B": b, "C": c, "E": e, "H": pd.concat(hr), "I": pd.concat(ir), "J": pd.concat(jr), "truth": truth}


def _write(df: pd.DataFrame, block: str, fy: int, path: Path) -> None:
    nm = names(block, fy)
    if block == "A":
        cols = ["yr", "blk", "dsl", "psl", "scheme", "nic4", "nic5", "state", "district", "rural", "ro", "n_units",
                "status", "bonus", "pf", "welfare", "mwdays", "nwdays", "wdays", "costop", "expshare", "mult"]
        df = df[cols].rename(columns={"yr": nm["year"], "blk": nm["blk"], **{k: nm[k] for k in cols[2:]}})
    else:
        df = df[[c for c in nm if c in df.columns]].rename(columns=nm)
    df.to_csv(path, index=False, float_format="%.8f" if block == "A" else "%.4f")


def generate(cfg: dict, out_raw: Path | None = None, n_per_year: int | None = None, seed: int | None = None,
             years: list[int] | None = None) -> Path:
    n = int(n_per_year or cfg["synthetic"]["n_per_year"])
    seed = int(seed if seed is not None else cfg["synthetic"]["seed"])
    out_raw = Path(out_raw) if out_raw else C.path(cfg, "raw")
    prm = _params(seed)
    truths = []
    for fy in years or cfg["years"]:
        rng = np.random.default_rng(seed * 1000 + fy)
        tables = _gen_year(cfg, fy, n, prm, rng)
        d = out_raw / cfg["year_labels"][fy]
        d.mkdir(parents=True, exist_ok=True)
        for blk in "ABCEHIJ":
            _write(tables[blk], blk, fy, d / f"blk{blk}.csv")
        truths.append(tables["truth"])
        log.info("synthetic %s: %d factories", cfg["year_labels"][fy], n)
    (out_raw / "SYNTHETIC_DATA.txt").write_text(
        "SYNTHETIC data generated by asi_shapes.synthetic for pipeline testing. Not real ASI data; "
        "any result computed from it is not a finding.\n")
    pd.concat(truths).to_parquet(out_raw.parent / "synthetic_truth.parquet", index=False)
    write_json({"n_per_year": n, "seed": seed}, out_raw.parent / "synthetic_meta.json")
    return out_raw
