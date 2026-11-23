"""How factories evolve after advice: train the advisor up to year t, note the shape and the advice, then re-advise
in t+1, t+2 with the SAME model and see what changed.

Part A - real ASI (`evolution-groups`). PSL is masked, so factories cannot be linked across years. We follow GROUPS
  of similar factories instead (a pseudo-panel): NIC-2 x state x size band. For each group we compare t with t+h:
  shape mix, share advised to move, and median value added per person (relative to the industry-year median).
  Test year 2023-24 is never used.
Part B - simulated companies (`evolution-simulate`). Synthetic factories WITH ids and yearly histories. The starting
  characteristics are drawn from real 2016-17 rows (calibration only); everything after that is simulated. The true
  effect of each shape is planted, so the advice can be scored against the truth, and a random half of the factories
  advised to move actually follow it, so the effect of following can be measured company by company.
  Output goes to runs/simulation/ and is labelled synthetic. It never enters the real pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import advisor as av
from . import benchmark as bm
from . import config as C
from . import shapes as sp
from .utils import log, write_json

SH = sp.SHAPES


def fit_window(cfg: dict, D: pd.DataFrame, train: np.ndarray, choose: dict | None = None) -> av.Advisor:
    """Advisor for the decision measure only, fitted on `train` rows (learner chosen inside the window if not given)."""
    meas = cfg["advisor"]["decision_measure"]
    fy = D["fy"].values
    if choose is None:
        last = fy[train].max()
        pick = av.Advisor(cfg).fit(D, train & (fy < last), train & (fy == last), boot=False, measures=[meas])
        choose = pick.chosen
    adv = av.Advisor(cfg).fit(D, train, None, choose=choose, measures=[meas])
    adv.overlap, adv.overlap_meta = av.build_overlap(D[train], cfg)
    return adv


def advise(adv: av.Advisor, D: pd.DataFrame) -> pd.DataFrame:
    A = adv.advise_frame(D, D["shape"])
    A.index = D.index
    return A


# ---------------------------------------------------------------------------------------------------------------
# Part A: real data, groups
def _group_table(D: pd.DataFrame, A: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    meas = cfg["advisor"]["decision_measure"]
    g = pd.DataFrame({"nic2": D["_nic2"].values, "state": D["_state"].values,
                      "size_band": bm.size_band(D["_persons"], cfg["benchmark"]["size_bands"]).values,
                      "y": D["y_" + meas].values, "move": (A["recommendation"] == "MOVE_TO").values,
                      "gain_diamond": A["gain_diamond"].values})
    for s in SH:
        g["is_" + s] = (D["shape"].values == s)
        g["to_" + s] = (A["target_shape"].values == s)
    keys = ["nic2", "state", "size_band"]
    agg = {"n": ("y", "size"), "median_y": ("y", "median"), "move_share": ("move", "mean"),
           "gain_diamond": ("gain_diamond", "mean")}
    agg |= {f"share_{s}": (f"is_{s}", "mean") for s in SH} | {f"advised_{s}": (f"to_{s}", "mean") for s in SH}
    return g.groupby(keys).agg(**agg).reset_index()


def stage_groups(cfg: dict) -> dict:
    ev = cfg["evolution"]
    D, _ = av.load_inputs(cfg)
    fy = D["fy"].values
    locked = set(cfg["split"]["test_years"])
    mn = ev["min_group_n"]
    rows, summary = [], []
    for t in ev["origins"]:
        targets = [t + h for h in ev["horizons"] if (t + h) not in locked and (t + h) in set(fy)]
        if not targets:
            continue
        adv = fit_window(cfg, D, fy <= t)
        G = {}
        for y in [t] + targets:
            m = fy == y
            G[y] = _group_table(D[m], advise(adv, D[m]), cfg)
        for y in targets:
            M = G[t].merge(G[y], on=["nic2", "state", "size_band"], suffixes=("_t", "_th"))
            M = M[(M["n_t"] >= mn) & (M["n_th"] >= mn)].copy()
            M["origin"], M["target_year"], M["horizon"] = t, y, y - t
            M["w"] = np.minimum(M["n_t"], M["n_th"])
            # the shape each group was mostly advised toward at t
            adv_cols = [f"advised_{s}_t" for s in SH]
            M["advised_target"] = np.where(M["move_share_t"] >= 0.5,
                                           np.array(SH)[np.argmax(M[adv_cols].values, 1)], "STAY")
            tgt = M["advised_target"].values
            d_share = np.full(len(M), np.nan)
            for s in SH:
                k = tgt == s
                d_share[k] = (M.loc[k, f"share_{s}_th"] - M.loc[k, f"share_{s}_t"]).values
            M["d_share_advised"] = d_share
            M["d_median_y"] = M["median_y_th"] - M["median_y_t"]
            M["d_move_share"] = M["move_share_th"] - M["move_share_t"]
            M["d_share_diamond"] = M["share_diamond_th"] - M["share_diamond_t"]
            M["advice_same"] = (np.where(M["move_share_th"] >= 0.5, "MOVE", "STAY")
                                == np.where(M["move_share_t"] >= 0.5, "MOVE", "STAY"))
            rows.append(M)
            mv = M[M["advised_target"] != "STAY"]
            fol, non = mv[mv["d_share_advised"] > 0], mv[mv["d_share_advised"] <= 0]
            wm = lambda x, c: float(np.average(x[c], weights=x["w"])) if len(x) else float("nan")
            summary.append({
                "origin": t, "target_year": y, "horizon": y - t, "groups": int(len(M)),
                "groups_advised_move": int(len(mv)),
                "moved_toward_advice": int(len(fol)), "did_not_move": int(len(non)),
                "d_value_added_moved": wm(fol, "d_median_y"), "d_value_added_not_moved": wm(non, "d_median_y"),
                "difference_moved_minus_not": wm(fol, "d_median_y") - wm(non, "d_median_y"),
                "d_move_share_moved": wm(fol, "d_move_share"), "d_move_share_not_moved": wm(non, "d_move_share"),
                "corr_d_diamond_vs_d_value_added": float(np.corrcoef(M["d_share_diamond"], M["d_median_y"])[0, 1]),
                "advice_same_share": wm(M.assign(a=M["advice_same"].astype(float)), "a"),
                "move_share_t": wm(M, "move_share_t"), "move_share_th": wm(M, "move_share_th")})
            log.info("groups t=%d -> %d %s", t, y, {k: (round(v, 3) if isinstance(v, float) else v)
                                                    for k, v in summary[-1].items()})
    rep = C.ensure(cfg, "reports")
    allg = pd.concat(rows, ignore_index=True)
    allg.to_csv(rep / "evolution_groups.csv", index=False)
    S = pd.DataFrame(summary)
    S.to_csv(rep / "evolution_groups_summary.csv", index=False)
    out = {"summary": summary, "by_horizon": S.groupby("horizon").mean(numeric_only=True).round(4)
           .reset_index().to_dict(orient="records"), "min_group_n": mn, "locked_years_not_used": sorted(locked)}
    write_json(out, C.ensure(cfg, "artifacts") / "advisor" / "evolution_groups.json")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Part B: simulated companies with ids
def true_tau(F: pd.DataFrame, sc: dict) -> np.ndarray:
    """(n, 4) planted effect of each shape on the decision measure (column = 0)."""
    cap = np.clip(F["rel_cap_pp"].fillna(0).values, -1, 2)
    t = np.zeros((len(F), len(SH)))
    t[:, SH.index("diamond")] = sc["diamond"] + sc["diamond_x_capital"] * cap
    t[:, SH.index("pyramid")] = sc["pyramid"]
    t[:, SH.index("contract_hollow")] = sc["contract_hollow"]
    return t


class World:
    """Synthetic factories with ids. Base outcome = the real advisor's prediction with shape set to column (a
    realistic function of the characteristics), plus planted shape effect, hidden quality u and noise."""

    def __init__(self, cfg: dict, D: pd.DataFrame, base_model, scenario: str, seed: int):
        self.cfg, self.D, self.base_model = cfg, D, base_model
        self.sim = cfg["evolution"]["simulation"]
        self.sc = self.sim["scenarios"][scenario]
        self.rng = np.random.default_rng(seed)
        self.next_id = 0
        self.cols = [c for c in D.columns if not c.startswith("y_")]

    def _draw(self, year: int, n: int, entrants: bool) -> pd.DataFrame:
        src = self.D[self.D["fy"] == year]
        F = src.iloc[self.rng.integers(0, len(src), n)][self.cols].reset_index(drop=True).copy()
        F["firm_id"] = np.arange(self.next_id, self.next_id + n)
        self.next_id += n
        F["u"] = self.rng.normal(0, 1, n)
        F["fe"] = self.rng.normal(0, self.sim["noise_firm_sd"], n)    # persistent firm-level part of the noise
        if entrants:
            F["age"] = self.rng.integers(0, 3, n).astype(float)
        return F

    def outcome(self, F: pd.DataFrame) -> pd.DataFrame:
        X = F.copy()
        X["shape"] = "column"
        base = self.base_model.learners[self.cfg["advisor"]["decision_measure"]].predict_cf(X)[:, SH.index("column")]
        tau = true_tau(F, self.sc)
        cur = F["shape"].map({s: i for i, s in enumerate(SH)}).values
        eps = F["fe"].values + self.rng.normal(0, self.sim["noise_year_sd"], len(F))
        F = F.copy()
        F["y_" + self.cfg["advisor"]["decision_measure"]] = base + tau[np.arange(len(F)), cur] + \
            self.sc["confound_u"] * F["u"].values + eps
        for j, s in enumerate(SH):
            F["tau_" + s] = tau[:, j]
        return F

    def step(self, F: pd.DataFrame, year: int, forced: pd.Series | None = None) -> pd.DataFrame:
        s, r = self.sim, self.rng
        n = len(F)
        G = F.copy()
        G["fy"], G["_fy"] = year, year
        G["year_index"] = year - 2016
        G["age"] = G["age"].fillna(0) + 1
        G["log_persons"] = G["log_persons"] + r.normal(s["growth"] + 0.03 * G["u"], s["growth_sd"])
        G["_persons"] = np.exp(G["log_persons"])
        G["rel_cap_pp"] = G["rel_cap_pp"].fillna(0) + r.normal(s["automation_drift"] + 0.02 * G["u"], 0.15)
        for c in ("it_share", "pm_share"):
            G[c] = (G[c].fillna(G[c].median()) + r.normal(s["share_drift"], 0.02, n)).clip(0, 1)
        G["investment_rate"] = G["investment_rate"] * np.exp(r.normal(0, 0.3, n))
        # shape transitions: persistence + automation + hidden quality
        cur = G["shape"].map({x: i for i, x in enumerate(SH)}).values
        sc = np.zeros((n, len(SH)))
        sc[np.arange(n), cur] += s["persistence"]
        sc[:, SH.index("diamond")] += 0.6 * G["rel_cap_pp"].values + 5 * G["it_share"].values + \
            s["quality_to_diamond"] * G["u"].values
        sc[:, SH.index("pyramid")] += -0.4 * G["rel_cap_pp"].values
        p = np.exp(sc - sc.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        new = (p.cumsum(1) > r.random(n)[:, None]).argmax(1)
        G["shape"] = np.array(SH)[new]
        if forced is not None:
            k = forced.reindex(G["firm_id"]).values
            has = pd.notna(k)
            G.loc[has, "shape"] = k[has]
        # exit and entry
        stay = r.random(n) > s["exit_rate"]
        G = G[stay]
        E = self._draw(year, int((~stay).sum()), entrants=True)
        E["fy"], E["_fy"] = year, year
        return self.outcome(pd.concat([G, E], ignore_index=True))

    def history(self, years: list[int]) -> pd.DataFrame:
        F = self.outcome(self._draw(years[0], self.sim["n_firms"], entrants=False))
        F["fy"], F["_fy"] = years[0], years[0]
        out = [F]
        for y in years[1:]:
            F = self.step(F, y)
            out.append(F)
        return pd.concat(out, ignore_index=True)


def truth_advice(F: pd.DataFrame, min_gain: float) -> pd.DataFrame:
    tau = F[[f"tau_{s}" for s in SH]].values
    cur = F["shape"].map({s: i for i, s in enumerate(SH)}).values
    gain = tau - tau[np.arange(len(F)), cur][:, None]
    gain[np.arange(len(F)), cur] = -np.inf
    b = gain.argmax(1)
    g = gain[np.arange(len(F)), b]
    return pd.DataFrame({"true_rec": np.where(g >= min_gain, "MOVE_TO", "STAY"),
                         "true_target": np.where(g >= min_gain, np.array(SH)[b], None),
                         "true_best_gain": np.where(np.isfinite(g), g, 0.0)}, index=F.index)


def stage_simulate(cfg: dict) -> dict:
    ev = cfg["evolution"]
    sim = ev["simulation"]
    ac = cfg["advisor"]
    meas, min_gain = ac["decision_measure"], ac["min_gain"]
    D, _ = av.load_inputs(cfg)
    D = D[~D["fy"].isin(cfg["split"]["test_years"])].reset_index(drop=True)
    base = av.Advisor.load(C.path(cfg, "artifacts") / "advisor" / "advisor.joblib")
    years = list(range(sim["years"][0], sim["years"][1] + 1))
    outdir = C.ensure(cfg, "simulation")
    results = {}
    for name in sim["scenarios"]:
        for t in sim["origins"]:
            w = World(cfg, D, base, name, seed=cfg["seed"] + 7)
            H = w.history([y for y in years if y <= t])
            adv = fit_window(cfg, H, np.ones(len(H), bool), choose={meas: base.chosen[meas]})
            Ft = H[H["fy"] == t].reset_index(drop=True)
            At = advise(adv, Ft)
            T = truth_advice(Ft, min_gain)
            # a random half of the factories advised to move actually follow the advice in t+1
            mv = (At["recommendation"] == "MOVE_TO").values
            follow = mv & (w.rng.random(len(Ft)) < sim["follow_share"])
            forced = pd.Series(At["target_shape"].values[follow], index=Ft["firm_id"].values[follow])
            track = pd.DataFrame({"firm_id": Ft["firm_id"], "scenario": name, "origin": t, "shape_t": Ft["shape"],
                                  "advice_t": At["recommendation"].values, "target_t": At["target_shape"].values,
                                  "pred_gain_t": [At.loc[i, f"gain_{s}"] if s else 0.0 for i, s in
                                                  enumerate(At["target_shape"].values)],
                                  "true_advice_t": T["true_rec"].values, "true_target_t": T["true_target"].values,
                                  "advised_move": mv, "followed": follow, "y_t": Ft["y_" + meas].values})
            tau_t = Ft[[f"tau_{s}" for s in SH]].values
            ci = Ft["shape"].map({s: i for i, s in enumerate(SH)}).values
            ti = pd.Series(At["target_shape"].values).map({s: i for i, s in enumerate(SH)}).values
            track["true_gain_of_advice_t"] = np.where(pd.notna(ti), tau_t[np.arange(len(Ft)),
                                                      np.nan_to_num(ti, nan=0).astype(int)] - tau_t[np.arange(len(Ft)), ci], 0.0)
            F = Ft
            for h in range(1, sim["horizon_max"] + 1):
                F = w.step(F, t + h, forced=forced if h == 1 else None)
                Ah = advise(adv, F)
                k = pd.DataFrame({"firm_id": F["firm_id"].values, f"shape_t{h}": F["shape"].values,
                                  f"advice_t{h}": Ah["recommendation"].values, f"target_t{h}": Ah["target_shape"].values,
                                  f"y_t{h}": F["y_" + meas].values})
                track = track.merge(k, on="firm_id", how="left")
            track.to_csv(outdir / f"company_tracks_{name}_t{t}.csv", index=False)
            # scores
            correct = (track["advice_t"] == track["true_advice_t"]) & \
                      ((track["advice_t"] == "STAY") | (track["target_t"] == track["true_target_t"]))
            pm = track["advice_t"] == "MOVE_TO"
            tm = track["true_advice_t"] == "MOVE_TO"
            r = {"scenario": name, "origin": t, "firms": int(len(track)), "synthetic": True,
                 "advice_accuracy": float(correct.mean()),
                 "move_share_advised": float(pm.mean()), "move_share_true": float(tm.mean()),
                 "move_precision": float((pm & tm & (track["target_t"] == track["true_target_t"])).sum() / max(pm.sum(), 1)),
                 "move_recall": float((pm & tm & (track["target_t"] == track["true_target_t"])).sum() / max(tm.sum(), 1)),
                 "stay_accuracy": float(((~pm) & (~tm)).sum() / max((~tm).sum(), 1))}
            for h in range(1, sim["horizon_max"] + 1):
                ok = track[f"y_t{h}"].notna() & track["advised_move"]
                f, nf = track[ok & track["followed"]], track[ok & ~track["followed"]]
                df_, dn_ = f[f"y_t{h}"] - f["y_t"], nf[f"y_t{h}"] - nf["y_t"]
                r[f"realised_gain_followers_vs_not_t{h}"] = float(df_.mean() - dn_.mean())
                r[f"realised_gain_se_t{h}"] = float(np.sqrt(df_.var() / max(len(df_), 1) + dn_.var() / max(len(dn_), 1)))
                r[f"followers_now_advised_stay_t{h}"] = float((f[f"advice_t{h}"] == "STAY").mean())
                r[f"nonfollowers_still_advised_move_t{h}"] = float((nf[f"advice_t{h}"] == "MOVE_TO").mean())
                r[f"advice_same_as_t_t{h}"] = float((track.loc[track[f"advice_t{h}"].notna(), f"advice_t{h}"]
                                                    == track.loc[track[f"advice_t{h}"].notna(), "advice_t"]).mean())
            r["mean_predicted_gain_followers"] = float(track.loc[track["followed"], "pred_gain_t"].mean())
            r["mean_true_gain_followers"] = float(track.loc[track["followed"], "true_gain_of_advice_t"].mean())
            r["advised_moves_truly_positive"] = float((track.loc[pm, "true_gain_of_advice_t"] > 0).mean()) if pm.any() else None
            results[f"{name}|t{t}"] = r
            log.info("simulation %s t=%d %s", name, t, {k: (round(v, 3) if isinstance(v, float) else v)
                                                       for k, v in r.items()})
    S = pd.DataFrame(results.values())
    S.to_csv(outdir / "simulation_summary.csv", index=False)
    write_json({"note": "SYNTHETIC data - not a finding about real factories", "results": list(results.values()),
                "settings": sim}, outdir / "simulation_summary.json")
    return {"results": list(results.values())}
