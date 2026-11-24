"""Walk-forward (rolling-origin) evaluation of the structure advisor.

For each origin year t: the advisor is fitted on years <= t only, then scored on t+1 and t+2.
Same pipeline as `advisor-train` (Advisor.fit, same features, winsor limits, conformal intervals). Leakage rules:
  * learner choice (S vs T) is made INSIDE the window: fit on years <= t-1, validate on t, then refit on <= t;
  * winsor limits, conformal quantiles and overlap tables come from the training window only;
  * the test year (split.test_years, 2023-24) is never a target: it stays locked for `advisor-test-final`.
Metrics per measure, origin and horizon: R2, MAE, coverage of the 90% interval, mean interval width, and
direction accuracy (share of factories correctly predicted to be above / below their industry-year median,
the 0 of every measure).
"""
from __future__ import annotations


import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from . import advisor as av
from . import config as C
from .utils import log, write_json



def score(adv: av.Advisor, D: pd.DataFrame, mask: np.ndarray, meas: str) -> dict:
    y = adv.winsor[meas].apply(D["y_" + meas], D["_nic2"])
    idx = np.flatnonzero(mask & y.notna().values)
    Dv = D.iloc[idx]
    o = adv.outcomes(Dv, meas)
    p, lo, hi = (av.observed(o[k], Dv["shape"]) for k in ("point", "lo", "hi"))
    yv = y.iloc[idx].values
    return {"n": int(len(idx)), "r2": float(r2_score(yv, p)), "mae": float(mean_absolute_error(yv, p)),
            "coverage": float(((yv >= lo) & (yv <= hi)).mean()), "mean_width": float(np.mean(hi - lo)),
            "direction_accuracy": float((np.sign(p) == np.sign(yv)).mean())}


def stage_walkforward(cfg: dict) -> pd.DataFrame:
    wf = cfg["advisor"]["walkforward"]
    D, _ = av.load_inputs(cfg)
    fy = D["fy"].values
    locked = set(cfg["split"]["test_years"])
    rows = []
    for t in wf["origins"]:
        targets = [t + h for h in wf["horizons"] if (t + h) not in locked and (t + h) in set(fy)]
        if not targets:
            continue
        # 1) choose S vs T learner inside the window (train <= t-1, validate on t)
        pick = av.Advisor(cfg).fit(D, fy <= t - 1, fy == t, boot=False)
        # 2) refit on <= t with that choice
        adv = av.Advisor(cfg).fit(D, fy <= t, None, choose=pick.chosen, boot=False)
        for yr in targets:
            for meas in av.MEASURES:
                r = score(adv, D, fy == yr, meas)
                rows.append({"origin": t, "train_years": f"{int(fy.min())}-{t}", "target_year": yr,
                             "horizon": yr - t, "measure": meas, "learner": adv.chosen[meas], **r})
                log.info("walk-forward t=%d -> %d %-18s %s", t, yr, meas,
                         {k: round(v, 3) for k, v in r.items() if k != "n"})
    out = pd.DataFrame(rows)
    rep = C.ensure(cfg, "reports")
    out.to_csv(rep / "advisor_walkforward.csv", index=False)
    summ = (out.groupby(["measure", "horizon"])[["r2", "mae", "coverage", "mean_width", "direction_accuracy"]]
            .mean().round(4).reset_index())
    summ.to_csv(rep / "advisor_walkforward_summary.csv", index=False)
    write_json({"by_origin": rows, "summary": summ.to_dict(orient="records"),
                "locked_years_not_used": sorted(locked)}, C.ensure(cfg, "artifacts") / "advisor" / "walkforward.json")
    return summ


def stage_score_year(cfg: dict, year: int) -> dict:
    """Score the advisor on one later year it was never trained on, two ways:
    A. the frozen final advisor (trained 2016-17..2022-23, the one-time test model): `year - 2022` years ahead;
    B. an advisor retrained on every year before `year` (learner chosen inside the window): one year ahead.
    Reports R2, MAE, coverage of the 90% range, mean range width, direction accuracy, and the advice mix."""
    from . import evolution as ev
    D, _ = av.load_inputs(cfg)
    fy = D["fy"].values
    if not (fy == year).any():
        raise ValueError(f"no rows for {year}")
    art = C.ensure(cfg, "artifacts") / "advisor"
    models = {"A_frozen_final_model": av.Advisor.load(art / "advisor_final.joblib")}
    prev = fy < year
    pick = av.Advisor(cfg).fit(D, prev & (fy < year - 1), prev & (fy == year - 1), boot=False)
    b = av.Advisor(cfg).fit(D, prev, None, choose=pick.chosen)
    b.overlap, b.overlap_meta = av.build_overlap(D[prev], cfg)
    models["B_retrained_to_previous_year"] = b
    m = fy == year
    rows, advice = [], {}
    for name, adv in models.items():
        for meas in av.MEASURES:
            rows.append({"model": name, "year": year, "measure": meas, "learner": adv.chosen[meas],
                         **score(adv, D, m, meas)})
        A = adv.advise_frame(D[m], D["shape"][m])
        mv = A["recommendation"] == "MOVE_TO"
        advice[name] = {"factories": int(m.sum()), "move_share": round(float(mv.mean()), 4),
                        "target_mix": A.loc[mv, "target_shape"].value_counts(normalize=True).round(4).to_dict()}
    out = pd.DataFrame(rows)
    out.to_csv(C.ensure(cfg, "reports") / f"advisor_score_{year}.csv", index=False)
    res = {"year": year, "scores": rows, "advice": advice,
           "shape_mix": D.loc[m, "shape"].value_counts(normalize=True).round(4).to_dict()}
    write_json(res, art / f"score_{year}.json")
    return res
