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
