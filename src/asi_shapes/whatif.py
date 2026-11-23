"""What-if engine: how does the predicted workforce shape move if capital stock / investment change?

Hold persons engaged and output fixed; scale capital stock and/or investment. This is a statement about how the
model reads firm characteristics, NOT a forecast of layoffs for this factory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import align_proba
from .features import IndustryReference, build_features
from .shapes import SHAPES

RAW_FIELDS = ["fy", "nic2", "persons", "output_value", "gross_open", "gross_addition", "gross_close", "net_close",
              "wages_total", "bonus", "pf", "welfare", "input_value", "import_value", "export_share",
              "year_initial_production", "type_of_org", "foreign_share", "iso_cert", "rd_unit", "rural_urban",
              "formal_training"]
CAVEAT = ("Scenario shows how the model reads changed capital and investment with persons and output held fixed. "
          "It is not a prediction of what this factory will do.")


def record_frame(record: dict) -> pd.DataFrame:
    row = {k: record.get(k, np.nan) for k in RAW_FIELDS}
    for k in ("bonus", "pf", "welfare"):
        if pd.isna(row[k]):
            row[k] = 0.0
    df = pd.DataFrame([row])
    return df.apply(pd.to_numeric, errors="coerce").astype(float)


def predict_record(model, ref: IndustryReference, record: dict, cfg: dict) -> dict:
    raw = record_frame(record)
    feats = build_features(raw, ref, cfg)
    proba = model.predict_proba(feats)
    classes = [str(c) for c in model.named_steps["clf"].classes_]
    p = align_proba(proba, classes)[0]
    return {"probabilities": {s: float(v) for s, v in zip(SHAPES, p)}, "predicted": SHAPES[int(p.argmax())],
            "features": {k: (None if pd.isna(v) else v) for k, v in feats.iloc[0].to_dict().items()
                         if k not in ("winsor_group",)}}


def apply_scenario(record: dict, capital_mult: float = 1.0, invest_mult: float = 1.0) -> dict:
    r = dict(record)
    for k in ("gross_open", "gross_close", "net_close"):
        if r.get(k) is not None and not pd.isna(r[k]):
            r[k] = r[k] * capital_mult
    if r.get("gross_addition") is not None and not pd.isna(r["gross_addition"]):
        r["gross_addition"] = r["gross_addition"] * invest_mult
    return r


def whatif(model, ref: IndustryReference, record: dict, cfg: dict, capital_mult: float = 1.0,
           invest_mult: float = 1.0, curve: list[float] | None = None) -> dict:
    base = predict_record(model, ref, record, cfg)
    scen = predict_record(model, ref, apply_scenario(record, capital_mult, invest_mult), cfg)
    out = {"baseline": base["probabilities"], "scenario": scen["probabilities"],
           "baseline_shape": base["predicted"], "scenario_shape": scen["predicted"],
           "delta": {s: scen["probabilities"][s] - base["probabilities"][s] for s in SHAPES},
           "scenario_inputs": {"capital_mult": capital_mult, "invest_mult": invest_mult}, "caveat": CAVEAT}
    if curve:
        out["curve"] = [{"capital_mult": m, **predict_record(model, ref, apply_scenario(record, m, invest_mult), cfg)
                         ["probabilities"]} for m in curve]
    return out
