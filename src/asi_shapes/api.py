"""FastAPI backend. Local use: no authentication, do not expose publicly as is."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import benchmark as bm
from . import config as C
from . import features as ft
from . import shapes as sp
from . import whatif as wi
from .utils import jsonable, read_json

DEFINITIONS_TEXT = {
    "pyramid": "Large base: base share of the workforce is above the top-third cut-off for the industry.",
    "column": "Middle: base share between the two cut-offs and contract share not unusually high.",
    "diamond": "Thin base: base share below the bottom-third cut-off, with a relatively large middle and support layer.",
    "contract_hollow": "Contract share of the base above the top-third cut-off (and the floor): the base is "
                       "largely outsourced labour.",
    "base": "direct workers (male, female, transgender) + contract workers",
    "base_share": "base / (base + supervisory and managerial + other employees); unpaid family workers are excluded",
    "frozen": "Cut-offs were fitted once on the base period and are applied unchanged to every year.",
}


class FactoryInput(BaseModel):
    nic2: int = Field(..., ge=10, le=33, description="NIC-2008 two-digit division (manufacturing 10-33)")
    persons: float = Field(..., gt=0, description="persons engaged (all employees incl. contract and unpaid)")
    gross_close: float = Field(..., gt=0, description="gross fixed assets at year end, Rs")
    output_value: float = Field(..., gt=0, description="gross value of output, Rs")
    fy: int = Field(2023, ge=2016, le=2035, description="start year of the financial year, e.g. 2023 for 2023-24")
    gross_open: float | None = Field(None, ge=0, description="gross fixed assets at year start, Rs")
    gross_addition: float | None = Field(None, ge=0, description="actual additions to fixed assets in the year, Rs")
    net_close: float | None = Field(None, ge=0, description="net fixed assets at year end, Rs")
    wages_total: float | None = Field(None, ge=0, description="wages and salaries, Rs")
    bonus: float | None = None
    pf: float | None = None
    welfare: float | None = None
    input_value: float | None = Field(None, ge=0, description="total input consumption, Rs")
    import_value: float | None = Field(None, ge=0, description="imported inputs, Rs")
    export_share: float | None = Field(None, ge=0, le=100, description="percent of output exported")
    year_initial_production: int | None = None
    type_of_org: int | None = None
    foreign_share: int | None = Field(None, description="1 = foreign entities in share capital, 2 = no")
    iso_cert: int | None = None
    rd_unit: int | None = None
    rural_urban: int | None = Field(None, description="1 rural, 2 urban")

    def record(self) -> dict:
        return self.model_dump()


class WhatIfInput(BaseModel):
    factory: FactoryInput
    capital_mult: float = Field(1.0, gt=0, le=20)
    invest_mult: float = Field(1.0, gt=0, le=20)
    curve: list[float] | None = Field(None, description="capital multipliers for a probability curve")


class BenchmarkInput(BaseModel):
    factory: FactoryInput
    shape: str | None = Field(None, description="the factory's current shape, if known (else predicted)")


class AdviseInput(BaseModel):
    """Full factory record for the structure advisor (worker counts ARE inputs here; see advisor.py)."""
    nic2: int = Field(..., ge=10, le=33, description="NIC-2008 two-digit division (manufacturing 10-33)")
    fy: int = Field(2023, ge=2016, le=2035, description="start year of the financial year")
    male: float = Field(0, ge=0, description="male workers directly employed (average persons worked)")
    female: float = Field(0, ge=0, description="female workers directly employed")
    transgender: float = Field(0, ge=0, description="transgender workers directly employed")
    contract: float = Field(0, ge=0, description="workers employed through contractors")
    supervisory: float = Field(0, ge=0, description="supervisory and managerial staff")
    other: float = Field(0, ge=0, description="other employees")
    unpaid: float = Field(0, ge=0, description="unpaid family members / proprietors / co-op members")
    persons: float | None = Field(None, gt=0, description="persons engaged; default = sum of the counts")
    net_close: float = Field(..., gt=0, description="net fixed assets at year end, Rs")
    net_open: float | None = Field(None, ge=0, description="net fixed assets at year start, Rs")
    gross_addition: float | None = Field(None, ge=0, description="actual additions to fixed assets, Rs")
    dep_year: float | None = Field(None, ge=0, description="depreciation provided in the year, Rs")
    pm_net_close: float | None = Field(None, ge=0, description="net plant & machinery at year end, Rs")
    it_net_close: float | None = Field(None, ge=0, description="net computers & software at year end, Rs")
    pm_addition: float | None = Field(None, ge=0, description="additions to plant & machinery, Rs")
    output_value: float | None = Field(None, gt=0, description="ex-factory value of output, Rs (for observed measures)")
    input_value: float | None = Field(None, ge=0, description="total inputs consumed (indigenous + imported), Rs")
    input_indigenous: float | None = Field(None, ge=0)
    input_basic: float | None = Field(None, ge=0, description="basic items consumed, Rs")
    import_value: float | None = Field(None, ge=0)
    kwh: float | None = Field(None, ge=0, description="electricity consumed (own-generated + purchased), kWh")
    wages_total: float | None = Field(None, ge=0)
    bonus: float | None = None
    pf: float | None = None
    welfare: float | None = None
    f_rent_pm: float | None = None
    f_rent_building: float | None = None
    f_rent_land: float | None = None
    f_interest: float | None = None
    export_share: float | None = Field(None, ge=0, le=100)
    year_initial_production: int | None = None
    type_of_org: int | None = None
    foreign_share: int | None = None
    iso_cert: int | None = None
    rd_unit: int | None = None
    rural_urban: int | None = None
    state: int | None = Field(None, description="ASI state code (for state labour-market context)")

    def record(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class AsiInput(BaseModel):
    record: dict = Field(..., description="factory record keyed by ASI 2023-24 column codes (see /api/form)")


class State:
    def __init__(self, cfg: dict):
        art = C.path(cfg, "artifacts")
        self.cfg = cfg
        mdir = art / "models"
        mp = mdir / "final.joblib" if (mdir / "final.joblib").exists() else mdir / "serving.joblib"
        if not mp.exists():
            raise FileNotFoundError(f"No trained model at {mp}. Run the pipeline first.")
        self.model_path = mp
        self.model = joblib.load(mp)
        self.ref = ft.IndustryReference.from_dict(read_json(art / "industry_reference.json"))
        self.defs = read_json(art / "definitions.json")
        self.card = read_json(art / "model_card.json")
        self.peers = pd.read_csv(art / "peer_benchmark.csv") if (art / "peer_benchmark.csv").exists() else None
        self.peer_meta = read_json(art / "peer_benchmark_meta.json") if (art / "peer_benchmark_meta.json").exists() else None
        self.migration = read_json(art / "migration.json") if (art / "migration.json").exists() else None
        self.importance = read_json(art / "importance.json") if (art / "importance.json").exists() else None
        self.final = read_json(art / "final_test.json") if (art / "final_test.json").exists() else None


def create_app(cfg: dict | None = None) -> FastAPI:
    cfg = cfg or C.load_config()
    app = FastAPI(title="ASI workforce-shape classifier", version="0.1.0",
                  description="Predicts which workforce shape a factory's characteristics are associated with. "
                              "Association, not causation. Factories only (ASI).")
    holder: dict = {}

    def st() -> State:
        if "s" not in holder:
            try:
                holder["s"] = State(cfg)
            except FileNotFoundError as e:
                raise HTTPException(503, str(e))
        return holder["s"]

    @app.get("/health")
    def health():
        ok = True
        try:
            s = st()
        except HTTPException:
            ok = False
        return {"status": "ok" if ok else "no_model", "model_loaded": ok,
                "synthetic": bool(ok and st().card.get("synthetic"))}

    @app.get("/meta")
    def meta():
        s = st()
        return jsonable({"model_card": s.card, "model_file": s.model_path.name, "definitions_hash": s.defs["hash"],
                         "final_test": s.final, "shapes": sp.SHAPES})

    @app.get("/definitions")
    def definitions():
        s = st()
        return jsonable({"plain_language": DEFINITIONS_TEXT, "frozen_cutoffs": s.defs})

    @app.get("/schema")
    def schema():
        return {"input": FactoryInput.model_json_schema(), "model_features": st().card["features"]}

    @app.post("/predict")
    def predict(x: FactoryInput):
        s = st()
        out = wi.predict_record(s.model, s.ref, x.record(), s.cfg)
        out["caveat"] = "Association with firm characteristics, not a statement about causes or about what to do."
        out["model"] = s.card["serving_model"]
        out["synthetic_model"] = bool(s.card.get("synthetic"))
        return jsonable(out)

    @app.post("/whatif")
    def whatif(x: WhatIfInput):
        s = st()
        return jsonable(wi.whatif(s.model, s.ref, x.factory.record(), s.cfg, x.capital_mult, x.invest_mult, x.curve))

    @app.post("/benchmark")
    def benchmark(x: BenchmarkInput):
        s = st()
        if s.peers is None:
            raise HTTPException(503, "peer benchmark not built")
        pr = wi.predict_record(s.model, s.ref, x.factory.record(), s.cfg)
        shape = x.shape or pr["predicted"]
        if shape not in sp.SHAPES:
            raise HTTPException(422, f"shape must be one of {sp.SHAPES}")
        rel_cap = pr["features"]["rel_cap_pp"]
        res = bm.query_peers(s.peers, s.peer_meta, x.factory.nic2, x.factory.persons, rel_cap, shape)
        res["shape_used"] = shape
        return jsonable(res)

    adv_holder: dict = {}

    def adv_state():
        if "a" not in adv_holder:
            from . import advisor as AD
            art = C.path(cfg, "artifacts") / "advisor"
            p = art / "advisor_final.joblib" if (art / "advisor_final.joblib").exists() else art / "advisor.joblib"
            if not p.exists():
                raise HTTPException(503, "structure advisor not trained (run advisor-train)")
            adv_holder["a"] = (AD, AD.Advisor.load(p), AD.MeasureReference.from_dict(
                read_json(art / "measure_reference.json")), p.name)
        return adv_holder["a"]

    @app.get("/advise/schema")
    def advise_schema():
        from . import advisor as AD
        return jsonable({"input": AdviseInput.model_json_schema(), "measures": cfg["advisor"]["measures"],
                         "decision_measure": cfg["advisor"]["decision_measure"],
                         "advisor_features": {m: AD.advisor_columns(cfg, m) for m in AD.MEASURES},
                         "rule": {"min_gain": cfg["advisor"]["min_gain"], "min_comparable": cfg["advisor"]["overlap"]
                                  ["min_n"], "interval": cfg["advisor"]["gain_interval"]},
                         "caveats": AD.CAVEATS})

    @app.post("/advise")
    def advise(x: AdviseInput):
        s = st()
        AD, adv, mref, name = adv_state()
        try:
            out = AD.advise_record(x.record(), s.cfg, adv, s.ref, mref, s.defs)
        except ValueError as e:
            raise HTTPException(422, str(e))
        out["advisor_model"] = name
        return jsonable(out)

    # ---- web app (ASI-coded input, advice + SHAP) ------------------------------------------------------------
    from fastapi.responses import RedirectResponse
    from fastapi.staticfiles import StaticFiles
    from . import asi_input as AI
    web = Path(__file__).parent / "web"
    if web.exists():   # previous single-factory form, kept at /legacy/
        app.mount("/legacy", StaticFiles(directory=web, html=True), name="legacy")

    @app.get("/app", include_in_schema=False)
    @app.get("/app/", include_in_schema=False)
    def old_app():
        return RedirectResponse("/legacy/")

    @app.get("/api/form")
    def api_form():
        return AI.form_spec(cfg)

    @app.get("/api/example")
    def api_example():
        return {"record": AI.EXAMPLE, "note": "Made-up, typical-looking factory; not a real ASI record."}

    @app.get("/api/model_info")
    def api_model_info():
        s = st()
        art = C.path(cfg, "artifacts")
        def rj(p):
            return read_json(p) if p.exists() else None
        av = rj(art / "advisor" / "advisor_validation.json")
        return jsonable({
            "classifier": {"model": s.card["serving_model"], "validation_macro_f1": s.card["validation_macro_f1"],
                           "final_test": {k: (s.final or {}).get(k) for k in ("validation_macro_f1",)} |
                           {"test_macro_f1": ((s.final or {}).get("test") or {}).get("macro_f1")}},
            "advisor": {"meta": {k: v for k, v in (rj(art / "advisor" / "advisor_meta.json") or {}).items()
                                 if k in ("chosen", "selection", "train_years", "valid_years")},
                        "validation": (av or {}).get("validation"), "matching": (av or {}).get("matching"),
                        "placebo": (av or {}).get("placebo"),
                        "sensitivity": {k: {kk: v.get(kk) for kk in ("r2", "move_share", "mean_abs_gain")}
                                        for k, v in ((av or {}).get("sensitivity") or {}).items()},
                        "test": (rj(art / "advisor" / "final_test.json") or {}).get("test")},
            "global_shap": rj(art / "advisor" / "shap_global.json"),
            "rule": {"min_gain": cfg["advisor"]["min_gain"], "min_comparable": cfg["advisor"]["overlap"]["min_n"],
                     "interval_level": cfg["advisor"]["gain_interval"]["level"]}})

    @app.post("/api/advise_asi")
    def api_advise_asi(x: AsiInput):
        from . import shap_explain as SX
        s = st()
        AD, adv, mref, name = adv_state()
        try:
            rec, warnings = AI.to_record(x.record, cfg)
            out = AD.advise_record(rec, s.cfg, adv, s.ref, mref, s.defs)
            d, F, shape = AD.record_features(rec, s.cfg, s.ref, s.defs)
        except (AI.InputError, ValueError) as e:
            raise HTTPException(422, str(e))
        g = out["gain_vs_current"]
        n_ok = {k: v >= cfg["advisor"]["overlap"]["min_n"] for k, v in out["n_comparable_by_shape"].items()}
        alts = [k for k in sp.SHAPES if k != shape and n_ok.get(k)] or [k for k in sp.SHAPES if k != shape]
        target = out["target_shape"] or max(alts, key=lambda k: g[k]["gain"])
        out["explained_alternative"] = target
        out["shap_advice"] = SX.explain_advice(adv, F, shape, target, cfg)
        feats = ft.build_features(d, s.ref, s.cfg)
        out["shap_classifier"] = SX.explain_classifier(s.model, feats, s.card["features"], s.cfg)
        cut = sp._lookup(d, s.defs, ["lo", "hi", "chi"]).iloc[0]
        out["shape_rule"] = {"base_share_low_cutoff": float(cut["lo"]), "base_share_high_cutoff": float(cut["hi"]),
                             "contract_share_cutoff": float(max(cut["chi"], s.defs["params"]["contract_floor"])),
                             "group": s.defs["nic2_to_group"].get(str(int(d["nic2"].iloc[0])), "all")}
        out["persons"] = float(d["persons"].iloc[0])
        out["warnings"] = warnings
        out["advisor_model"] = name
        return jsonable(out)

    @app.get("/migration")
    def migration():
        s = st()
        if s.migration is None:
            raise HTTPException(503, "migration table not built")
        return jsonable(s.migration)

    @app.get("/importance")
    def importance():
        s = st()
        if s.importance is None:
            raise HTTPException(503, "importance not built")
        return jsonable(s.importance)

    # ---- replay website (React build in web_app/, data from `replay`) ----------------------------------------
    import json as _json
    from fastapi.responses import FileResponse
    rdir = C.path(cfg, "artifacts") / "advisor" / "replay"

    def _rjson(name: str):
        f = rdir / name
        if not f.exists():
            raise HTTPException(503, "replay data not built: run `python -m asi_shapes.cli replay`")
        return _json.loads(f.read_text())

    @app.get("/api/replay/meta")
    def replay_meta():
        return _rjson("meta.json")

    @app.get("/api/replay/scheme/{name}")
    def replay_scheme(name: str):
        shown = {s["scheme"] for s in _rjson("meta.json")["schemes"] if s.get("page")}
        if name not in shown:   # only published groupings are served
            raise HTTPException(404, "unknown grouping")
        return _rjson(f"scheme_{name}.json")

    spa = Path(__file__).parent / "web_app"
    if (spa / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=spa / "assets"), name="assets")

        @app.get("/favicon.svg", include_in_schema=False)
        def favicon():
            return FileResponse(spa / "favicon.svg")

        @app.get("/", include_in_schema=False)
        @app.get("/by/{rest:path}", include_in_schema=False)
        def spa_index(rest: str = ""):
            return FileResponse(spa / "index.html")
    return app
