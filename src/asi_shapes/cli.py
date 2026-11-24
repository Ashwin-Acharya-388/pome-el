"""Command line interface: `python -m asi_shapes.cli <command>`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import config as C
from . import harmonise as hm
from . import io as aio
from . import pipeline as P
from . import synthetic as syn
from .utils import setup_logging


def _cfg(a) -> dict:
    cfg = C.load_config(a.config, a.root)
    return P.synthetic_cfg(cfg) if a.synthetic else cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="asi-shapes", description=__doc__)
    ap.add_argument("--config", help="path to config.yaml")
    ap.add_argument("--root", help="project root (default: the repository)")
    ap.add_argument("--synthetic", action="store_true", help="work inside runs/synthetic (never mixes with real data)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect", help="list raw files, columns and which standard names resolve")
    s = sub.add_parser("make-synthetic", help="write SYNTHETIC ASI-style raw files")
    s.add_argument("--n-per-year", type=int)
    for name in ("harmonise", "clean", "label", "train", "ablate", "explain", "benchmark", "migration"):
        sub.add_parser(name)
    sub.add_parser("build", help="clean + freeze (if needed) + label")
    sub.add_parser("improve", help="improvement experiments, state-grouped CV on train+validation years only")
    sub.add_parser("advisor-train", help="structure advisor: fit performance models (train years, pick on validation)")
    sub.add_parser("advisor-evaluate", help="structure advisor: validation, matching, placebo and sensitivity checks")
    sub.add_parser("advisor-walkforward", help="structure advisor: train on years <= t, score t+1 and t+2 (test year never used)")
    sub.add_parser("evolution-groups", help="real data: train <= t, follow groups of similar factories to t+1, t+2")
    sub.add_parser("evolution-simulate", help="SYNTHETIC companies with ids: advice vs planted truth, followers vs not")
    sy_ = sub.add_parser("advisor-score-year", help="score the advisor on one later, never-trained-on year (e.g. 2024)")
    sy_.add_argument("--year", type=int, required=True)
    rp_ = sub.add_parser("replay", help="website data: each year advised by a model trained on earlier years, by group")
    rp_.add_argument("--force", action="store_true", help="refit the yearly models instead of using the cache")
    sub.add_parser("advisor-explain", help="structure advisor: global SHAP importance (validation sample) for the web app")
    at = sub.add_parser("advisor-test-final", help="structure advisor: score the test year ONCE, then lock")
    at.add_argument("--force", action="store_true")
    adv = sub.add_parser("advise", help="advice for one factory record")
    adv.add_argument("--json", required=True, help="path to a JSON file with the factory record")
    f = sub.add_parser("freeze", help="fit and freeze shape cut-offs on the base period")
    f.add_argument("--force", action="store_true")
    t = sub.add_parser("test-final", help="evaluate once on the held-out test year, then lock")
    t.add_argument("--force", action="store_true")
    sv = sub.add_parser("serve", help="start the FastAPI backend")
    sv.add_argument("--host")
    sv.add_argument("--port", type=int)
    r = sub.add_parser("run-all", help="every stage in order")
    r.add_argument("--n-per-year", type=int, help="synthetic only")
    r.add_argument("--force", action="store_true")
    r.add_argument("--fresh", action="store_true", help="synthetic only: wipe runs/synthetic first")
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = [x for x in argv if x in ("--synthetic", "-v", "--verbose")] + [x for x in argv if x not in ("--synthetic", "-v", "--verbose")]
    a = ap.parse_args(argv)
    setup_logging()
    cfg = _cfg(a)

    if a.cmd == "inspect":
        rows = []
        for fy in cfg["years"]:
            rows += hm.inspect_year(cfg, fy)
        df = pd.DataFrame(rows)
        C.ensure(cfg, "reports")
        df.to_csv(C.path(cfg, "reports") / "inspect.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_colwidth", 60):
            print(df.drop(columns=["columns"]).to_string(index=False))
        print(f"\nfull column lists: {C.path(cfg, 'reports') / 'inspect.csv'}")
    elif a.cmd == "make-synthetic":
        scfg = P.synthetic_cfg(C.load_config(a.config, a.root))
        p = syn.generate(scfg, n_per_year=a.n_per_year)
        print(f"synthetic files written to {p}")
    elif a.cmd == "harmonise":
        P.stage_harmonise(cfg)
    elif a.cmd == "clean":
        P.stage_clean(cfg)
    elif a.cmd == "freeze":
        P.stage_freeze(cfg, force=a.force)
    elif a.cmd == "label":
        P.stage_label(cfg)
    elif a.cmd == "improve":
        from . import improve as imp
        lab, feats = P.load_data(cfg)
        s = imp.run(cfg, lab, feats)
        cols = ["experiment", "oof_macro_f1", "fold_sd", "accuracy", "log_loss"]
        print(pd.DataFrame(s["results"])[cols].round(4).to_string(index=False))
        print("best:", s["best_experiment"], "| near cut-off:", {k: round(v, 3) if isinstance(v, float) else v
                                                                 for k, v in s["near_cutoff"].items()})
    elif a.cmd == "advisor-train":
        from . import advisor as AD
        m = AD.stage_train(cfg)
        print(json.dumps({"chosen": m["chosen"], "selection": m["selection"]}, indent=2, default=str))
    elif a.cmd == "advisor-evaluate":
        from . import advisor as AD
        r_ = AD.stage_evaluate(cfg)
        print(json.dumps({k: r_[k] for k in ("validation", "advice_validation", "matching", "placebo")}, indent=2,
                         default=str))
    elif a.cmd == "advisor-walkforward":
        from . import walkforward as WF
        print(WF.stage_walkforward(cfg).to_string(index=False))
    elif a.cmd == "evolution-groups":
        from . import evolution as EV
        print(json.dumps(EV.stage_groups(cfg)["by_horizon"], indent=1))
    elif a.cmd == "evolution-simulate":
        from . import evolution as EV
        print(json.dumps(EV.stage_simulate(cfg)["results"], indent=1))
    elif a.cmd == "advisor-score-year":
        from . import walkforward as WF
        r_ = WF.stage_score_year(cfg, a.year)
        print(pd.DataFrame(r_["scores"]).round(4).to_string(index=False)); print(json.dumps(r_["advice"], indent=1))
    elif a.cmd == "replay":
        from . import replay as RP
        print(json.dumps(RP.stage_replay(cfg, force=a.force)["schemes"], indent=1, default=str))
    elif a.cmd == "advisor-explain":
        from . import advisor as AD
        from . import shap_explain as SX
        from . import split as spl_
        from .utils import write_json
        art = C.path(cfg, "artifacts") / "advisor"
        fin = art / "advisor_final.joblib"
        adv_ = AD.Advisor.load(fin if fin.exists() else art / "advisor.joblib")
        D, _ = AD.load_inputs(cfg)
        va = spl_.split_masks(D, cfg)["valid"].values
        g = SX.global_advisor_importance(adv_, D[va], cfg)
        write_json(g, art / "shap_global.json")
        print(json.dumps(g["mean_abs_shap"][:10], indent=1))
    elif a.cmd == "advisor-test-final":
        from . import advisor as AD
        r_ = AD.stage_test_final(cfg, force=a.force)
        print(json.dumps({"test": r_["test"], "advice_test": r_["advice_test"]}, indent=2, default=str))
    elif a.cmd == "advise":
        from . import advisor as AD
        from .features import IndustryReference
        from .utils import jsonable, read_json
        art = C.path(cfg, "artifacts")
        fin = art / "advisor" / "advisor_final.joblib"
        adv_ = AD.Advisor.load(fin if fin.exists() else art / "advisor" / "advisor.joblib")
        out = AD.advise_record(json.loads(Path(a.json).read_text()), cfg, adv_,
                               IndustryReference.from_dict(read_json(art / "industry_reference.json")),
                               AD.MeasureReference.from_dict(read_json(art / "advisor" / "measure_reference.json")),
                               read_json(art / "definitions.json"))
        print(json.dumps(jsonable(out), indent=2))
    elif a.cmd == "build":
        P.stage_clean(cfg)
        P.stage_freeze(cfg)
        P.stage_label(cfg)
    elif a.cmd == "train":
        r_ = P.stage_train(cfg)
        print(json.dumps({k: round(v["macro_f1"], 4) for k, v in r_["validation"].items()}, indent=2))
    elif a.cmd == "ablate":
        print(P.stage_ablate(cfg).to_string(index=False))
    elif a.cmd == "explain":
        P.stage_explain(cfg)
    elif a.cmd == "benchmark":
        P.stage_benchmark(cfg)
    elif a.cmd == "migration":
        print(P.stage_migration(cfg)["table"].to_string(index=False))
    elif a.cmd == "test-final":
        out = P.stage_test_final(cfg, force=a.force)
        print(json.dumps({k: out[k] for k in ("model", "validation_macro_f1")} | {"test_macro_f1": out["test"]["macro_f1"]}, indent=2))
    elif a.cmd == "serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(cfg), host=a.host or cfg["api"]["host"], port=a.port or cfg["api"]["port"])
    elif a.cmd == "run-all":
        res = P.run_all(C.load_config(a.config, a.root), synthetic=a.synthetic, n_per_year=a.n_per_year,
                        force=a.force, fresh=a.fresh)
        print("\nvalidation macro-F1:", {k: round(v["macro_f1"], 3) for k, v in res["train"]["validation"].items()})
        if res["final"]:
            print("final test macro-F1:", round(res["final"]["test"]["macro_f1"], 3))
        if a.synthetic:
            print("NOTE: synthetic data - this demonstrates the pipeline, it is not a finding.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
