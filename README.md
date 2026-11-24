# ASI workforce-shape classifier (backend + model)

Classifies Indian **factories** into four workforce shapes from firm characteristics, as automation rises, using
only the Annual Survey of Industries (ASI) unit-level files for **2016-17 to 2023-24**.

| Shape | Meaning (cut-offs per 2-digit NIC, fitted once on 2016-17..2018-19, then frozen) |
|---|---|
| Pyramid | base share above the top-third cut-off |
| Column | base share between the cut-offs, contract share not unusually high |
| Diamond | base share below the bottom-third cut-off (large middle/support layer) |
| Contract-hollow | contract share of the base above the top-third cut-off *and* above `contract_floor` |

`base` = direct workers (male + female + transgender) + contract workers.
`base_share` = base / (base + supervisory and managerial + other employees); unpaid family workers are excluded.

The label is **constructed by rule** from worker counts. The model never sees worker counts, so accuracy means
*"how well do factory characteristics (size, capital, investment, output, wages, ownership...) predict the structure"*,
not "how well do we reproduce an official label".

> **This repository: the structure advisor.** It holds the advisor (`advisor.py`, `walkforward.py`, `evolution.py`,
> `replay.py`), the React replay website (`frontend/`, built into `src/asi_shapes/web_app/`), the frozen shape rule
> (`artifacts/definitions.json`) and the trained advisor (`artifacts/advisor/`). The workforce shape is assigned by the
> frozen rule, so the trained shape classifier and its results are **not** included (shared code such as features and
> the preprocessor is kept because the advisor uses it).
>
> **Data:** `data/raw/` holds the ASI 2016-17..2023-24 unit-level files (MoSPI microdata). Keep this repository
> private and respect MoSPI's terms of use. `data/processed/` is not included: rebuild it with
> `python -m asi_shapes.cli harmonise` then `python -m asi_shapes.cli build`.

## Quick start

```bash
pip install -r requirements.txt
make test                       # 60 tests, ~40 s
make demo                       # full pipeline on synthetic data -> runs/synthetic/
python -m asi_shapes.cli --synthetic serve      # API on http://127.0.0.1:8000/docs
```

## Using the real ASI files

1. Register at the MoSPI microdata portal and download the 8 years (catalogue ids: 2016-17=145, 2017-18=149,
   2018-19=150, 2019-20=277, 2020-21=275, 2021-22=188, 2022-23=205, 2023-24=256).
2. Put each block file in `data/raw/<2016-17>/` etc. (`.csv`, `.txt`, `.parquet` or `.dta`). **File names must contain the
   block letter** as `blkA`, `Block_E`, ... (A, B, C, E required; H, I, J optional). Rename files if needed.
3. `python -m asi_shapes.cli inspect` lists every file, its columns and which standard names resolve. Fix misses in
   `config/column_overrides.yaml`. **Unverified names** (the crosswalk marks them `CHECK`): all of 2020-21; Block E for
   2017-18..2022-23; Block C for 2018-19..2023-24; Blocks H, I, J everywhere (aliases are guesses).
4. Check in the schedule that 2023-24 Block E item 10 is "total employees" and fix `staff_layout` in `config.yaml`
   if needed. `reports/staff_recode_qa.csv` compares recomputed totals with the reported total rows; the run aborts if
   more than 50% disagree.
5. Replace `automation.price_index` in `config.yaml` with the WPI (manufactured products) series. The shipped values
   are an **illustrative 3%/yr** placeholder.
6. `python -m asi_shapes.cli run-all` (or the stages one by one, below).
7. Check `reports/column_resolution.csv`, `harmonise_notes.csv`, `cleaning_log.csv`, and count distinct `psl` values
   (it is probably masked, which is why this is a repeated cross-section and not a panel).

## Stages / CLI

`inspect` -> `harmonise` -> `clean` -> `freeze` -> `label` -> `train` -> `ablate` -> `explain` -> `benchmark` ->
`migration` -> `test-final` -> `serve`; `build` = clean+freeze+label; `run-all` = everything.
Add `--synthetic` to work in `runs/synthetic/` (never mixes with real data).

* `freeze` refuses to overwrite existing definitions (`--force` to refit deliberately).
* `test-final` evaluates the 2023-24 test year **once**, then writes `artifacts/final_test.json`; later calls reuse it.
  The serving model is refit on 2016-17..2022-23 for that single test.

## Design decisions that matter

* **Leakage rules** (`features.py`, enforced by `assert_no_leakage` and tests): no worker, contract, supervisory,
  other counts or shares, no span of control, no wages by category, no shape, no automation stage as features.
  Per-person denominators use persons engaged. CIN is never used. Money levels enter as **log-differences from the
  same NIC-2 x year median**, so nominal inflation does not drift.
* **Automation stage (0-3)** uses capital intensity (deflated), investment rate and base share against base-period
  industry medians. It uses base share, so it is for reporting only.
* **Splits:** train 2016-17..2021-22, validation 2022-23, test 2023-24; state-grouped CV on train.
* **Models:** baseline prior, multinomial logit, depth-4 tree, random forest, gradient boosting (LightGBM, else
  scikit-learn HistGradientBoosting). Serving model = gradient boosting (config); the simplest-within-tolerance rule is
  also computed and reported in `model_card.json`.
* **Ablations** (`reports/ablations.csv`): all, automation_only, no_wage, no_year, formal-training years, exclude COVID
  year, quartile cut-offs.
* **Peer benchmark / what-if** are associations read from the model and the data, not causal effects.

## Deviations from `docs/PLAN.md` (read before presenting)

1. `contract_floor = 0.10` (config): contract-hollow also needs contract share above 10%. Set `0.0` for the literal plan.
2. Capital measures use persons engaged, not workers, to avoid leaking the base count.
3. Gross value of output = Block J ex-factory value (fallback: cost of production from Block A). Other receipts
   (Block G) are not added; net value added is not computed. H/I/J column names are guesses.
4. Block C total rows are auto-detected (highest row number equals the sum of the others) and dropped.
5. State is a CV group, not a feature. `year_index` is a feature (ablation `no_year` tests it).
6. Hyper-parameters are fixed in `config.yaml`; no tuning search.
7. Industry reference medians (label-free) use each year's own data, including the test year.
8. SHAP is optional (skipped if the package is missing).
9. **Real-data run:** capital uses the NET value of fixed assets (`capital.basis: net`), because ~47% of open
   factories leave gross values blank; investment rate = additions / net opening; `dep_rate` replaces `net_to_gross`.
10. **Real-data run:** Blocks C, H, I, J keep only their verified grand-total row (`block_totals` in config;
    see `reports/block_totals_qa.csv`), because they carry subtotal rows. 2023-24 is read from SPSS `.sav`
    (needs `pyreadstat`). Results: `reports/RESULTS.md`.
11. **Structure advisor** (`advisor.py`, `config.yaml: advisor`): predicts performance (value added, surplus proxy,
    labour cost share, output per person) under each of the four shapes and returns STAY / MOVE_TO with reasons.
    Shape IS an input there; its feature set is separate from the classifier's and has its own guard. CLI
    `advisor-train`, `advisor-evaluate`, `advisor-test-final`, `advise --json f.json`; API `POST /advise`,
    `GET /advise/schema`. Own test-year lock: `artifacts/advisor/final_test.json`. Results: `reports/RESULTS_ADVISOR.md`.

12. **Walk-forward and evolution** (`walkforward.py`, `evolution.py`): `advisor-walkforward` (train <= t, score t+1,
    t+2); `evolution-groups` (real data, groups of similar factories followed from t to t+2, since PSL is masked);
    `evolution-simulate` (SYNTHETIC companies with ids and planted true effects, in `runs/simulation/`). The test
    year is never used. Results: `reports/RESULTS_ADVISOR.md`.

## Website: Factory Structure Replay (React)

`make site`, or: `python -m asi_shapes.cli replay` (data), `cd frontend && npm install && npm run build` (React +
TypeScript + Recharts, built into `src/asi_shapes/web_app/`), then `python -m asi_shapes.cli serve` and open
http://127.0.0.1:8000/ . Real data only.

* **Replay** (`replay.py`): each year 2017-18..2022-23 is advised by a model trained only on earlier years (cached in
  `artifacts/advisor/replay/advice_<year>.parquet`). Factories are grouped (PSL is masked) under 10 candidate
  groupings; a group's advice is MOVE when at least half its factories are advised to move, and it "followed" when
  the advised shape's share rose by the next year. Value added per person = group median, 2016-17 prices (WPI).
  2023-24 is shown (`replay.include_test_year: true`) only because the one-time `advisor-test-final` has already
  run; it is reported, not used for any choice.
* **Pages**: a grouping gets a page when following the advice went with faster next-year growth, with at least 10
  group-years each way (`replay` in config); labelled *clear* if the 90% bootstrap range is above zero, else
  *suggestive*. Only the groupings in `replay.site_pages` (State) are published. The test year is never used.
* API: `GET /api/replay/meta`, `GET /api/replay/scheme/{name}`. The earlier single-factory form is at `/legacy/`.

## Web app (legacy): Factory Structure Advisor

Served at http://127.0.0.1:8000/legacy/ . Add `#demo` to the URL to load
a made-up example factory and run it; `#about` opens the model page.

* **Input:** a factory record keyed by the ASI 2023-24 column codes. Long-block items carry their row number:
  `E5_EI6` = Block E row 5 (contract workers), average persons worked; `C10_c_113` = total fixed assets, net
  closing value; `J12_J113` = total ex-factory value. The form (`GET /api/form`) lists every field with its official
  label; the dropdown codes come from the 2023-24 SPSS value labels (`config/reference/asi_2023_24_value_labels.json`).
  Mapping: `src/asi_shapes/asi_input.py`.
* **Output** (`POST /api/advise_asi`): current shape (frozen rule, with the industry cut-offs); predicted change in
  value added per person for each shape with uncertainty; STAY / MOVE TOWARD <shape> with plain-English reasons and
  comparable-factory counts; all four performance measures; and SHAP explanations (`src/asi_shapes/shap_explain.py`):
  what drives the factory's predicted value added, why the recommended (or best alternative) shape differs from the
  current one for this factory, and what pushes the shape classifier.
* **About page** (`GET /api/model_info`): classifier and advisor scores (validation and the one-time test), matching,
  placebo and sensitivity checks, and global SHAP importance (`advisor-explain`).
* Frontend: plain HTML/CSS/JS in `src/asi_shapes/web/`, no build step and no external libraries. Local use only:
  no authentication.

## API (FastAPI)

`GET /health /meta /definitions /schema /migration /importance`; `POST /predict`, `/whatif`, `/benchmark`.
Minimum input to `/predict`: `nic2, persons, gross_close, output_value` (more fields improve it). Local use only: no
authentication.

## Layout

```
config/            config.yaml, column_overrides.yaml, reference/ (the two crosswalk CSVs)
docs/PLAN.md       the plan this code implements
src/asi_shapes/    crosswalk, io, harmonise, clean, shapes, features, split, models, evaluate, explain,
                   benchmark, whatif, synthetic, pipeline, api, cli
tests/             60 tests (run on a small synthetic run)
data/raw/<year>/   put real files here        runs/synthetic/   synthetic run output
artifacts/         definitions, models, metrics, benchmark, migration, importance, manifest
reports/           column_resolution, staff_recode_qa, cleaning_log, ablations, tree_rulebook
```
