# Structure advisor: results on ASI 2016-17 to 2023-24

The structure advisor answers one question: *"for factories like mine, which workforce shape goes with better
performance?"* It uses only the real ASI files. Models were chosen on 2022-23. The 2023-24 test year was used
**once**, at the end (`artifacts/advisor/final_test.json`).

**Read this first.** Everything below is an **association** between shape and performance among similar factories.
It is **not** proof that changing shape would change performance. Firms choose their shape for reasons the data do
not show. Switching costs, retraining, labour-law limits and contract terms are not modelled. The advisor never
says "cut workers": a move toward another shape can mean adding supervisory, technical or support staff, or turning
contract workers into direct employees.

## 1. What is measured

Every score is measured against the typical factory (the median) in the same industry (NIC 2-digit) and the same
year, so 0 means "typical" and inflation and industry differences cancel out.

| Measure | How it is built (ASI items) | Better is |
|---|---|---|
| **Value added per person** (used for the advice) | log of (output − inputs) ÷ persons engaged. Output = Block J ex-factory value; inputs = Block H + Block I totals | higher |
| Operating surplus per person (**a proxy, not profit**) | value added − labour cost − rent − interest − depreciation, per person, as a share of typical output per person. Labour cost = Block E wages + bonus, PF and welfare (Block A); rent = F6 + F8 + F9; interest = F10; depreciation = Block C row 10 | higher |
| Labour cost share | labour cost ÷ output | lower |
| Output per person | log of output ÷ persons engaged | higher |

**Data:**
* Out of 356,302 factory-years, 322,568 have a Block J output value and are used. The others report only a cost of production, which cannot serve as output.
* Value added is zero or negative for 6.4% of factories, so those rows drop out of the value-added measure only.
* Extreme values are capped within each industry, using limits taken from the training years only.

**What the model sees:** size, capital per person, investment, asset mix (plant and machinery, computers), electricity
use per person, input mix, import and export shares, age, ownership, R&D unit, ISO certification, rural/urban,
state labour-market context, industry, year, and **the shape**. Worker numbers enter **only** through the shape. Nothing
that is part of an outcome (output, inputs, wages, rent, interest, depreciation) is an input. A test checks this, and
it is kept separate from the shape classifier's own leakage rules, which are unchanged.

## 2. How good are the predictions?

Two designs were compared on 2022-23: one model with shape as an input, and one model per shape. The single model
was clearly better for surplus and labour cost share, and the two tied for value added and output.

| Measure | Model used | R² validation (2022-23) | R² test (2023-24) | Typical error, test (MAE) | 90% interval covers, test |
|---|---|---|---|---|---|
| Value added per person | single model | 0.49 | 0.50 | 0.52 log points | 89.9% |
| Surplus proxy per person | single model | 0.41 | 0.43 | 0.22 | 90.3% |
| Labour cost share | single model | 0.45 | 0.37 | 0.10 | 90.4% |
| Output per person | one per shape | 0.70 | 0.71 | 0.47 log points | 89.6% |

* The models explain 40-70% of the differences between factories, and they hold up on 2023-24.
* The 90% prediction intervals contain the true value 90% of the time, as they should.
* Individual factories still vary a lot: an interval for value added is about ±1.1 log points wide. So the advisor states how sure it is about the *average* gain for factories like yours (Section 3), not about one factory's exact result.

## 3. The advice rule

For each factory, the model predicts its score under all four shapes, keeping everything else fixed. It then
compares each one with the factory's current shape. It recommends **MOVE TOWARD a shape** only if all three
conditions hold:
1. the predicted gain in value added per person is at least **0.05 log points** (about 5%);
2. the lower end of the 90% uncertainty range for that gain (from 10 bootstrap refits) is **above zero**;
3. at least **30 comparable factories** actually have that shape. "Comparable" means the same industry, size band and capital band, falling back to industry and size, then industry only.

Otherwise the advice is **STAY**, with the reason in plain words and the number of comparable factories.

## 4. What the advisor finds

**Diamond, a thicker supervisory, technical and support middle, goes with the highest value added per person in
almost every industry and size band.** Pyramid goes with the lowest.

Predicted value added per person by shape (validation factories, log points against the industry median):

| Size (persons) | Pyramid | Column | Diamond | Contract-hollow |
|---|---|---|---|---|
| 0-49 | −0.30 | −0.18 | **−0.12** | −0.23 |
| 50-199 | −0.04 | 0.06 | **0.16** | 0.02 |
| 200-999 | 0.26 | 0.34 | **0.42** | 0.32 |
| 1000+ | 0.53 | 0.60 | **0.67** | 0.58 |

* Diamond is the best shape in 91 of 95 industry-by-size cells. Column wins the other 4: beverages (three size bands) and large (1000+) electronics factories.
* The diamond-minus-pyramid gap is about 0.15-0.25 log points (roughly 16-28%) in most industries. It is largest in tobacco (0.38), other manufacturing (0.25), textiles (0.23), apparel and leather (0.21) and motor vehicles (0.20). It is smallest in beverages (0.05) and wood (0.14).
* Size matters far more than shape: moving from 0-49 to 1000+ workers goes with about +0.8 log points, against about +0.2 to +0.35 for pyramid → diamond.

**What the advice says (2022-23; the 2023-24 test gives the same picture):**

| Current shape | STAY | Move toward diamond | Move toward column | Other |
|---|---|---|---|---|
| Pyramid | 7% | 82% | 10% | 2% |
| Contract-hollow | 31% | 66% | 3% | 0% |
| Column | 43% | 56% | — | 1% |
| Diamond | 99% | — | 1% | 1% |

Overall, 55% of factories get a MOVE recommendation (54% in the 2023-24 test), and 92-93% of those point toward
diamond.

## 5. Can we trust this? The checks

| Check | Result | What it means |
|---|---|---|
| **Matching:** each factory compared with its nearest real twin of another shape (same industry, size and capital band) | The direction agrees for **12 of 12** shape pairs; correlation 0.98. Real twins show *larger* gaps than the model (e.g. pyramid → diamond: +0.36 for twins vs +0.20 from the model) | The pattern is in the raw data, not invented by the model. The model is, if anything, cautious |
| **Placebo:** shapes shuffled at random within similar groups | MOVE advice falls from 55% to **0.2%**; average gain falls from 0.097 to **0.006** | When shape carries no real information, the advisor correctly finds nothing |
| Train without the COVID year | MOVE 54%; mostly diamond | COVID does not drive the result |
| Quartile instead of one-third cut-offs | MOVE 58%; mostly diamond | Not an artefact of where the cut-offs sit |
| **Average pay per person added as an input** | MOVE falls to **7%**; average gain 0.022; the target becomes mixed (55% contract-hollow) | **The most important check.** See below |

**The key caveat.** Diamond factories pay more per person, because they employ more supervisors, managers and
technical staff. Once the model is told each factory's average pay, most of the diamond advantage disappears. So
most of what makes diamonds look better is the **skilled, better-paid workforce that comes with them**, not the
shape of the organisation chart by itself. The advice should therefore be read as *"factories like yours that have
invested in a skilled middle layer tend to add more value per person"*. It does not say that relabelling or
reshuffling staff would raise output. (Pay was left out of the main model on purpose: it is part of what a shape
change would alter.)

## 6. Limits (say these in the presentation)

* **Association, not cause.** Better-run or better-funded factories may choose diamond shapes. We cannot separate the shape from the firm that chose it.
* **Selection into shape.** We compare factories that already have each shape. A factory that switched might not look like them.
* **No factory panel.** The ASI identifier is masked, so we never see a factory change shape and what happened next.
* **The surplus measure is a proxy**, built from survey items, not accounting profit. Value added excludes Block G receipts and some Block F expenses, so it is not the official ASI value-added figure.
* **No switching costs.** Hiring, training, severance and labour-law rules are not modelled; nor are contract terms.
* **The cut-offs are our own definitions.** The shapes come from rules we wrote and froze on 2016-19.
* **Pay matters a lot** (Section 5). The size of the "diamond advantage" depends heavily on whether pay is held fixed.

## 7. Where the outputs are

* `artifacts/advisor/`: trained advisor, measure reference, model choices (`advisor_meta.json`), validation and robustness results (`advisor_validation.json`), and the one-time test (`final_test.json`).
* `reports/advisor_validation.csv`, `advisor_sensitivity.csv`, `advisor_matching_check.csv`, `advisor_best_shape_by_cell.csv`.
* API: `POST /advise` (full factory record including worker counts) and `GET /advise/schema`. CLI: `advisor-train`, `advisor-evaluate`, `advisor-test-final`, `advise --json file.json`.

## Walk-forward check (train on years <= t, score t+1 and t+2)

`python -m asi_shapes.cli advisor-walkforward` (`walkforward.py`). Origins t = 2016-17 .. 2020-21. The S/T learner is
chosen inside each window (fit on <= t-1, validate on t), then refit on <= t. The 2023-24 test year is never a
target. Averages over origins (`reports/advisor_walkforward_summary.csv`; per origin: `advisor_walkforward.csv`):

| Measure | Horizon | R2 | Coverage of 90% range | Mean range width | Direction accuracy* |
|---|---|---|---|---|---|
| Value added per person (decision measure) | t+1 | 0.50 | 89.9% | 2.27 | 77.3% |
| | t+2 | 0.49 | 89.6% | 2.27 | 76.8% |
| Output per person | t+1 | 0.71 | 89.5% | 1.96 | 83.0% |
| | t+2 | 0.70 | 89.1% | 1.96 | 82.6% |
| Labour cost share | t+1 | 0.44 | 90.5% | 0.41 | 75.0% |
| | t+2 | 0.40 | 90.4% | 0.41 | 74.8% |
| Surplus proxy per person | t+1 | 0.42 | 90.4% | 1.07 | 65.1% |
| | t+2 | 0.37 | 90.0% | 1.08 | 64.5% |

\* share of factories correctly predicted to be above or below their industry-year median.
Coverage stays at the 90% target one and two years ahead; R2 and accuracy lose only 0.01-0.05 between t+1 and t+2.

## How factories evolve after advice (`evolution.py`)

### A. Real ASI, groups of similar factories (`evolution-groups`)
PSL is masked, so we follow groups (NIC-2 x state x size band, at least 30 factories in both years), not single
factories. The advisor is trained on years <= t (t = 2016-17 .. 2020-21) and re-advises the same groups in t+1 and
t+2 with that fixed model. The test year is never used. Files: `reports/evolution_groups.csv`, `evolution_groups_summary.csv`.

| | t+1 | t+2 |
|---|---|---|
| Groups followed per origin | 342-377 | 336-364 |
| Groups advised to move (almost all toward diamond) | 16-241 | 160-240 |
| Value-added change, groups that moved toward the advice minus groups that did not | **+0.025** | **+0.034** |
| Share of origin/horizon pairs where that difference is positive | 7 of 9 overall | |
| Change in share advised to move: groups that moved / did not | -0.05 / +0.02 | -0.05 / +0.02 |
| Groups whose majority advice is unchanged | 87% | 83% |
| Correlation of change in diamond share with change in value added | 0.09 | 0.09 |

Groups that moved toward the advised shape improved slightly more (about 2.5-3.5% in value added per person
relative to their industry), and once they moved, fewer of their factories were advised to move again. The
association is small and observational (group composition changes as factories enter and exit). The t = 2020-21
window picked the T-learner and advised only 28% of groups to move, against 48-59% for the S-learner windows: the
amount of MOVE advice depends on the learner.

### B. Simulated companies with ids (`evolution-simulate`, SYNTHETIC: `runs/simulation/`)
30,000 synthetic factories, starting characteristics drawn from real 2016-17 rows, then simulated growth, automation,
shape changes, exit and entry. True shape effects are planted; hidden quality u raises both productivity and the
chance of becoming a diamond. Advisor trained on simulated 2016-2019; half of the factories advised to move follow
the advice in t+1 (random), so followers vs non-followers is a fair comparison.

| | Real effect + confounder | No effect + confounder | Real effect, no confounder |
|---|---|---|---|
| Advice accuracy vs planted truth (STAY / MOVE_TO the right shape) | **81.5%** | 75.1% | 78.3% |
| MOVE precision (advised moves that are truly right) | 82.9% | - | 84.3% |
| MOVE recall | 80.8% | - | 70.5% |
| Advised moves with a truly positive gain | 99.7% | 0% | 99.4% |
| False MOVE rate (truth says stay everywhere) | - | **24.9%** | - |
| Realised gain of followers vs non-followers, t+1 | +0.092 (se 0.008) | +0.001 (se 0.012) | +0.100 (se 0.009) |
| t+2 / t+3 | +0.089 / +0.077 | +0.023 / +0.030 | +0.088 / +0.090 |
| Predicted gain (model) vs true gain, followers | 0.171 vs 0.106 | 0.087 vs 0.000 | 0.143 vs 0.112 |
| Followers advised STAY in t+1 | 99.9% | 99.9% | 99.9% |

Reading: when a real effect exists the advice is right about 4 times in 5 and following it delivers a real gain.
With a hidden confounder and no real effect, the advisor still recommends a move to 25% of factories, and it
overstates gains by about 60% when the confounder is present. Synthetic numbers show how the method behaves; they
are not findings about real factories.

## New year: ASI 2024-25 (`advisor-score-year --year 2024`)

Data: MoSPI ASI 2024-25 unit-level CSVs (copied to `data/raw/2024-25/`), 46,859 labelled factories, 42,807 with
Block J output used by the advisor. WPI manufactured products 2024-25 = 142.6 (Economic Survey 2025-26, Table 4.4).
Block C changed to a 14-row layout in 2024-25 (MoSPI Draft ASI Schedule 2024-25): total = row 13 (1+11+12), plant &
machinery = row 4, IT = rows 7+8 (`block_totals_by_year`, `block_rows_by_year` in config); verified on the file
(row 13 = rows 1..10 + 12 for 100% of factories). Frozen shape definitions and all 2016-17..2023-24 data unchanged.

| Measure | Model | R2 | Coverage of 90% range | Mean width | Direction accuracy |
|---|---|---|---|---|---|
| Value added per person | A frozen final model (2 years ahead) | 0.459 | 88.9% | 2.28 | 75.9% |
| | B retrained to 2023-24 (1 year ahead) | 0.465 | 89.2% | 2.29 | 76.1% |
| Output per person | A | 0.678 | 88.8% | 1.97 | 81.6% |
| | B | 0.688 | 89.4% | 1.98 | 81.8% |
| Labour cost share | A | 0.316 | 90.2% | 0.38 | 74.8% |
| | B | 0.344 | 90.2% | 0.38 | 75.0% |
| Surplus proxy per person | A | 0.331 | 89.8% | 1.02 | 64.4% |
| | B | 0.356 | 89.8% | 1.02 | 64.6% |

Advice for 2024-25: MOVE 55.9% (A) / 60.8% (B), 93-96% of moves toward diamond. Shape mix 2024-25: contract-hollow
39.8%, diamond 21.4%, column 20.9%, pyramid 17.9% (contract-hollow continues its rise from 29% in 2016-17).
