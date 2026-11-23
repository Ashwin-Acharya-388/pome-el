# Final Project Plan: Classifying Indian Factories as Pyramid, Column, Diamond or Contract-Hollow as Automation Rises

**Course:** Principles of Management and Economics (HS251TA), Experiential Learning
**Single dataset:** Annual Survey of Industries (ASI), Government of India, **2016-17 to 2023-24** (factories only)
**Duration:** 8 weeks | **Team:** 3 members (confirm with the faculty)
**Deliverables:** Journal-style paper + working classifier + simple decision tool with charts + QA round

---

## 0. The Project at a Glance

| Item | Decision |
|---|---|
| Question | Given a factory's size, output, capital investment and other traits, which workforce shape does it have, and how does the shape change as automation rises? |
| Data | ASI unit-level files, 8 survey years (about 543,000 factory records) |
| What we predict | One of four shapes: Pyramid, Column, Diamond, Contract-Hollow (defined by rules written before modelling) |
| Main model | Gradient boosting, with multinomial logistic regression as the explainable baseline and SHAP for explanations |
| Output | Shape-migration charts, model results, a peer benchmark and a what-if tool |
| Pitch angle | Management and economics first (structure, span of control, capital-labour substitution); the model is the engine |

---

## 1. The Idea in Simple Words

Every factory has a workforce shape. Some have a huge base of production workers and very few supervisors (a **pyramid**). Others rely on a thick middle of supervisors, technicians and support staff (a **diamond**).

When a factory invests in machines, automation and increasingly AI-enabled systems, it usually needs fewer entry-level production workers and more skilled and supervisory people. So its shape should drift from pyramid toward diamond.

**What we build:** a model that looks at a factory's size, production, capital investment and other characteristics and **classifies which workforce shape it has**, then shows how that picture shifts as capital investment rises. We also show which shape performs best among factories like it.

**How we treat "AI and automation":** the ASI has no direct AI question. We count a factory as *automating* when its **capital investment rises** and/or its **entry-level (production) workforce share falls**. This is a proxy, and the paper says so openly.

---

## 2. Why This Matters (The Good Cause)

- India wants manufacturing to create jobs for a large, young, mostly low-skilled workforce. If automation quietly thins the entry-level base, firms and policymakers need to see it coming.
- An ICRIER study using ASI data found that as capital intensity grew, the share of skilled labour (supervisory and managerial staff) in the wage bill rose from 26.1% to 35.8%, while the share of production workers fell from 57.6% to 48.8%. That is the pyramid-to-diamond drift in numbers. We extend it into a **factory-level classifier and decision tool**.
- Research on India's auto-component industry found that workers whose jobs were taken over by robots were often moved into inspection, maintenance and supervision, which also thickens the middle.
- The same worry is now raised for AI in IT services (ICRIER 2026 survey: slower entry-level hiring, steadier mid and senior hiring). Factories face the older, larger version: automation.
- A firm owner or policymaker needs a practical answer to: *"Given my size, output and machines, what structure fits, and what risks come with it?"*

---

## 3. Research Questions and Hypotheses

1. **RQ1:** How has the share of factories in each workforce shape changed between 2016-17 and 2023-24?
2. **RQ2:** Can a model predict a factory's shape from its size, production, capital and other characteristics?
3. **RQ3:** Which factors matter most, and does higher capital investment move factories toward diamond?
4. **RQ4:** Among similar factories, which shape gives the best productivity and cost results?

**Hypotheses:**
- H1: Factories with higher capital per worker and higher recent investment are more likely to be diamond than pyramid.
- H2: Larger factories are more likely to have a thicker supervisory layer.
- H3: A high share of contract workers goes with weaker investment and training (the contract-hollow shape).
- H4: The share of pyramid factories falls over the window, especially in capital-intensive industries.

---

## 4. Theory Behind It (Management + Economics)

| Idea | Simple explanation | Source |
|---|---|---|
| Span of control and chain of command | How many workers one supervisor oversees, and how many layers sit between top and bottom | Course syllabus (topics 5 to 10) |
| Knowledge-based hierarchies | Workers handle routine problems; supervisors and specialists handle exceptions. When technology changes what workers can handle, the best structure changes | Garicano (2000), *Journal of Political Economy* |
| Displacement and reinstatement | Automation takes tasks from labour, but new tasks (maintenance, supervision, quality) bring labour back | Acemoglu & Restrepo (2019), *Journal of Economic Perspectives* |
| Capital-labour substitution | As machines get relatively cheaper, firms use more capital per worker | Standard economics; shown for Indian manufacturing in the ICRIER/ASI study |
| Mechanistic vs organic structure | Pyramids resemble rigid, rule-bound structures; diamonds resemble more skilled, flexible ones | Course syllabus (topic 7) |
| Contract (flexible) labour | Workers hired through a third-party contractor rather than directly by the factory | ASI definition |

---

## 5. The Dataset: ASI 2016-17 to 2023-24

### 5.1 What it is and how to get it
- The ASI is the Government of India's main survey of registered manufacturing. The unit is the **factory**.
- Coverage: factories registered under the Factories Act (10 or more workers with power, 20 or more without power), plus units with 100 or more employees registered under certain other acts.
- Unit-level files are on the MoSPI microdata portal after a **free registration**, one catalogue entry per year.
- Values are collected for each factory's accounting year ending within the financial year.

### 5.2 The eight years (verified counts)

| Year | Portal catalogue no. | Factory records (Block A) | Employment rows (Block E) |
|---|---|---|---|
| 2016-17 | 145 | 68,105 | 515,786 |
| 2017-18 | 149 | 66,688 | 506,313 |
| 2018-19 | 150 | 67,356 | 501,615 |
| 2019-20 | 277 (also listed as 158) | 66,853 | 504,783 |
| 2020-21 | 275 (alternate version 260, "2020-21N") | 68,009 | 513,981 |
| 2021-22 | 188 | 68,548 | 521,127 |
| 2022-23 | 205 | 68,462 | 528,983 |
| 2023-24 | 256 | 68,641 | 596,862 |
| **Total** | | **542,662** | **about 4.19 million** |

Open each year's page at `microdata.gov.in/NADA/index.php/catalog/<number>`. Select data files **by block letter and year**, never by position, because the order of files in the portal changes between years (for example, Block A is the first file in 2023-24 but the ninth in 2016-17).

### 5.3 The blocks we use (all joined on the dispatch serial number plus year)

| Block | What it holds | Our use |
|---|---|---|
| A: Identification | Industry code (NIC 2008), state, district, rural/urban, census or sample scheme, number of units, status of unit, **bonus, provident fund and welfare costs**, working days, total cost of production, export share, **weighting multiplier** | Industry, location, filters, weights, labour cost |
| B: Owner details | Type of organisation, ISO certification, year of initial production, months of operation, foreign share capital, R&D unit, and from 2020-21 on, a formal-training question | Age, ownership, technology and skills signals |
| C: Fixed assets | By asset type: gross value opening, actual addition during the year, deductions, closing, depreciation, net value | Capital intensity and **capital investment** |
| E: Employment and labour cost | One row per staff category: mandays worked, average persons worked, mandays paid, wages and salaries | **Workforce layers** |
| F, G, H, I, J | Other expenses, other receipts, indigenous inputs, imported inputs, products and by-products | Output scale, imported input share, product count |

### 5.4 The staff categories (and the key trap)
The employment block has one row per staff category. **The numbering changes in 2023-24**, so categories must be recoded before any merging.

| Standard category | Item number 2016-17 to 2022-23 (9-item layout) | Item number 2023-24 (10-item layout) |
|---|---|---|
| Male workers, directly employed | 1 | 1 |
| Female workers, directly employed | 2 | 2 |
| Transgender workers, directly employed | not collected | 3 (new) |
| Direct workers subtotal | 3 | 4 |
| Workers employed through contractors | 4 | 5 |
| Total workers | 5 | 6 |
| Supervisory and managerial staff | 6 | 7 |
| Other employees | 7 | 8 |
| Unpaid family members, proprietors, co-op members | 8 | 9 |
| Total employees | 9 | 10 (presumed; confirm in the schedule) |

Evidence of the change: Block E rows per factory stay at about 7.5 to 7.7 from 2016-17 to 2022-23, then jump to about 8.7 in 2023-24. A plain rename would put contract workers into the wrong layer and corrupt every shape label. Recompute subtotals from the underlying rows instead of trusting the derived "subtotal" and "total" rows.

In 2016-17, each staff category appears for only about 57,000 of 68,105 factories, so a **missing row means zero** staff in that category.

### 5.5 Making the eight years consistent

**Column names.** Names change in style across years:
- 2016-17: descriptive names (for example `dsl`, `psl`, `state_cd`, `mult`).
- 2017-18, 2019-20, 2021-22, 2022-23, 2023-24: short lowercase codes (`a1`, `a2`, `a7`, `mult`).
- 2018-19: the same codes in uppercase.
- 2020-21: names not yet verified.

A rename table (**asi_column_crosswalk_2016-17_to_2023-24.csv**) maps every year's name to one standard name. Cells marked CHECK are verified against the data dictionary during week 1. A second table (**asi_staff_category_crosswalk.csv**) recodes the staff categories.

**Scaling.** Almost nothing needs rescaling:
- All money values are in rupees across years.
- The multiplier is documented as 9999.99999999 up to 2021-22 and 99999.99999999 in 2022-23 and 2023-24. Both have 8 decimal places and only the integer width differs. After download, confirm the values are ordinary decimals.
- Values are nominal. Using ratios and within-year rankings (capital per worker, investment rate) avoids needing a price deflator. Any absolute rupee figure used in a model is logged and paired with year effects.

**Other differences to handle:**
- The formal-training question exists only from about 2020-21 (Block B has 12 variables up to 2019-20, then 13). Use it only in a sensitivity run, not in the main model.
- State code lists can change over time; check the code list for each year.
- The 2020-21 survey has two catalogue versions; use the main one and document the choice. It is also the COVID year, so results are run with and without it.

### 5.6 Identifiers: no factory panel
- The dispatch serial number (DSL) is unique only within a year; the same factory can get a different number in another year.
- The permanent serial number (PSL) is masked as 99999 in the 2012-13 and 2014-15 files and filled with 9s in 2009-10. In 2016-17 to 2023-24 it is stored as text and the portal does not display its values, so it is probably masked too. It is also unique only within state × industry × sector.
- MoSPI states that unit-wise data is anonymised under the Collection of Statistics Act 2008.

**Therefore:** we cannot follow a single factory across years. Each factory-year is treated as its own record (a repeated cross-section). Change over time is studied with **cohort averages** (industry × state × size band by year), not with individual factory change variables. "Investment rate" still works inside one year because Block C carries both opening value and actual additions. Week 1 includes a check: count distinct PSL values per year. One value means masked.

### 5.7 Cleaning rules and expected size
1. **Keep active factories.** In 2023-24, 57,274 of 68,641 records (83.4%) are "open"; the rest are closed, deleted, non-responding or without staff and production.
2. **Prefer single-unit returns.** About 89% to 92% of records cover one factory (88.9% in 2022-23, 91.5% in 2018-19); the rest are joint returns covering several units. Keep single-unit returns, or include the unit count as a control.
3. **Reshape Block E** from one row per staff category to one row per factory, using the recode table, with missing rows set to zero.
4. **Total Blocks C, F, G, H, I and J** across their rows per factory.
5. **Treat extreme values.** Values are very skewed (2023-24 wages reach about Rs 4.7 × 10^10; persons worked reach 66,703). Use logs and cap extremes within each industry.
6. **Keep the multiplier** for population-level statistics.

**Expected size.**
- Raw: 542,662 factory-year records.
- After keeping open factories (if about 83% in every year, which is verified only for 2023-24): roughly **450,000**.
- After also keeping single-unit returns: roughly **400,000 to 415,000**. These are estimates; the exact count comes after filtering.
- This is large enough for gradient boosting and, if required, a neural network.

### 5.8 Honest limits of this dataset
- ASI has **no age or experience data**. "Entry-level" means the **base layer**: production workers (direct plus contract).
- ASI has **no AI question**, and the window ends in 2023-24, so it captures automation and mechanisation, not AI use itself.
- It covers **registered factories only**.
- It describes **associations**, not proof that automation causes structure change.
- Staff categories are workers, supervisory and managerial staff and other employees, so shapes rest on three layers plus the contract split.

---

## 6. Building the Four Workforce Shapes (the Target)

### 6.1 The layers (from Block E, after recoding)
- **Base:** production workers = direct workers (male + female + transgender) plus contract workers
- **Middle:** supervisory and managerial staff
- **Support:** other employees (administrative, clerical, store, sales)
- Unpaid family members and proprietors are kept out of the shares.

Head counts use "average number of persons worked" for each category.

### 6.2 The numbers that describe shape
- **Base share:** production workers ÷ (production workers + supervisory/managerial + other employees)
- **Contract share:** contract workers ÷ all production workers
- **Span of control:** production workers per supervisory/managerial person (reported, not used for labels when supervisory staff is zero)
- **Non-production share:** (supervisory + other) ÷ all employees

### 6.3 The four shapes

| Shape | Plain description | Rule (in words) |
|---|---|---|
| **Contract-hollow** | A base mostly of contract workers, with a thin permanent core | Contract share is high for its industry |
| **Pyramid** | Wide permanent base, thin supervisory layer | Not contract-hollow, and base share is high for its industry |
| **Column (flat)** | Balanced layers | Not contract-hollow, and base share is in the middle range |
| **Diamond** | Thick supervisory, technical and support middle, smaller base | Not contract-hollow, and base share is low for its industry |

*An illustration (made up): a plant with 900 production workers (400 contract), 40 supervisors and managers and 60 other staff has a 90% base share and a 44% contract share, so it would likely be contract-hollow.*

### 6.4 The key design rule: freeze the cut-offs
"High" and "low" are set **within each industry** (2-digit NIC), using a **base period of 2016-17 to 2018-19 pooled** (the first three years, before COVID), then **frozen** and applied to every later year. If cut-offs were recalculated each year, the whole economy could drift toward diamond without any factory being labelled differently.
- Cut-offs: the bottom third and top third of the base-period base share, and the top third of the base-period contract share.
- Industries with too few factories in the base period are merged into broader groups. The merge rule is written down first.
- The base period, cut-offs and merge rule are fixed **before** any result is viewed.

### 6.5 Check that the shapes are real
- Run a simple clustering on the layer shares and see whether natural groups resemble the four shapes.
- Repeat the results with quartile cut-offs and see whether conclusions hold.

---

## 7. The Automation Signal (Our AI and Automation Proxy)

Using your definition, a factory shows automation when **capital investment rises** and/or its **entry-level base shrinks**.

| Signal | Built from | Meaning |
|---|---|---|
| Capital intensity | Gross fixed assets per person engaged; plant and machinery per worker | More machines per worker |
| Investment rate | Actual addition during the year ÷ opening gross value (Block C) | Fresh capital investment |
| Depreciation rate | Depreciation provided ÷ opening gross value | How fast machinery is being used and replaced |
| Labour cost share | (Wages + bonus + provident fund + welfare) ÷ total cost of production | Labour matters less in production |
| Base thinning | Base share compared with the industry's base-period norm | Fewer entry-level workers than before |
| Technology flags | R&D unit, ISO certification | Technology readiness |

**Automation stage (for reporting):** points for high capital intensity, a high investment rate, and a base share below the industry's base-period norm. Stage 0 to 3 describes how automated a factory looks.

**Important rule to avoid circular reasoning:** base thinning helps define the *shapes* (the target) and the *stage* (for storytelling), so it is **not** fed into the model as an input. The model only sees capital-side and other firm characteristics.

---

## 8. Model Inputs (Features) and What We Exclude

**Used as inputs:**
- **Size:** persons engaged (log), mandays, gross fixed assets (log), months of operation, working days
- **Production:** total cost of production, total output (from Blocks J and G), number of products, export share, imported input share
- **Capital and automation:** capital intensity, plant and machinery per worker, investment rate, depreciation rate, labour cost share, average wage per person engaged
- **Technology and skills:** R&D unit, ISO certification; R&D expenditure (Block F) if present in all years; formal training only in a sensitivity run (2020-21 onward)
- **Ownership and age:** type of organisation, foreign share capital, factory age (from year of initial production)
- **Context:** industry (2-digit and 3-digit NIC), state, rural/urban, census or sample scheme, number of units, year

**Excluded (they define the target):** counts and shares of workers, contract workers, supervisory staff and other employees; wages by staff category; span of control.

**Leakage checks:** run the model with and without the wage-based features, since wages mix in the layers indirectly. Do not use the corporate identification number as a feature.

**Weights:** train on all factories unweighted. Use the ASI multiplier when reporting population-level shares by shape.

---

## 9. Which Model to Use, and Why

### 9.1 The candidates

| Model | What it does in simple words | Strengths | Weaknesses |
|---|---|---|---|
| **Baseline rule** | Predict the most common shape every time | A floor to beat | Useless alone |
| **Multinomial logistic regression** | An economist's classic: how each factor shifts the odds of each shape | Easy to explain; reads like economics | Assumes smooth, linear effects |
| **Decision tree (shallow)** | A flow chart of yes/no questions | Readable "rulebook" | Not the most accurate |
| **Random forest** | Many trees voting | Robust, little tuning | Harder to explain |
| **Gradient boosting** (LightGBM, XGBoost or CatBoost) | Trees built one after another, each fixing the last one's mistakes | Usually most accurate on table data; handles skewed numbers, missing values and interactions (for example size × capital) | Needs explanation tools |
| **Neural network or transformer** | Layers of learned features | Can work with lots of data | Rarely beats boosted trees on tables; hard to explain |

### 9.2 Our choice
- **Main predictive model: gradient boosting.** The data is a large table with mixed numbers and categories, skewed values, thresholds and interactions. This is where boosted trees do best, and we have roughly 400,000 rows.
- **Explanatory partner: multinomial logistic regression.** It gives the economic story and a transparent baseline.
- **Rulebook: a shallow decision tree** for simple "if-then" statements in the presentation.
- **Explanation method: SHAP** (how much each factor pushes toward each shape) plus partial-dependence charts.

### 9.3 Why not a transformer or CNN
ASI is tabular survey data. CNNs suit images and grids; transformers suit text and long sequences. Neither adds accuracy here and both make the "why" harder to explain, which matters because the pitch is management and economics. If the faculty requires deep learning, add a small neural network or tabular transformer as an **appendix experiment** compared against the boosted model.

### 9.4 How we compare models fairly
- **Splits (fixed before modelling):**
  - Train on 2016-17 to 2021-22.
  - Validate on 2022-23.
  - Final test on 2023-24, touched once. This also tests the staff-category recode, since 2023-24 has the new layout.
  - Inside training, use cross-validation that keeps whole **states** together to test generalisation to unseen groups.
- **Metrics:** macro-F1 and per-shape recall (not plain accuracy), a confusion matrix, and probability quality (log-loss and calibration).
- **Imbalance:** because cut-offs are frozen, later years have fewer pyramids and more diamonds. Use class weights and report per-shape results.
- **Ablation:** compare "capital and automation features only" against "all features" to show how much automation alone explains.
- **Selection rule:** choose the simplest model whose score is close to the best.

---

## 10. From Classifier to "Which Structure Should I Choose?"

The classifier says what structure a factory like this *tends to have*. To advise what is *best*, we add an economics layer.

1. **Peer groups:** same industry, similar size band, similar capital-intensity band (merge bands when a group has fewer than about 30 factories).
2. **Performance by shape within each peer group:** output per person engaged, labour cost share of output, average wage. If time allows, add net value added per person, computed by the ASI's own definitions (follow the concepts document and the tabulation programme that come with each year's files).
3. **Recommendation:** the shape with the best productivity and cost within the peer group, shown with the number of factories behind it.
4. **What-if slider:** raise a factory's capital intensity or investment rate and watch the predicted shape probabilities change.

This is an association, not a guarantee. The tool says "factories like yours that look like X do better", not "X causes better results".

---

## 11. Final Outputs (What the Professor Sees)

1. **Shape-migration chart:** share of factories in each shape by year, population-weighted, so the drift toward diamond is visible.
2. **Automation stage vs shape chart** showing the link between capital investment and structure.
3. **Model comparison table and confusion matrix.**
4. **Factor importance (SHAP) and effect curves** showing which factors move factories toward diamond.
5. **Peer benchmark heat-map:** best-performing shape by industry and size band.
6. **Interactive tool:** enter a factory profile, get predicted shape probabilities, the peer benchmark and the automation what-if slider.
7. **Journal-style paper** (and optionally a book chapter) in the chosen journal's format.

The pitch opens with the problem (automation is changing factory structure and firms lack a guide), shows the real ASI evidence, then presents the classifier and tool as our contribution. Keep the model explanation to one slide.

---

## 12. Risks of Each Management Structure (Factory Context)

| Shape | Benefits | Risks | Fits when |
|---|---|---|---|
| **Pyramid** | Large workforce for labour-intensive output; clear chain of command; wide supervision is cheap | Most exposed to automation; supervisors overloaded; low skill upgrading; layoffs when machines arrive | Low automation, high-volume, labour-intensive work |
| **Column (flat)** | Balanced, easy coordination; flexible shifting of work | No strong specialism; limited career ladder; can be stuck between models | Mid-sized plants in transition |
| **Diamond** | Skilled technical and supervisory depth; handles machines, maintenance and quality; higher productivity | Higher wage bill; reliance on a few skilled people; training and hiring pipeline; large capital outlay first | Higher automation, complex products |
| **Contract-hollow** | Cost flexibility; easy to scale up or down | Weak commitment and training; quality and safety risks; knowledge lost when contracts end; compliance exposure | Seasonal or volatile demand (only with care) |

**Risks that apply to every shape:** demand shocks, skill shortages for new technology, over-investment in capital that sits unused, and policy or labour-law changes.

---

## 13. Validation and Limits

- **Sanity check against past research:** our model should show that higher capital intensity goes with a larger skilled/supervisory share, as the ICRIER ASI study found.
- **Label check:** results should not collapse when cut-offs change (Section 6.5).
- **Honest accuracy meaning:** because the shapes are defined by rules we wrote, accuracy tells us **how well factory characteristics predict structure**, not how well we match an official "true" label. The paper says this directly.
- **COVID and schema changes:** run robustness checks without 2020-21, and compare 2022-23 against 2023-24 to confirm the recode.
- **Not causal:** capital investment and structure move together, but we do not prove one causes the other.
- **Not AI-specific:** the signal captures mechanisation and automation broadly. AI is framed as a scenario that raises effective capital intensity and lowers the need for a large entry-level base.
- **No factory panel:** change over time comes from cohort averages, not individual factories.

---

## 14. Timeline (8 Weeks, 3 People)

| Weeks | Work | Lead |
|---|---|---|
| 1 | Register on the portal; download all eight years; run the Week-1 checklist (Section 17); finalise layer definitions, base period, cut-offs and merge rule; start the literature review | Person 2 (data), Person 1 (theory) |
| 2 | Apply the rename and recode tables; reshape Block E; merge blocks; first cleaned table; literature review draft | Person 2, Person 1 |
| 3 to 4 | Build layers, shapes and automation stage; shape-migration charts and descriptive findings; clustering check | Person 2 |
| 5 to 6 | Build features; train and compare models; evaluation; sensitivity and ablation checks | Person 3 |
| 7 | SHAP and effect curves; peer benchmark; what-if tool; visuals; draft results | Person 3, Person 1 |
| 8 | Finish the paper in the journal template; QA rehearsal (each person presents another's section); final checks | All |

**Role split:**
- **Person 1: Theory and literature.** Literature survey, theory framing, problem statement, risk discussion.
- **Person 2: Data and analysis.** Download, harmonise, clean, build shapes, descriptive findings, validation.
- **Person 3: Modelling and tool.** Features, models, evaluation, explanation, what-if tool, visuals.

Everyone must understand every part, because the QA round tests each member on the whole paper.

---

## 15. Marking Rubric Fit (40 Marks)

| Rubric item | Marks | How we meet it |
|---|---|---|
| Literature survey | 10 | Sections 2 and 4: hierarchy theory, task economics, the ASI automation study, automation in Indian industry |
| Model development | 10 | Sections 6 to 10: shape taxonomy, boosted classifier with explanation and peer benchmark |
| Novelty and modelling | 10 | Frozen-cut-off shape taxonomy built from ASI + automation proxy + peer-based advice tool. We found precedent for ASI wage-share shifts but no ASI study that classifies factories into these shapes (confirm with one more literature search before claiming it) |
| QA round | 10 | Rotation practice in Week 8 |
| Publication | Optional | Faculty submits; pick from the faculty list (for example Cogent Business & Management, Cogent Economics & Finance, IEEE Transactions on Technology and Society); verify indexing on the Clarivate Master Journal List and use the journal's template |

---

## 16. Ethics and Safety

- Only public, anonymised government data is used. No individual workers or named factories are studied, and we do not try to re-identify any factory.
- Results are scenarios and associations, not guarantees or investment advice.

---

## 17. Week-1 Checklist (Do Before Any Modelling)

1. Register on the MoSPI microdata portal and download all eight years' ten files each.
2. Count the distinct PSL values in each year. If there is one value, it is masked and there is no panel.
3. Print every file's variable list and complete the CHECK cells in the rename table (Block E and C names for several years, and all of 2020-21).
4. Open the 2023-24 schedule and confirm the 10th employment item and the exact labels of items 1 to 9. Confirm the 2016-17 to 2022-23 item labels against each year's schedule.
5. Check that the multiplier values are decimals in every year.
6. Check the state code list for each year.
7. Check the asset type codes in Block C (the older panel documentation lists 3 as plant and machinery and 5 as computers and software; verify for 2016-17 to 2023-24).
8. Decide which 2020-21 version to use and write it down.
9. Confirm whether R&D expenditure (Block F) exists in all eight years.
10. Write down the base period, cut-offs and industry merge rule, and freeze them.
11. Confirm with the faculty that a rule-based target is acceptable.
12. Verify the numbers quoted from the ICRIER study (including its time period) against the paper.

---

## 18. Project Workspace Layout (No Code, Just Organisation)

- **Raw data:** one folder per year with the ten downloaded files, never edited.
- **Reference files:** the two crosswalk tables, the schedules and the concepts documents for each year.
- **Cleaned data:** one table with one row per factory-year, plus a log of every filter and its row count.
- **Definitions note:** a one-page frozen record of the layers, shapes, base period, cut-offs and the split of years.
- **Results:** model outputs, charts and the peer benchmark tables.
- **Paper and slides:** the manuscript in the journal template and the pitch deck.

---

## 19. Sources

**Data (ASI on the MoSPI microdata portal)**
- 2016-17: https://microdata.gov.in/NADA/index.php/catalog/145
- 2017-18: https://microdata.gov.in/NADA/index.php/catalog/149
- 2018-19: https://microdata.gov.in/NADA/index.php/catalog/150
- 2019-20: https://microdata.gov.in/NADA/index.php/catalog/277
- 2020-21: https://microdata.gov.in/NADA/index.php/catalog/275
- 2021-22: https://microdata.gov.in/NADA/index.php/catalog/188
- 2022-23: https://microdata.gov.in/NADA/index.php/catalog/205
- 2023-24: https://microdata.gov.in/NADA/index.php/catalog/256
- 2023-24 schedule (employment block layout): https://microdata.gov.in/nada/index.php/catalog/256/download/3923
- 2023-24 record layout: https://microdata.gov.in/nada/index.php/catalog/256/download/3928
- ASI concepts and definitions: https://microdata.gov.in/nada/index.php/catalog/256/download/3927
- ASI metadata (coverage, confidentiality): https://www.Mospi.gov.in/sites/default/files/Compliance_of_Metadata_of_Annual_Survey_of_Industries_(ASI).pdf
- Older identifier evidence: 2012-13 PSL https://microdata.gov.in/nada/index.php/catalog/25/variable/F1/V4?name=PSL ; 2014-15 PSL https://microdata.gov.in/NADA/index.php/catalog/2/variable/F1/V4?name=PSL ; DSL definition https://microdata.gov.in/nada/index.php/catalog/23/variable/V3

**Research**
- ICRIER, Technology, Jobs and Inequality: Evidence from India's Manufacturing Sector: https://icrier.org/publications/technology-jobs-and-inequality-evidence-from-indias-manufacturing-sector/
- CSEP, Wheels of Change: Automation in India's Automotive Sector: https://csep.org/discussion-note/wheels-of-change-automation-in-indias-automotive-sector/
- Garicano (2000), Hierarchies and the Organization of Knowledge in Production: https://researchonline.lse.ac.uk/id/eprint/25582
- Acemoglu & Restrepo (2019), Automation and New Tasks: https://www.aeaweb.org/doi/10.1257/jep.33.2.3
- ICRIER (2026), AI and Jobs: This Time Is No Different (IT context): https://www.icrier.org/pdf/AI-and-Jobs.pdf
