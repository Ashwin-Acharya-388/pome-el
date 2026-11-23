# Literature survey: peer-reviewed work behind each step of the method

This project classifies Indian factories (ASI 2016-17 to 2023-24) into four workforce shapes: pyramid, column,
diamond and contract-hollow. A gradient-boosting classifier does the classification. A second model, the advisor,
predicts performance under each shape, recommends STAY or MOVE, and explains its advice with SHAP.

The survey follows the pipeline in order. For each step it lists the peer-reviewed papers that support it and
explains what this project borrows from them and how it differs.

All entries are journal articles or refereed conference papers, except where marked *(book)* or *(chapter)*.
Entries marked ✔ had their bibliographic details checked online (November 2026). Check page numbers for the rest
against the publisher's page before submitting.

---

## 1. Workforce shape: why the layout of a factory's workforce matters

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 1 | Garicano, L. (2000). Hierarchies and the organization of knowledge in production. *Journal of Political Economy*, 108(5), 874–904. | Hierarchies form because problem-solving knowledge is costly. Routine work goes to the base and exceptions go up the hierarchy. | Theory for our shapes. A pyramid has a wide base of routine workers. A diamond has a thicker middle layer of supervisors and support staff. |
| 2 | Caliendo, L., Monte, F., & Rossi-Hansberg, E. (2015). The anatomy of French production hierarchies. *Journal of Political Economy*, 123(4), 809–852. | Measures firm hierarchies as layers from matched employer-employee data. Firms that grow add layers and change the share of workers in each layer. | Closest method to ours. We also measure structure as layer shares, using ASI Block E categories instead of occupation codes. Our cut-offs are relative within each industry (NIC-2), as their layer comparisons are. |
| 3 | Rajan, R. G., & Wulf, J. (2006). The flattening firm. *Review of Economics and Statistics*, 88(4), 759–773. | US firms flattened their hierarchies over time. | Motivates following the shape mix over 2016–2024 (our migration stage). |
| 4 | Garicano, L., & Rossi-Hansberg, E. (2006). Organization and inequality in a knowledge economy. *Quarterly Journal of Economics*, 121(4), 1431–1485. | Cheaper information technology changes the shape of organisations and the wage gaps within them. | Links automation to shape. Supports our automation-stage reporting and the finding that the diamond advantage travels with pay. |

## 2. Automation and the composition of labour

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 5 | Autor, D. H., Levy, F., & Murnane, R. J. (2003). The skill content of recent technological change. *Quarterly Journal of Economics*, 118(4), 1279–1333. | Computers replace routine tasks and complement non-routine tasks. | Explains why higher capital intensity and a higher IT share of assets go with fewer base workers. |
| 6 | Goos, M., Manning, A., & Salomons, A. (2014). Explaining job polarization. *American Economic Review*, 104(8), 2509–2526. | Technology hollows out the middle of the job distribution. | A contrasting prediction to our diamond shape. Our data show which pattern Indian factories follow. |
| 7 | Acemoglu, D., & Restrepo, P. (2020). Robots and jobs: Evidence from US labor markets. *Journal of Political Economy*, 128(6), 2188–2244. | Robots reduce employment and wages in exposed local labour markets. | Background for why automation should change the workforce base. |
| 8 | Acemoglu, D., Lelarge, C., & Restrepo, P. (2020). Competing with robots: Firm-level evidence from France. *AEA Papers and Proceedings*, 110, 383–388. | Firms that adopt robots grow, while their competitors shrink. | The firm-level view we take. Adoption is not random, so our advice is an association, not a causal effect. |
| 9 ✔ | Koch, M., Manuylov, I., & Smolka, M. (2021). Robots and firms. *Economic Journal*, 131(638), 2553–2584. | Spanish manufacturers that were already performing better adopt robots, and robots then raise their productivity. | Supports our selection caveat. Factories that are already diamonds may differ in ways the model cannot see. |

## 3. India: labour regulation, contract labour and capital intensity (ASI-based)

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 10 | Besley, T., & Burgess, R. (2004). Can labor regulation hinder economic performance? Evidence from India. *Quarterly Journal of Economics*, 119(1), 91–134. | States with pro-worker amendments had lower output and employment in registered manufacturing (ASI). | The standard ASI and labour-law reference. State context matters, which is why we use state-grouped cross-validation and state context features. |
| 11 | Ahsan, A., & Pagés, C. (2009). Are all labor regulations equal? Evidence from Indian manufacturing. *Journal of Comparative Economics*, 37(1), 62–75. | Dispute-resolution and employment-protection rules have different effects (ASI). | Same point as #10. |
| 12 ✔ | Adhvaryu, A., Chari, A., & Sharma, S. (2013). Firing costs and flexibility: Evidence from firms' employment responses to shocks in India. *Review of Economics and Statistics*, 95(3), 725–740. | Employment responds less to rainfall shocks where firing is restricted (ASI). | Explains why firms use contract labour to stay flexible. |
| 13 ✔ | Chaurey, R. (2015). Labor regulations and contract labor use: Evidence from Indian firms. *Journal of Development Economics*, 114, 224–232. doi:10.1016/j.jdeveco.2014.12.008 | Firms in states with strict labour rules respond to temporary demand shocks by hiring contract workers (ASI). | Main justification for a separate contract-hollow shape. |
| 14 ✔ | Bertrand, M., Hsieh, C.-T., & Tsivanidis, N. (2025). Contract labor and establishment growth in India. *Econometrica*, 93(4), 1411–1448. doi:10.3982/ECTA20046 | Rising contract labour raised manufacturing TFP by about 7% by reducing misallocation between large and small plants (ASI). | The most important recent reference for us. Contract-hollow is not simply a "bad" shape. This is consistent with our advisor's mixed results for it. |
| 15 ✔ | Saha, B., Sen, K., & Maiti, D. (2013). Trade openness, labour institutions and flexibilisation: Theory and evidence from India. *Labour Economics*, 24, 180–195. doi:10.1016/j.labeco.2013.08.008 | Import competition increases contract labour use, more so in pro-worker states (ASI). | Supports using import and export shares as features. |
| 16 ✔ | Goldar, B., & Aggarwal, S. C. (2012). Informalization of industrial labor in India: Effects of labor market rigidities and import competition. *The Developing Economies*, 50(2), 141–169. | Labour market rigidities and import competition drive informalisation. | Same point as #15. |
| 17 ✔ | Hasan, R., Mitra, D., & Sundaram, A. (2013). The determinants of capital intensity in manufacturing: The role of factor market imperfections. *World Development*, 51, 91–103. doi:10.1016/j.worlddev.2013.05.012 | Strict labour rules push industries toward higher capital intensity. | Why we measure capital per person relative to the NIC-2 × year median rather than as a raw level. |
| 18 ✔ | Amirapu, A., & Gechter, M. (2020). Labor regulations and the cost of corruption: Evidence from the Indian firm size distribution. *Review of Economics and Statistics*, 102(1), 34–48. | Size-threshold rules raise unit labour costs by about 35%. | Factory size (persons engaged) is a key feature. We note its effect may reflect these thresholds. |
| 19 | Hsieh, C.-T., & Klenow, P. J. (2009). Misallocation and manufacturing TFP in China and India. *Quarterly Journal of Economics*, 124(4), 1403–1448. | ASI plant data show large differences in productivity between plants. | The standard use of ASI microdata, including deflation and comparison within industries. |
| 20 | Bloom, N., Eifert, B., Mahajan, A., McKenzie, D., & Roberts, J. (2013). Does management matter? Evidence from India. *Quarterly Journal of Economics*, 128(1), 1–51. | Randomised management changes raised productivity in Indian textile firms. | An unobserved factor (management) that the advisor cannot see. It is listed in the caveats. |

## 4. Wages, skill and the "diamond advantage"

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 21 | Abowd, J. M., Kramarz, F., & Margolis, D. N. (1999). High wage workers and high wage firms. *Econometrica*, 67(2), 251–333. | Pay differences come from both worker quality and firm premia. | Our sensitivity check: adding wage features cuts MOVE advice from 55% to 7%. Much of the diamond gain moves together with pay and skill. |
| 22 | Card, D., Heining, J., & Kline, P. (2013). Workplace heterogeneity and the rise of West German wage inequality. *Quarterly Journal of Economics*, 128(3), 967–1015. | Same point as #21, for Germany. | Same point as #21. |

## 5. Data: repeated cross-section, deflation and leakage

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 23 | Deaton, A. (1985). Panel data from time series of cross-sections. *Journal of Econometrics*, 30(1–2), 109–126. | Repeated cross-sections can be analysed through groups (cohorts or cells). | The ASI factory ID (PSL) is masked, so we cannot follow individual factories. We compare factories within NIC-2 × year cells and treat "movement" between shapes as cell-level, not factory-level. |
| 24 ✔ | Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. doi:10.1016/j.patter.2023.100804 | Data leakage has inflated results in hundreds of published ML papers. When leakage is removed, simple models often do as well. | Basis for our leakage guard (no worker counts or shares as features), the one-time test-year lock, and our refusal to push scores to 80–90% by leaking the label. |
| 25 | Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15. | A formal definition of leakage and ways to avoid it. | Same point as #24. |
| 26 | Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. | Random cross-validation overstates accuracy when data are structured. Split by blocks instead. | Our time split (train 2016-17..2021-22, validate 2022-23, test 2023-24) and state-grouped cross-validation. |

## 6. Models: classifier and evaluation

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 27 | Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30. | Fast gradient-boosted trees. | Our serving classifier and the advisor's regressors. |
| 28 | Mullainathan, S., & Spiess, J. (2017). Machine learning: An applied econometric approach. *Journal of Economic Perspectives*, 31(2), 87–106. | ML is good for prediction (ŷ) but its coefficients should not be read as causal effects (β̂). | Why we present the classifier as "predicting structure from characteristics" and not as causal. |
| 29 | Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management*, 45(4), 427–437. | Compares classification metrics, including macro-averaged F1. | Why macro-F1 (0.466 on test) is the headline score rather than accuracy, since the four shapes are unequal in size. |

## 7. Advisor: counterfactual prediction, overlap and checks

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 30 | Rosenbaum, P. R., & Rubin, D. B. (1983). The central role of the propensity score in observational studies for causal effects. *Biometrika*, 70(1), 41–55. | The conditions under which observational comparisons are valid: unconfoundedness and overlap. | The assumptions our "what if this factory had shape X" predictions rest on. They are stated as caveats. |
| 31 | Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*, 116(10), 4156–4165. | Defines and compares the S-, T- and X-learners. | The advisor's S-learner and T-learner come directly from this paper. |
| 32 | Athey, S., & Imbens, G. (2016). Recursive partitioning for heterogeneous causal effects. *PNAS*, 113(27), 7353–7360. | Estimates how effects differ across units. | Background: our advice is specific to each factory, not one average effect. |
| 33 | Wager, S., & Athey, S. (2018). Estimation and inference of heterogeneous treatment effects using random forests. *JASA*, 113(523), 1228–1242. | Causal forests with valid confidence intervals. | A possible upgrade (see Gaps). |
| 34 | Chernozhukov, V., et al. (2018). Double/debiased machine learning for treatment and structural parameters. *Econometrics Journal*, 21(1), C1–C68. | Debiased causal estimates using ML. | A possible upgrade (see Gaps). |
| 35 | Crump, R. K., Hotz, V. J., Imbens, G. W., & Mitnik, O. A. (2009). Dealing with limited overlap in estimation of average treatment effects. *Biometrika*, 96(1), 187–199. | Comparisons are unreliable without enough comparable units, so trim to the region of overlap. | Our overlap rule: at least 30 comparable factories, searched at L3 → L2 → L1. Shapes without enough comparable factories are never recommended. |
| 36 | Abadie, A., & Imbens, G. W. (2006). Large sample properties of matching estimators for average treatment effects. *Econometrica*, 74(1), 235–267. | Theory of nearest-neighbour matching. | Our matching check: 12 of 12 pairs agree, correlation 0.98. |
| 37 | Stuart, E. A. (2010). Matching methods for causal inference: A review and a look forward. *Statistical Science*, 25(1), 1–21. | Practical guide to matching. | Same point as #36. |
| 38 | Abadie, A., Diamond, A., & Hainmueller, J. (2010). Synthetic control methods for comparative case studies. *JASA*, 105(490), 493–505. | Placebo tests: run the method where no effect should exist. | Our placebo check: shuffle shapes within strata, after which MOVE falls to 0.2%. |

## 8. Uncertainty: conformal and bootstrap intervals

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 39 | Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *JASA*, 113(523), 1094–1111. | Split-conformal prediction intervals with guaranteed coverage. | Our 90% intervals (α = 0.10). Coverage is about 90% on validation and test. |
| 40 | Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *NeurIPS*, 32. | Conformal intervals whose width adapts to each case. | A possible upgrade (see Gaps). |
| 41 | Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer. *(book)* | Foundations of conformal prediction. | Same point as #39. |
| 42 | Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *Annals of Statistics*, 7(1), 1–26. | The bootstrap. | Our gain intervals. |

## 9. Explainability: SHAP

| # | Paper | What it shows | How we use it |
|---|---|---|---|
| 43 | Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*, 30. | SHAP: additive Shapley-value explanations of individual predictions. | The web app's explanations. The contributions add up exactly to each prediction, and a test checks this. |
| 44 | Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67. | TreeExplainer: exact, fast SHAP values for tree models. | The explainer we use on LightGBM, for both the advisor and the classifier. |
| 45 | Kumar, I. E., Venkatasubramanian, S., Scheidegger, C., & Friedler, S. (2020). Problems with Shapley-value-based explanations as feature importance measures. *ICML*, PMLR 119. | SHAP explains the model, not the real world, and can mislead when inputs are correlated. | Why the app says SHAP shows what drives the prediction, not what to change in the factory. |
| 46 | Slack, D., Hilgard, S., Jia, E., Singh, S., & Lakkaraju, H. (2020). Fooling LIME and SHAP: Adversarial attacks on post hoc explanation methods. *AAAI/ACM Conference on AI, Ethics, and Society (AIES)*. | Post-hoc explanations can be manipulated. | Same caution as #45. |

---

## Synthesis: where this project sits

1. **Theory (#1–4) and India evidence (#10–20)** treat workforce structure and contract labour as outcomes of
   technology and regulation. Most India papers use ASI with regression designs to estimate an average effect.
   Few of them **classify whole workforce structures**, and none, as far as we found, gives **factory-level advice**.
2. **Automation papers (#5–9)** mostly measure robots or tasks. We have only ASI, so we use capital per person,
   IT and plant & machinery shares, energy use and investment as proxies. This is weaker than direct robot data.
3. **Methods.** We combine the following, which are usually used separately:
   - leakage-safe temporal ML (#24–29)
   - meta-learner counterfactual prediction (#31)
   - overlap trimming (#35)
   - matching and placebo checks (#36–38)
   - conformal uncertainty (#39)
   - SHAP (#43–44)
4. **Bertrand-Hsieh-Tsivanidis (#14)** is the key paper to engage with. It finds that contract labour raised
   productivity. Our advisor rarely recommends moving *away from* contract-hollow toward pyramid, which is
   consistent with that finding.

## Gaps and limitations the literature points to

- **No panel.** PSL is masked. #23 supports a cross-section design, but we cannot follow a factory that changes
  shape. The advice is "factories like yours with shape X do better", not "if you change, you will do better".
- **Selection and confounding (#9, #20, #30).** Management quality, worker skill and pay are not fully observed.
  The wage sensitivity check (#21–22) shows this matters a lot: MOVE falls from 55% to 7% when wages are added.
- **Possible upgrades** (none were run here, and none would change the frozen shapes or the test-year lock):
  - causal forests (#33) or double/debiased ML (#34) for the shape effect, with confidence intervals
  - conformalized quantile regression (#40) for intervals whose width fits each factory
  - direct robot or IFR exposure measures by NIC, linked to ASI
- **SHAP limits (#45–46).** Explanations describe the model and are not advice on what to change.

## Indian robot-exposure papers to check before citing

The search found no peer-reviewed plant-level ASI study of robots. One possible lead: "The impact of new technology on
employment in India's manufacturing industry: Examining the diffusion of multi-purpose industrial robots", *Indian
Journal of Labour Economics*, 68(2), 2025, doi:10.1007/s41027-024-00525-1. Only its title and DOI were confirmed;
read it before citing. Mani (2018), "Robot apocalypse: Does it matter for India's manufacturing industry?", is a
working paper, not peer-reviewed.
