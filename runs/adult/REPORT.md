# Adult / Census Income — Final Run Report

**Run directory**: `runs/adult/`  
**Dataset**: Adult / Census Income (OpenML 1590, 48,842 raw rows)  
**Target**: `class == ">50K"` (binary classification)

---

## 1. Summary

- **Business question** (`contract.json`): Given US Census demographic and employment attributes (age, workclass, education, marital status, occupation, relationship, hours worked per week, capital gains/losses, and native country), estimate the probability that an individual's annual income exceeds $50K (`class == ">50K"`) to support income-tier ranking and targeted outreach.
- **Final selected & frozen model** (`selection.json`, `frozen.json`): `hist_gb` (`HistGradientBoostingClassifier`, tuned hyperparameters: `learning_rate=0.1`, `max_leaf_nodes=31`, `l2_regularization=1.0`), with decision threshold `0.40` selected on out-of-fold (OOF) training predictions to maximize `f1`.
- **Primary metric (`roc_auc`)** (`holdout_report.json`, `cv_results.json`):
  - **Holdout (`hist_gb`)**: **0.9258** (95% bootstrap CI **[0.9204, 0.9311]**)
  - **Nested CV (`hist_gb`, 5 outer folds)**: **0.9291 ± 0.0017** (holdout − CV gap: **−0.0033**, ~1.90 CV std; within 2 std and CV mean lies inside the holdout 95% CI, consistent with sampling noise)
  - **Holdout baseline (`dummy_most_frequent`)**: **0.5000** (margin: **+0.4258** ROC-AUC)
- **Verdict**: **GO (with scope/fairness caveats)** — `hist_gb` passes all 25/25 reward-hacking audit checks and all three critic gates (`go`), strongly outperforming both the dummy baseline and regularized logistic regression on predictive ranking, but reflects predictive associations on 1994 US Census data (not causality) and is not deployment-ready without subgroup fairness auditing and modern-data validation.

---

## 2. Data & Split

All counts below are from `split.json` (and `eda/eda_notes.md` for training positive count). Note that `contract.json` rationale quoted pre-deduplication approximations (`~39,074` train / `~9,768` holdout); the exact post-deduplication split counts are reported here (`critic/data.json`).

| Item | Value | Source |
|---|---:|---|
| Raw rows | 48,842 | `split.json` |
| Exact duplicates removed before split | 52 | `split.json` |
| Deduplicated rows | 48,790 | `split.json` |
| Split method | Stratified 80/20 (`test_size=0.2`, `seed=42`) | `split.json` |
| Training split rows | 39,032 | `split.json` |
| Holdout split rows | 9,758 | `split.json` |
| Training positive rate (`>50K`) | 0.239419 (23.94%; 9,345 / 39,032) | `split.json`, `eda/eda_notes.md` |
| Holdout positive rate (`>50K`) | 0.239393 (23.94%; 2,336 / 9,758) | `split.json`, `holdout_report.json` |
| Exact train/holdout full-row overlap | 0 | `audit.json` |
| Holdout rows with identical feature vectors in train | 2 | `split.json` |

*Disclosure (`critic/data.json`)*: Two holdout rows share identical feature vectors with training rows (they are not exact duplicates, so their target labels may differ). On 9,758 holdout rows this represents a negligible potential optimistic bias.

---

## 3. Leakage Audit

The automated leakage probe ran strictly on the training split (`leakage_report.json`, thresholds: `auc_high=0.9`, `auc_medium=0.8`, `segment_purity=0.995`, `segment_min_support=0.03`). **Zero high-severity** and **zero medium-severity** flags were raised; all 14 raw features were rated `low` severity.

| Column | Severity | Single-Feature AUC | Missingness AUC | Unique Ratio | Decision | Reason |
|---|---|---:|---:|---:|---|---|
| `fnlwgt` | low | 0.5182 | 0.5000 | 0.6324 | **drop** | Post-collection Census sampling weight not known from the individual's questionnaire at prediction time (`leakage_decision.json`). *(Note: `critic/model.json` observes this timing argument is conservative since `fnlwgt` has $r=-0.0057$ with the target; dropping it is harmless/safe.)* |
| `relationship` | low | 0.7803 | 0.5000 | 0.0002 | keep | Legitimate questionnaire attribute; highest single-feature AUC, below 0.80 threshold. |
| `marital-status` | low | 0.7703 | 0.5000 | 0.0002 | keep | Legitimate questionnaire attribute; below 0.80 threshold. |
| `occupation` | low | 0.7269 | 0.5229 | 0.0004 | keep | Legitimate employment attribute; informative missingness handled in pipeline. |
| `education-num` | low | 0.7109 | 0.5000 | 0.0004 | keep | Legitimate demographic attribute. |
| `education` | low | 0.7107 | 0.5000 | 0.0004 | keep (dropped in FE) | Not leakage; later dropped in `features.py` because it is an exact 1-to-1 bijection with `education-num`. |
| `age` | low | 0.6989 | 0.5000 | 0.0019 | keep | Legitimate demographic attribute. |
| `hours-per-week` | low | 0.6744 | 0.5000 | 0.0024 | keep | Legitimate employment attribute. |
| `sex` | low | 0.6172 | 0.5000 | 0.0001 | keep | Sensitive attribute (not leakage); retained per benchmark scope without interactions (`eda/eda_notes.md`). |
| `capital-gain` | low | 0.6047 | 0.5000 | 0.0031 | keep (transformed) | Legitimate financial attribute; replaced by `log1p` and binary indicators in `feature_spec.json`. |
| `workclass` | low | 0.5829 | 0.5228 | 0.0002 | keep | Legitimate employment attribute; informative missingness handled in pipeline. |
| `capital-loss` | low | 0.5457 | 0.5000 | 0.0025 | keep (transformed) | Legitimate financial attribute; replaced by `log1p` and binary indicator in `feature_spec.json`. |
| `race` | low | 0.5368 | 0.5000 | 0.0001 | keep | Sensitive attribute (not leakage); retained per benchmark scope without interactions (`eda/eda_notes.md`). |
| `native-country` | low | 0.5230 | 0.5005 | 0.0011 | keep | High-cardinality demographic attribute; rare levels pooled in pipeline. |

*Source*: `leakage_report.json`, `leakage_decision.json`.

---

## 4. EDA Highlights

All exploratory statistics and plots were computed strictly on the training split ($n=39{,}032$, `eda/eda_notes.md`):

1. **Co-occurring informative missingness** ([`eda/missingness.png`](eda/missingness.png)): Only 3 of 14 columns have missing values — `workclass` (5.72%, $n=2{,}233$), `occupation` (5.74%, $n=2{,}241$), and `native-country` (1.73%, $n=674$). Missing `workclass` and `occupation` overlap on 99.6% of missing rows (the remaining 8 rows have `workclass == "Never-worked"`), and their `>50K` rate drops to **9.45%** / **9.42%** when missing versus **24.82%** / **24.83%** when present. This motivated the shared `employment_info_missing` flag and explicit `"Missing"` categorical imputation inside the pipeline.
2. **Non-linear age and work-schedule effects** ([`eda/numeric_by_target.png`](eda/numeric_by_target.png)): `age` ($r = +0.231$) follows an inverted-U target rate — 1.95% ($\le 25$), 18.52% (26–35), 34.71% (36–45), peaking at **39.13%** (46–55), then falling to 31.18% (56–65) and 20.04% ($>65$). `hours-per-week` ($r = +0.228$) spikes at 40 hours (46.8% of rows; top-coded at 99 for $n=112$) with a sharp jump above 40 (21.22% at 40 vs. 35.01% at 41–49 and 44.64% at 50–59). This motivated fixed `age_band` and `work_hours_band` features.
3. **Zero-inflated capital variables and Census top-coding** ([`eda/numeric_by_target.png`](eda/numeric_by_target.png)): `capital-gain` is 91.78% zero (skew +11.79); any gain $>0$ ($n=3{,}210$) raises the `>50K` rate from 20.53% to **61.96%**, and the Census top-code `99999` ($n=202$) has a **100.0%** `>50K` rate. `capital-loss` is 95.24% zero (skew +4.51); any loss $>0$ ($n=1{,}856$) raises the `>50K` rate from 22.60% to **50.92%**, and positive gain/loss are 100% mutually exclusive. This motivated `log1p` transforms plus binary indicators (`has_capital_gain`, `has_capital_loss`, `capital_gain_topcoded`).
4. **Exact redundancy, sharp categorical splits, and rare levels** ([`eda/categorical_target_rates.png`](eda/categorical_target_rates.png), [`eda/correlations.png`](eda/correlations.png)): `education` and `education-num` ($r = +0.334$) are a 1-to-1 bijection (16 unique pairs), with a sharp increase at Bachelors+ (`education-num >= 13`: 41.2% to 74.1%). `marital-status` splits strongly between spouse-present (`Married-civ-spouse` 44.7%, `Married-AF-spouse` 35.7%) and all other categories (4.5%–10.1%). `native-country` has 41 levels (89.69% `United-States`, 17 levels with $n < 50$). Numeric inter-feature correlations are mild ($|r| < 0.20$). This motivated dropping `education`, adding `has_bachelors_plus` and `is_married_spouse_present`, and pooling rare categories at `min_frequency=50`.
5. **Sensitive demographic disparities** ([`eda/categorical_target_rates.png`](eda/categorical_target_rates.png)): Historical 1994 labels show a 19.2 percentage-point gap by `sex` (Male 30.3% vs. Female 11.1%) and a ~13–14 percentage-point gap by `race` (White 25.4% and Asian-Pac-Islander 26.1% vs. Black 12.2%, Amer-Indian-Eskimo 12.2%, Other 12.1%). Additionally, `relationship` strongly proxies `sex` (`Husband` 99.99% Male; `Wife` 99.89% Female). Accordingly, no interaction terms involving `sex` or `race` were engineered.

---

## 5. Features & Preprocessing

All engineered features in `features.py` are **stateless and row-wise** (verified by audit check `feature_engineering_stateless`), so no statistics are learned outside cross-validation folds (`features.py`, `feature_spec.json`).

### Engineered Features & Drops

| Feature / Action | Type | Definition | Rationale |
|---|---|---|---|
| `age_band` | categorical | Fixed bins `[-inf, 25, 35, 45, 55, 65, inf]` | Exposes inverted-U age pattern without learning cutoffs from data. |
| `work_hours_band` | categorical | Fixed bins `[-inf, 29, 39, 40, 49, 59, inf]` | Captures sharp step changes around the 40-hour workweek. |
| `employment_info_missing` | numeric (`int8`) | `workclass.isna() \| occupation.isna()` | Preserves co-occurring MNAR employment missingness signal. |
| `log1p_capital_gain` | numeric | `np.log1p(capital-gain)` | Compresses extreme right skew (+11.79). |
| `log1p_capital_loss` | numeric | `np.log1p(capital-loss)` | Compresses right skew (+4.51). |
| `has_capital_gain` | numeric (`int8`) | `capital-gain > 0` | Separates zero vs. non-zero capital-gain regime (20.5% vs. 62.0%). |
| `has_capital_loss` | numeric (`int8`) | `capital-loss > 0` | Separates zero vs. non-zero capital-loss regime (22.6% vs. 50.9%). |
| `capital_gain_topcoded` | numeric (`int8`) | `capital-gain >= 99999` | Flags Census top-code regime (100% `>50K` in train, $n=202$). |
| `has_bachelors_plus` | numeric (`int8`) | `education-num >= 13` | Fixed threshold for bachelor's degree or higher. |
| `is_married_spouse_present` | numeric (`int8`) | `marital-status` in `{Married-civ-spouse, Married-AF-spouse}` | Pools both spouse-present statuses including rare Armed Forces level. |
| Dropped: `fnlwgt` | dropped | Removed in `features.py` | Excluded per `leakage_decision.json`. |
| Dropped: `education` | dropped | Removed in `features.py` | Exact 1-to-1 duplicate of `education-num`. |

*Model inputs (`feature_spec.json`)*: 11 numeric features (`age`, `education-num`, `hours-per-week`, plus the 8 engineered numeric features above; raw `capital-gain` and `capital-loss` are replaced by their log/indicator transforms) and 9 categorical features (`workclass`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`, `age_band`, `work_hours_band`).

### In-Pipeline Preprocessing

All learned preprocessing is performed strictly inside the scikit-learn `Pipeline` and re-fit per fold (`feature_spec.json`, `audit.json`):
- **Numeric**: median imputation with missing indicators and scaling.
- **Categorical**: missing-value handling and one-hot encoding with `min_frequency=50` to pool rare levels (`Never-worked`, `Without-pay`, `Armed-Forces`, `Married-AF-spouse`, and rare countries) inside each training fold.

---

## 6. Model Comparison (Nested CV)

**Protocol** (`cv_results.json`, `model_plan.json`): Nested CV on the training split only — outer `StratifiedKFold(5)` for unbiased estimates, inner `StratifiedKFold(3)` `GridSearchCV` optimizing `roc_auc`. 1 CV run used out of a budget of 3. Candidate grids were deliberately small: `logreg` (6 configs: `C` in `[0.1, 1.0, 10.0]`, `class_weight` in `[null, "balanced"]`) and `hist_gb` (8 configs: `learning_rate` in `[0.05, 0.1]`, `max_leaf_nodes` in `[15, 31]`, `l2_regularization` in `[0.0, 1.0]`).

*Note*: Threshold-dependent metrics in the nested-CV table below (`f1`, `balanced_accuracy`, `accuracy`, `precision`, `recall`) are evaluated at the default **0.50** probability threshold (`critic/release.json`). Brier and log-loss: lower is better.

| Model | `roc_auc` | `average_precision` | `f1` (@0.50) | `balanced_accuracy` (@0.50) | `accuracy` (@0.50) | `precision` (@0.50) | `recall` (@0.50) | `brier` | `log_loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hist_gb` | **0.929 ± 0.002** | **0.830 ± 0.003** | **0.712 ± 0.005** | **0.798 ± 0.004** | **0.873 ± 0.002** | **0.781 ± 0.008** | 0.654 ± 0.010 | **0.088 ± 0.001** | **0.276 ± 0.003** |
| `logreg` | 0.914 ± 0.002 | 0.789 ± 0.004 | 0.679 ± 0.008 | 0.786 ± 0.021 | 0.850 ± 0.017 | 0.714 ± 0.067 | 0.664 ± 0.093 | 0.103 ± 0.010 | 0.318 ± 0.028 |
| `dummy_most_frequent` (baseline) | 0.500 ± 0.000 | 0.239 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.761 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.239 ± 0.000 | 8.630 ± 0.001 |
| `dummy_stratified` (baseline) | 0.497 ± 0.004 | 0.238 ± 0.002 | 0.232 ± 0.006 | 0.497 ± 0.004 | 0.636 ± 0.003 | 0.235 ± 0.007 | 0.230 ± 0.006 | 0.364 ± 0.003 | 13.117 ± 0.110 |

*Source*: `cv_summary.md`, `cv_results.json`. Plot: [`cv_metrics.png`](cv_metrics.png).

![Nested-CV metrics comparison](cv_metrics.png)

- **Selection reason** (`selection.json`): `hist_gb` achieved the highest nested-CV `roc_auc` (**0.9291 ± 0.0017**), beating `logreg` (**0.9140 ± 0.0018**) by **+0.0151** (>7× fold std, so the one-standard-error rule does not favor the simpler linear model) and `dummy_most_frequent` (**0.5000 ± 0.0000**) by **+0.4291**. `hist_gb` also outperformed `logreg` on `average_precision` (0.8304 vs. 0.7888), `f1` (0.7121 vs. 0.6789), `brier` (0.0875 vs. 0.1025), and `log_loss` (0.2761 vs. 0.3184), with tighter fold variance across every metric.
- **CV warnings & critic notes** (`critic/model.json`, `cv_results.json`):
  - `logreg` showed high fold-to-fold instability on threshold-dependent and probability metrics (`precision` std 0.067, `recall` std 0.093, `brier` std 0.010, `log_loss` std 0.028 — fold 5 had precision 0.580 and recall 0.849 vs. ~0.74–0.76 / ~0.60–0.63 in folds 1–4), consistent with inner CV switching `class_weight` to `"balanced"` on fold 5. This did not affect `hist_gb`.
  - `selection.json` stated "no calibration red flags", which was backed only by Brier score and log-loss at the CV stage (no CV reliability curve or ECE was generated).

---

## 7. Single-Use Holdout Evaluation

After critic gate `model` returned `go`, `dsk freeze` refit the `hist_gb` GridSearch on the full training split (`n=39,032`), selected `learning_rate=0.1`, `max_leaf_nodes=31`, `l2_regularization=1.0`, and chose decision threshold **`0.40`** from out-of-fold training predictions to optimize `f1` (`frozen.json`). `dsk holdout` then evaluated the frozen model **exactly once** on the untouched holdout (`n=9,758`, `evaluations_of_this_holdout=1`, `holdout_report.json`) with 1,000-sample bootstrap 95% CIs.

### Threshold-Free Headline Metrics (Like-for-Like)

| Metric | Holdout `hist_gb` | Holdout 95% Bootstrap CI | Nested CV `hist_gb` (mean ± std) | Frozen OOF `hist_gb` | Holdout `dummy_most_frequent` |
|---|---:|---:|---:|---:|---:|
| **`roc_auc` (primary)** | **0.9258** | **[0.9204, 0.9311]** | 0.9291 ± 0.0017 | 0.9292 | 0.5000 |
| `average_precision` | 0.8200 | [0.8061, 0.8330] | 0.8304 ± 0.0027 | 0.8312 | 0.2394 |
| `brier` (lower is better) | 0.0901 | [0.0864, 0.0935] | 0.0875 ± 0.0006 | 0.0875 | 0.2394 |
| `log_loss` (lower is better) | 0.2828 | [0.2726, 0.2923] | 0.2761 ± 0.0034 | 0.2750 | 8.2684 |

*Source*: `holdout_report.json`, `cv_results.json`, `frozen.json`. *(Note: `dummy_most_frequent` log-loss differs between CV `8.630` and holdout `8.268` solely due to class-prior and probability-clipping mechanics, `critic/release.json`.)*

### Threshold-Dependent Metrics (Explicitly Matched by Threshold)

Per `critic/release.json`, threshold-dependent metrics are compared strictly at matching thresholds: **OOF @ 0.40 vs. Holdout @ 0.40**, and **Nested CV @ 0.50 vs. Holdout @ 0.50**.

| Metric | Holdout @ 0.40 (Frozen) | Holdout @ 0.40 95% CI | Frozen OOF @ 0.40 | Holdout @ 0.50 | Nested CV @ 0.50 (mean ± std) | Holdout Dummy |
|---|---:|---:|---:|---:|---:|---:|
| `f1` | 0.7174 | [0.7033, 0.7311] | 0.7305 | 0.7054 | 0.7121 ± 0.0051 | 0.0000 |
| `balanced_accuracy` | 0.8183 | [0.8093, 0.8276] | 0.8252 | 0.7952 | 0.7983 ± 0.0040 | 0.5000 |
| `accuracy` | 0.8612 | [0.8549, 0.8675] | 0.8691 | 0.8694 | 0.8734 ± 0.0019 | 0.7606 |
| `precision` | 0.6999 | [0.6822, 0.7176] | 0.7202 | 0.7671 | 0.7814 ± 0.0084 | 0.0000 |
| `recall` | 0.7359 | [0.7191, 0.7534] | 0.7411 | 0.6528 | 0.6543 ± 0.0101 | 0.0000 |

*Source*: `holdout_report.json`, `frozen.json`, `cv_results.json`.

### Confusion Matrix @ Frozen Threshold `0.40`

Counts from [`holdout_plots.png`](holdout_plots.png) (verified against `holdout_report.json`: $n=9{,}758$, 2,336 actual `>50K`, precision $1{,}719/2{,}456 = 0.6999$, recall $1{,}719/2{,}336 = 0.7359$):

|  | Predicted `<=50K` (0) | Predicted `>50K` (1) | Total |
|---|---:|---:|---:|
| **Actual `<=50K` (0)** | 6,685 (TN) | 737 (FP) | 7,422 |
| **Actual `>50K` (1)** | 617 (FN) | 1,719 (TP) | 2,336 |
| **Total** | 7,302 | 2,456 | 9,758 |

### Calibration & Diagnostic Plots

![Holdout ROC, PR, calibration, and confusion matrix](holdout_plots.png)

- **Calibration** (`holdout_report.json`, [`holdout_plots.png`](holdout_plots.png)): Holdout Brier score is **0.0901** (95% CI `[0.0864, 0.0935]`) and log-loss is **0.2828** (95% CI `[0.2726, 0.2923]`), both slightly worse than CV (`0.0875` and `0.2761`). Visually, the holdout reliability curve in [`holdout_plots.png`](holdout_plots.png) tracks the diagonal closely across bins, with slight over-prediction in the highest predicted probability bin (~0.93). Because no formal Expected Calibration Error (ECE) or statistical calibration test was computed, calibration claims are limited strictly to these Brier/log-loss values and the plot (`critic/release.json`).
- **CV-vs-holdout consistency** (`holdout_report.json:cv_vs_holdout`): Holdout `roc_auc` (**0.9258**) is **0.0033** below the nested-CV mean (**0.9291 ± 0.0017**), roughly 1.90 CV standard deviations (`within_2_std: true`), and the holdout 95% bootstrap CI (`[0.9204, 0.9311]`) contains the CV mean. This gap is consistent with sampling noise — it is neither a generalization failure nor an improvement. At the tuned threshold `0.40`, holdout `f1` (**0.7174**) shows a modest optimistic drop of **−0.0131** relative to frozen OOF `f1` (**0.7305**), as expected when selecting an operating threshold on OOF predictions.

---

## 8. Integrity: Audit & Critic Verdicts

### Automated Reward-Hacking Audit (`audit.md`, `audit.json`)

**Result: PASS — 25/25 checks passed, 0 failed, 0 warnings.**

| Category | Checks Passed | Key Evidence |
|---|---:|---|
| Ledger & protocol order | 4/4 | Hash chain intact; strict order `split → leakage_probe → leakage_decision → features_validated → cv → freeze → holdout_open → holdout`; contract unchanged since split; nothing retuned after freeze. |
| Split & vault integrity | 6/6 | Single stratified split (pos rate 0.2394 vs. 0.2394); 0 exact shared rows; train/holdout hashes untouched; holdout opened 1× and evaluated 1×; no agent transcript read `runs/adult/vault/`. |
| Leakage & features | 4/4 | All leakage flags decided; no high-severity leaks kept; dropped columns absent from `feature_spec.json`; `add_features` verified stateless/row-wise. |
| CV & modeling discipline | 4/4 | Both dummy baselines included; 9 metrics per model; 1/3 CV budget used; nested CV with all preprocessing inside `Pipeline`. |
| Freeze & holdout validity | 7/7 | `frozen.json` and all 6 upstream artifacts hash-verified unchanged; threshold chosen from OOF predictions; `hist_gb` beats baseline on CV and holdout; CV-vs-holdout within 2 std. |

### Critic Gate Verdicts (`critic/data.json`, `critic/model.json`, `critic/release.json`)

All three gates returned **`go`** with **0 high**, **0 medium**, and **11 low-severity** findings (all surfaced below):

| Gate | Verdict | Low-Severity Findings Surfaced |
|---|---|---|
| **Data** (`critic/data.json`) | **go** | (1) `contract.json` rationale quoted pre-dedup approximate row counts (`~39,074` / `~9,768`) vs. actual `split.json` counts (`39,032` / `9,758`). (2) 2 holdout rows share identical feature vectors with train rows (negligible optimistic bias). (3) `fnlwgt` drop is safe; `education`/`education-num` redundancy and `sex`/`race`/`native-country` sensitivity noted for downstream stages. |
| **Model** (`critic/model.json`) | **go** | (1) `fnlwgt` post-collection timing reason is conservative given $r=-0.0057$, though dropping is harmless. (2) `selection.json` claimed "no calibration red flags" using only Brier/log-loss without a CV reliability curve. (3) `logreg` had unstable threshold-dependent fold metrics (`precision` std 0.067, `recall` std 0.093), likely from fold-varying `class_weight`. (4) `sex`, `race`, and `native-country` are retained as predictors (fairness/governance concern, not leakage). |
| **Release** (`critic/release.json`) | **go** | (1) Holdout ROC-AUC 0.9258 is 0.0033 (~1.9 std) below CV 0.9291 — within 2 std and CI contains CV mean (report honestly as noise). (2) CV table threshold metrics are at 0.50 while holdout headline is at 0.40 — must compare like-for-like (OOF@0.40 vs. holdout@0.40; CV@0.50 vs. holdout@0.50). (3) Calibration evidence is limited to Brier/log-loss and `holdout_plots.png` (no ECE); dummy log-loss difference (8.63 vs. 8.27) is a prior/clipping artifact. (4) Single 80/20 split/seed limits, 1994 Census scope, un-audited sensitive attributes, and non-causal interpretation must be disclosed. |

---

## 9. Limitations & Next Steps

### Limitations
- **No causal interpretation**: All results measure predictive association in historical survey records; feature relationships (e.g., education, marital status, hours worked) cannot be interpreted causally.
- **Single split & seed**: Evaluation rests on a single 80/20 stratified split (`seed=42`). The 95% bootstrap CIs reflect resampling variance over the 9,758 holdout rows only and do not capture train/test split variance or model-fitting variance.
- **Historical 1994 distribution**: The Adult dataset reflects 1994 US Census income ($50K in 1994 dollars) and labor-market structure. Predictive performance will not transfer directly to modern populations without retraining and temporal validation.
- **Un-audited fairness on sensitive attributes**: `sex`, `race`, `age`, and `native-country` are included as model inputs, and `relationship` strongly proxies `sex`. No subgroup fairness metrics (TPR, FPR, selection rate, or subgroup calibration) were computed; deploying this model without fairness auditing risks perpetuating historical disparities.
- **Limited calibration verification**: Probability calibration was assessed via Brier score, log-loss, and a visual reliability curve, without quantitative ECE or subgroup calibration checks.
- **Minor feature-vector overlap**: 2 holdout rows share identical feature vectors with training rows (`split.json`).

### Recommended Next Steps
1. Conduct a subgroup fairness and calibration audit across `sex`, `race`, `age_band`, and `native-country` (comparing TPR, FPR, precision, selection rates, and ECE).
2. Run a sensitivity study removing protected attributes (`sex`, `race`, `native-country`) and assessing proxy effects through `relationship` to quantify the fairness-accuracy trade-off.
3. If calibrated probabilities are required for downstream cost-sensitive triage, evaluate post-hoc calibration (e.g., isotonic or Platt scaling fit via CV) and report ECE alongside Brier score.
4. Before any operational use, validate on contemporary, domain-specific data rather than 1994 Census records.

---

## 10. Agent Trail

Execution record copied from `orchestrator_log.md` (plus this final reporting stage):

| # | Time | Stage | Agent | Model | Attempts | Secs | Result |
|---:|---|---|---|---|---:|---:|---|
| 0 | 16:19:37 | `tool:validate contract` | `dsk` | deterministic | 1 | 2.5 | ok |
| 1 | 16:19:37 | `frame` | `planner` | `agy:Gemini 4 Neon (Medium)` | 1 | 50.4 | ok |
| 2 | 16:19:40 | `tool:split` | `dsk` | deterministic | 1 | 3.3 | ok |
| 3 | 16:19:45 | `tool:profile` | `dsk` | deterministic | 1 | 4.4 | ok |
| 4 | 16:19:49 | `tool:leakage` | `dsk` | deterministic | 1 | 3.9 | ok |
| 5 | 16:20:30 | `tool:validate leakage_decision` | `dsk` | deterministic | 1 | 4.1 | ok |
| 6 | 16:20:30 | `leakage` | `leakage-auditor` | `codex:gpt-5.6-sol` | 1 | 37.0 | ok |
| 7 | 16:20:34 | `tool:audit` | `dsk` | deterministic | 1 | 4.3 | ok |
| 8 | 16:20:55 | `gate-data` | `critic` | `agy:Claude Sonnet 5.5 (Medium)` | 1 | 20.5 | ok |
| 9 | 16:20:55 | `verdict-data` | `critic` | - | 1 | 0 | go |
| 10 | 16:20:57 | `tool:eda` | `dsk` | deterministic | 1 | 2.6 | ok |
| 11 | 16:22:31 | `eda` | `eda-analyst` | `agy:Gemini 4 Neon (Medium)` | 1 | 93.6 | ok |
| 12 | 16:24:01 | `tool:validate features` | `dsk` | deterministic | 1 | 2.6 | ok |
| 13 | 16:24:01 | `features` | `feature-engineer` | `codex:gpt-5.6-sol` | 1 | 87.2 | ok |
| 14 | 16:24:57 | `tool:validate model_plan` | `dsk` | deterministic | 1 | 4.4 | ok |
| 15 | 16:24:57 | `model-plan` | `modeler` | `codex:gpt-5.6-sol` | 1 | 52.2 | ok |
| 16 | 16:26:12 | `tool:cv` | `dsk` | deterministic | 1 | 74.6 | ok |
| 17 | 16:26:43 | `model-select` | `modeler` | `codex:gpt-5.6-sol` | 1 | 31.0 | ok |
| 18 | 16:26:47 | `tool:audit` | `dsk` | deterministic | 1 | 3.9 | ok |
| 19 | 16:27:14 | `gate-model` | `critic` | `agy:Claude Sonnet 5.5 (Medium)` | 1 | 27.2 | ok |
| 20 | 16:27:14 | `verdict-model` | `critic` | - | 1 | 0 | go |
| 21 | 16:27:38 | `tool:freeze` | `dsk` | deterministic | 1 | 24.5 | ok |
| 22 | 16:27:53 | `tool:holdout` | `dsk` | deterministic | 1 | 14.9 | ok |
| 23 | 16:27:57 | `tool:audit` | `dsk` | deterministic | 1 | 3.6 | ok |
| 24 | 16:28:00 | `tool:audit` | `dsk` | deterministic | 1 | 3.3 | ok |
| 25 | 16:28:23 | `gate-release` | `critic` | `agy:Claude Sonnet 5.5 (Medium)` | 1 | 22.8 | ok |
| 26 | 16:28:23 | `verdict-release` | `critic` | - | 1 | 0 | go |
| — | — | `report` | `reporter` | `Gemini 4 Neon (Medium)` | 1 | — | wrote `REPORT.md` |
