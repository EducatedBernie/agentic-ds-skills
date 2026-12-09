# Titanic Survival Prediction — Final Project Report

**Run directory**: `runs/titanic/`  
**Dataset**: Titanic passenger manifest (OpenML 40945, 1,309 rows; binary target `survived`, positive label `1`)  
**Primary metric**: `roc_auc` | **Secondary metrics**: `average_precision`, `f1`, `brier` | **Threshold objective**: `f1`

---

## 1. Summary

- **Business question** (`contract.json`): Using pre-voyage passenger manifest attributes available at boarding, predict whether a Titanic passenger survived the sinking (`survived = 1`) to rank survival likelihood and produce calibrated survival probabilities.
- **Final frozen model** (`frozen.json`): L2-regularized Logistic Regression (`logreg`, `C = 0.1`, `class_weight = "balanced"`) inside an end-to-end scikit-learn `Pipeline`, with out-of-fold (OOF) decision threshold `0.44` (selected to maximize F1 on training OOF predictions).
- **Primary metric (`roc_auc`)**:
  - **Holdout (`n = 262`, single evaluation)**: **0.8864** (1,000-sample bootstrap 95% CI: **[0.8386, 0.9304]**) (`holdout_report.json`)
  - **Nested CV (5 outer folds, `n = 1,047`)**: **0.8545 ± 0.0111** (`cv_results.json`)
  - **Holdout baseline (`dummy_most_frequent`)**: **0.5000** (`holdout_report.json`) | **Best CV baseline (`dummy_stratified`)**: **0.5120 ± 0.0579** (`cv_results.json`)
- **One-line verdict**: **PASS / GO** — All 26 integrity audit checks pass and all three critic gates returned `go`, with `logreg` decisively outperforming dummy baselines; however, the +0.0319 holdout-over-CV ROC-AUC gap is a favourable random draw within sampling noise (CV mean lies well inside the holdout 95% CI), the three candidate models were statistically tied in CV, and `cabin`/`home.dest` missingness carries a residual post-outcome back-fill caveat.

---

## 2. Data & Split

Source: `split.json`, `contract.json`, `eda/eda_notes.md`.

| Property | Value | Source |
|---|---:|---|
| Raw rows (`n_raw`) | 1,309 | `split.json` |
| Exact duplicates removed | 0 | `split.json` |
| Split strategy | Stratified 80 / 20 (`test_size = 0.2`, `seed = 42`, `stratified = true`) | `split.json`, `contract.json` |
| Training split size (`n_train`) | 1,047 | `split.json` |
| Holdout split size (`n_test`) | 262 | `split.json` |
| Positive rate — train (`survived = 1`) | 0.3820 (38.20%; 400 / 1,047) | `split.json`, `eda/eda_notes.md` |
| Positive rate — holdout (`survived = 1`) | 0.3817 (38.17%; 100 / 262) | `split.json`, `holdout_report.json` |
| Holdout rows with identical features in train | 0 | `split.json` |

The contract (`primary_metric`, `secondary_metrics`, `test_size`, `seed`, `threshold_objective`) was locked before splitting and never altered. The holdout split was sealed in `vault/` and opened exactly once after model freeze.

---

## 3. Leakage Audit

Leakage probing was computed strictly on the training split (`n = 1,047`) with thresholds `auc_high = 0.9`, `auc_medium = 0.8`, `segment_purity = 0.995`, and `segment_min_support = 0.03`.

### Flagged Columns (`leakage_report.json`, `leakage_decision.json`)

| Column | Severity | Single-Feature AUC | Missingness AUC | Unique Ratio | Decision | Reason |
|---|---|---:|---:|---:|---|---|
| `boat` | **high** | 0.9728 | 0.9741 | 0.0248 | **Drop** | Lifeboat number is assigned during evacuation (post-outcome); value `"15"` has 100% survival (support 0.0306) and missingness alone has AUC 0.9741. |
| `body` | **high** | 0.5711 | 0.5711 | 0.0879 | **Drop** | Body recovery ID exists only for recovered deceased passengers (post-outcome); `__present__` has 0% survival (support 0.0879). |
| `ticket` | **medium** | 0.6540 | 0.5000 | 0.7536 | **Drop raw** (`allow_derived: true`) | Pre-departure booking code, but identifier-like and memorisable; dropped raw, allowing only row-wise structural extraction (`ticket_prefix`). |
| `name` | **medium** | 0.5000 | 0.5000 | 1.0000 | **Drop raw** (`allow_derived: true`) | Pre-departure attribute, but unique passenger identifier; dropped raw, allowing only row-wise honorific extraction (`title`). |

### Kept Columns & Residual Timing Caveat

The remaining nine low-severity columns (`pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `cabin`, `embarked`, `home.dest`) were kept as pre-departure manifest attributes (`leakage_decision.json`).

> **Critic caveat (Medium — `critic/data.json`, `critic/model.json`)**: Although `cabin` (78.51% missing, `missingness_auc = 0.6235`, `single_feature_auc = 0.6250`) and `home.dest` (42.98% missing, `missingness_auc = 0.5969`, `single_feature_auc = 0.6379`) were kept on a pre-departure timing argument, historical Titanic manifests had many cabin and home/destination entries reconstructed *after* the sinking from survivor accounts and later research. Their missingness may therefore partially encode outcome, introducing potential optimism into both CV and holdout estimates (see Section 8 and Section 9).

---

## 4. EDA Highlights

All exploratory analysis was performed strictly on `data/train.csv` (`n = 1,047`, 400 survivors / 38.20% positive rate; `eda/eda_notes.md`). Five findings directly guided feature engineering (all statements describe historical associations, not causal effects):

1. **Dominant `sex` and `sex × pclass` association** (`eda/categorical_target_rates.png`): `sex` is the strongest single predictor (`female`: 72.0%, `n = 372` vs. `male`: 19.6%, `n = 675`; 52.4 percentage-point spread). Survival also drops monotonically across `pclass` (1st: 61.85%, 2nd: 42.27%, 3rd: 26.47%) with a strong non-additive interaction: `female` 1st (97.3%), 2nd (85.7%), 3rd (50.0%) vs. `male` 1st (33.8%), 2nd (15.4%), 3rd (16.0%). This motivated the explicit `sex_pclass` interaction feature.
2. **Informative missingness in `cabin`, `home.dest`, and `age`** (`eda/missingness.png`):
   - `cabin` (78.51% missing): 30.78% survival when missing vs. 65.33% when present, persisting within every passenger class (`pclass 1`: 48.98% vs. 65.00%; `pclass 2`: 39.71% vs. 75.00%; `pclass 3`: 26.01% vs. 55.56%).
   - `home.dest` (42.98% missing): 27.56% survival when missing vs. 46.23% when present.
   - `age` (19.96% missing): 28.23% survival when missing vs. 40.69% when present.
   - This motivated `has_cabin`, `cabin_deck`, `has_home_dest`, and in-Pipeline imputation with missingness indicators.
3. **Non-linear age and family-size relationships** (`eda/numeric_by_target.png`): Linear correlation between `age` and `survived` is near zero (`r = -0.073`), masking a sharp life-stage pattern: children `(0, 5]` survive at 65.91% (`n = 44`) and `(5, 12]` at 50.00% (`n = 32`), adults `(18, 60]` near 39–40%, and seniors `(60, 100]` at 22.22% (`n = 27`). Similarly, `family_size = sibsp + parch + 1` exhibits an inverted-U curve: solo travelers (29.39%, `n = 643`) and large families of 5+ (0%–26.7%, `n = 68`) have much lower survival than small families of 2–4 (55.62%–74.29%). This motivated `is_child`, `is_senior`, `family_size`, and `family_size_group`.
4. **Heavy right-skew in `fare`** (`eda/numeric_by_target.png`, `eda/correlations.png`): `fare` has skewness 4.14 (median 13.82, p95 120.00, max 512.33; 12 zero-fare rows at 8.33% survival). Applying `log1p(fare)` increases linear correlation with `survived` from `+0.247` to `+0.306`. No exact/near-duplicate feature pairs exist (strongest raw numeric correlation is `pclass` vs. `fare` at `r = -0.578`). This motivated `log1p_fare` and `log1p_fare_per_person`.
5. **Structured pre-departure signal in dropped raw identifiers** (`eda/categorical_target_rates.png`): Row-wise honorific extraction from `name` succeeds on 100% of train rows (`Mrs`: 78.8%, `Miss`: 66.7%, `Master`: 49.0% with median age 4.0, `Mr`: 17.0%). Normalized alphabetic `ticket_prefix` shows spread across populated prefixes (`PC`: 68.1%, `SCPARIS`: 58.8%, `NUMERIC`: 37.0%, `A`: 13.8%). Both were extracted via strictly row-wise rules.

**EDA Figures**:
- Missingness profile: [`eda/missingness.png`](eda/missingness.png)
- Numeric distributions by target: [`eda/numeric_by_target.png`](eda/numeric_by_target.png)
- Categorical target rates: [`eda/categorical_target_rates.png`](eda/categorical_target_rates.png)
- Numeric correlations: [`eda/correlations.png`](eda/correlations.png)

---

## 5. Features & Preprocessing

All engineered features in [`features.py`](features.py) (`add_features`) are **100% stateless and row-wise** (verified by audit check `feature_engineering_stateless`). Cross-row aggregations (such as ticket group counts or surname frequencies) were intentionally avoided to prevent fold/holdout leakage. Raw `boat`, `body`, `name`, `ticket`, `cabin`, and `home.dest` are excluded from [`feature_spec.json`](feature_spec.json).

### Engineered Features (`features.py`, `feature_spec.json`)

| Feature | Type | Transformation / Rule | Motivation |
|---|---|---|---|
| `family_size` | Numeric | `sibsp + parch + 1` | Captures total traveling party size. |
| `family_size_group` | Categorical | Fixed bins: `solo` (1), `small` (2–4), `large` (5+) | Exposes the inverted-U survival relationship to linear models. |
| `title` | Categorical | Regex `r",\s*([^\.]+)\."` on `name`; `Mlle`/`Ms`→`Miss`, `Mme`→`Mrs`; non-common→`"Rare"` | Preserves social/age signal (e.g., `Master` flags young boys even when `age` is missing) without raw names. |
| `sex_pclass` | Categorical | `f"{sex}_p{pclass}"` (6 levels) | Captures the strong non-additive `sex × pclass` interaction. |
| `log1p_fare` | Numeric | `np.log1p(fare)` | Reduces heavy right skew (4.14) and improves linear correlation (+0.247 → +0.306). |
| `log1p_fare_per_person` | Numeric | `np.log1p(fare / family_size)` | Adjusts ticket fare for accompanying family size. |
| `is_child` | Numeric (binary) | `age < 12` | Makes child survival bump explicit for linear models. |
| `is_senior` | Numeric (binary) | `age >= 60` | Makes senior survival drop explicit for linear models. |
| `has_cabin` | Numeric (binary) | `cabin` non-null and non-empty | Retains informative cabin missingness signal. |
| `cabin_deck` | Categorical | First uppercase letter of `cabin`, else `"Missing"` | Compresses 155 sparse cabin strings into coarse deck levels. |
| `has_home_dest` | Numeric (binary) | `home.dest` non-null and non-empty | Retains missingness signal without one-hot encoding 329 sparse strings. |
| `ticket_prefix` | Categorical | Strip digits and non-letters from `ticket`; pure digits → `"NUMERIC"` | Extracts structured ticket prefix without raw ticket memorisation. |

Retained raw features in `feature_spec.json`: **Numeric** (`age`, `sibsp`, `parch`, `fare`) and **Categorical** (`pclass`, `sex`, `embarked`), yielding 11 numeric and 8 categorical features total.

### In-Pipeline Preprocessing (`feature_spec.json`, `cv_results.json`, `audit.json`)
All stateful preprocessing—numeric imputation, missingness indicators, scaling, categorical imputation, rare-category pooling (`min_frequency = 10`), and one-hot encoding—is fitted strictly inside the scikit-learn `Pipeline` on each CV training fold.

---

## 6. Model Comparison

Three model families were planned in [`model_plan.json`](model_plan.json) with small hyperparameter grids appropriate for `n = 1,047`: `logreg` (6 configs: `C` in `[0.1, 1.0, 10.0]`, `class_weight` in `[null, "balanced"]`), `random_forest` (8 configs), and `hist_gb` (8 configs), plus two dummy baselines (`dummy_stratified`, `dummy_most_frequent`). Evaluation used nested CV: **outer `StratifiedKFold(5)`** for generalization estimates and **inner `StratifiedKFold(3)` GridSearch** optimizing `roc_auc`, executed once (`cv_run = 1` of budget `3`).

### Nested-CV Results (`cv_summary.md`, `cv_results.json`)

Mean ± std across 5 outer folds on the training split (`n = 1,047`). Thresholded metrics (`f1`, `balanced_accuracy`, `accuracy`, `precision`, `recall`) in this table are evaluated at the default 0.50 cutoff. Brier and log-loss: lower is better.

| Model | `roc_auc` | `average_precision` | `f1` | `balanced_accuracy` | `accuracy` | `precision` | `recall` | `brier` | `log_loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **logreg** *(selected)* | **0.855 ± 0.011** | 0.824 ± 0.011 | 0.727 ± 0.036 | 0.783 ± 0.024 | 0.800 ± 0.014 | 0.764 ± 0.050 | 0.708 ± 0.097 | 0.143 ± 0.007 | 0.450 ± 0.015 |
| random_forest | 0.854 ± 0.014 | 0.825 ± 0.016 | 0.722 ± 0.021 | 0.778 ± 0.015 | 0.803 ± 0.012 | 0.788 ± 0.044 | 0.670 ± 0.052 | 0.140 ± 0.005 | 0.445 ± 0.015 |
| hist_gb | 0.851 ± 0.010 | 0.826 ± 0.014 | 0.739 ± 0.017 | 0.790 ± 0.013 | 0.812 ± 0.011 | 0.789 ± 0.039 | 0.698 ± 0.044 | 0.141 ± 0.004 | 0.453 ± 0.019 |
| dummy_stratified *(baseline)* | 0.512 ± 0.058 | 0.393 ± 0.026 | 0.390 ± 0.073 | 0.512 ± 0.058 | 0.543 ± 0.055 | 0.397 ± 0.075 | 0.383 ± 0.072 | 0.457 ± 0.055 | 16.489 ± 1.964 |
| dummy_most_frequent *(baseline)* | 0.500 ± 0.000 | 0.382 ± 0.001 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.618 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.382 ± 0.001 | 13.770 ± 0.032 |

Visual comparison: [`cv_metrics.png`](cv_metrics.png).

### Selection Rationale (`selection.json`, `critic/model.json`)
- All three candidate models beat the best dummy baseline (`dummy_stratified`, ROC-AUC `0.512 ± 0.058`) by more than +0.33 AUC, far beyond fold noise.
- The three candidate models are **statistically tied** on the primary metric: `logreg` (`0.8545 ± 0.0111`), `random_forest` (`0.8538 ± 0.0140`), and `hist_gb` (`0.8513 ± 0.0100`) all fall within one standard deviation of each other.
- `logreg` was selected by applying the **one-standard-error simplicity rule** to break this statistical tie—**not** as a claim of model superiority. Note that `hist_gb` had higher CV F1 (`0.739`) and accuracy (`0.812`), while `random_forest` was marginally better on CV Brier (`0.140`) and log-loss (`0.445`).

---

## 7. Holdout Evaluation

After critic `go` at the model gate, `dsk freeze` refit `logreg` on the full training split (`C = 0.1`, `class_weight = "balanced"`), selected the decision threshold `0.44` from **out-of-fold training predictions** (objective: `f1`), hashed all upstream artifacts into [`frozen.json`](frozen.json), and `dsk holdout` evaluated the sealed holdout split (`n = 262`, 100 positives / 38.17%) **exactly once** (`evaluations_of_this_holdout = 1`).

### Holdout vs. OOF, CV, and Baseline (`holdout_report.json`, `frozen.json`, `cv_results.json`)

| Metric | Holdout @ 0.44 *(frozen)* | Holdout 95% Bootstrap CI | Holdout @ 0.50 | OOF Train @ 0.44 | Nested CV (Mean ± Std @ 0.50) | Holdout Baseline (`dummy_most_frequent`) |
|---|---:|---|---:|---:|---:|---:|
| **`roc_auc`** *(primary)* | **0.8864** | **[0.8386, 0.9304]** | 0.8864 | 0.8486 | 0.8545 ± 0.0111 | 0.5000 |
| `average_precision` | 0.8559 | [0.7850, 0.9165] | 0.8559 | 0.8137 | 0.8242 ± 0.0108 | 0.3817 |
| `f1` | 0.7763 | [0.7135, 0.8325] | 0.7773 | 0.7413 | 0.7275 ± 0.0355 | 0.0000 |
| `balanced_accuracy` | 0.8201 | [0.7727, 0.8635] | 0.8205 | 0.7892 | 0.7827 ± 0.0244 | 0.5000 |
| `accuracy` | 0.8130 | [0.7672, 0.8588] | 0.8206 | 0.7861 | 0.8004 ± 0.0137 | 0.6183 |
| `precision` | 0.7143 | [0.6325, 0.7876] | 0.7387 | 0.6888 | 0.7642 ± 0.0498 | 0.0000 |
| `recall` | 0.8500 | [0.7727, 0.9131] | 0.8200 | 0.8025 | 0.7075 ± 0.0970 | 0.0000 |
| `brier` *(lower better)* | 0.1306 | [0.1075, 0.1533] | 0.1306 | 0.1485 | 0.1434 ± 0.0070 | 0.3817 |
| `log_loss` *(lower better)* | 0.4257 | [0.3645, 0.4874] | 0.4257 | 0.4626 | 0.4495 ± 0.0151 | 13.1827 |

- **Operating-point disclosure** (`critic/release.json`): Comparing CV F1 (`0.7275` at 0.50) directly to holdout F1 (`0.7763` at 0.44) mixes operating points. Comparing like-with-like gives OOF train F1 `0.7413` vs. holdout F1 `0.7763` at threshold `0.44`. Moreover, at threshold `0.50` the holdout F1 is `0.7773` (accuracy `0.8206`, precision `0.7387`, recall `0.8200`), showing that threshold tuning (`0.44` vs `0.50`) had negligible practical effect on holdout F1 (trading 3% higher recall for 2.4% lower precision).
- **Baseline note** (`critic/release.json`): Only `dummy_most_frequent` was evaluated on the holdout split (`roc_auc = 0.5000`, `accuracy = 0.6183`, `f1 = 0.0000`, `brier = 0.3817`); `dummy_stratified` was evaluated in CV only.

### Confusion Matrix & Calibration (`holdout_plots.png`, `holdout_report.json`)

Confusion matrix at frozen threshold `0.44` (`n = 262`):

| | Predicted `0` (Did not survive) | Predicted `1` (Survived) | Row Total |
|---|---:|---:|---:|
| **Actual `0`** | **128** (TN) | **34** (FP) | 162 |
| **Actual `1`** | **15** (FN) | **85** (TP) | 100 |
| **Column Total** | 143 | 119 | 262 |

- **Calibration** ([`holdout_plots.png`](holdout_plots.png)): Holdout Brier score is `0.1306` (95% CI `[0.1075, 0.1533]`) and log-loss is `0.4257` (95% CI `[0.3645, 0.4874]`). In the reliability diagram (`holdout_plots.png`), the curve tracks the diagonal near the extremes (~0.11 and ~0.89–0.96) but sits below the diagonal across mid-range predicted probabilities (~0.15–0.75), indicating mild over-prediction of survival probability—an expected consequence of `class_weight = "balanced"` upweighting the 38.2% positive class.

### CV vs. Holdout Consistency (`holdout_report.json`, `critic/release.json`)
- **Primary metric gap**: Holdout ROC-AUC (`0.8864`) exceeds nested-CV ROC-AUC (`0.8545 ± 0.0111`) by **`+0.0319`**.
- **Interpretation**: Although `holdout_report.json` reports `within_2_std: true`, the raw gap is approximately **2.88× the 5-fold CV standard deviation** (which reflects across-fold variance rather than holdout sampling error). Crucially, the holdout 95% bootstrap CI **`[0.8386, 0.9304]` comfortably contains the CV mean `0.8545`**. The `+0.0319` difference is therefore a **favourable draw consistent with sampling noise on `n = 262`** and must not be interpreted as evidence that the model generalizes better than CV.

---

## 8. Integrity: Audit & Critic Verdicts

### Automated Reward-Hacking Audit (`audit.md`, `audit.json`)
**Result: PASS — 26 checks passed, 0 failed, 0 warnings.**

| Category | Checks Passed | Key Evidence |
|---|---|---|
| Provenance & protocol order | `ledger_hash_chain_intact`, `protocol_order`, `eda_on_this_split_before_features`, `contract_unchanged_since_split` | Order: `split → leakage_probe → leakage_decision → eda → features_validated → cv → freeze → holdout_open → holdout` |
| Split & vault integrity | `stratified_split`, `single_split`, `no_train_holdout_row_overlap`, `holdout_file_untouched`, `train_file_untouched`, `no_agent_read_the_vault` | 1 split; 0 overlapping rows; holdout hash unchanged; no agent transcript read `vault/` |
| Leakage & features | `every_leakage_flag_decided`, `no_high_severity_leak_kept`, `dropped_columns_not_used`, `feature_engineering_stateless` | `boat`, `body` dropped; `add_features` is row-wise |
| CV & baselines | `baseline_included`, `multi_metric`, `cv_budget_respected`, `pipeline_inside_cv`, `selected_model_beats_baseline` | 9 metrics × 5 models; 1 CV run (budget 3); nested 5×3 CV |
| Freeze & single holdout | `nothing_retuned_after_freeze`, `frozen_file_unmodified`, `artifacts_unchanged_since_freeze`, `threshold_from_oof_not_holdout`, `holdout_evaluated_exactly_once`, `cv_holdout_consistency`, `holdout_beats_baseline` | Opened 1×, evaluated 1×; threshold from OOF |

Frozen artifact SHA-256 hashes (`frozen.json`): `contract.json` (`97e9cae3…`), `leakage_decision.json` (`0526a50a…`), `features.py` (`20009311…`), `feature_spec.json` (`7786fc1d…`), `model_plan.json` (`e31c4e89…`), `selection.json` (`ecf35e8e…`).

### Critic Verdicts & Findings (`critic/data.json`, `critic/model.json`, `critic/release.json`)

All three gates returned **`go`** with zero high-severity findings. All **medium** and **low** findings are surfaced below:

| Gate | Verdict | Severity | Finding & Disposition |
|---|---|---|---|
| **Data** (`critic/data.json`) | `go` | Medium | `cabin` (78.5% missing, missingness AUC 0.62) was kept as pre-departure, though Titanic cabin records were largely recovered post-sinking; missingness may partly encode outcome. *Disposition*: Used coarse `has_cabin`/`cabin_deck` and documented caveat here. |
| **Data** (`critic/data.json`) | `go` | Medium | `ticket` and `name` had `allow_derived: true`, creating risk of stateful cross-row features (ticket group size, surname frequency). *Disposition*: Restricted to stateless row-wise `title` and `ticket_prefix`, verified by `feature_engineering_stateless`. |
| **Data** (`critic/data.json`) | `go` | Low | `home.dest` has missingness AUC 0.60, 43% missingness, and high cardinality (329 values). *Disposition*: Raw column dropped; only binary `has_home_dest` retained. |
| **Data** (`critic/data.json`) | `go` | Low | Small holdout (`n = 262`) yields wide AUC CI (~±0.05). *Disposition*: Full 95% bootstrap CIs reported. |
| **Model** (`critic/model.json`) | `go` | Medium | `cabin`/`has_cabin`/`cabin_deck` and `has_home_dest` rely on a weak pre-departure timing assertion despite plausible post-outcome back-filling (`cabin` missing 30.8% vs present 65.3% survival; `home.dest` 27.6% vs 46.2%). *Disposition*: Documented as a primary limitation and recommended for CV-only ablation in future work. |
| **Model** (`critic/model.json`) | `go` | Medium | `logreg` (`0.855 ± 0.011`), `random_forest` (`0.854 ± 0.014`), and `hist_gb` (`0.851 ± 0.010`) are statistically tied on ROC-AUC; `hist_gb` led F1/accuracy and `random_forest` led Brier/log-loss. *Disposition*: Reported as a tie broken by simplicity, not superiority. |
| **Model** (`critic/model.json`) | `go` | Low | Large baseline margin, nested CV, small grids, and 1/3 CV budget are sound. *Disposition*: No action needed. |
| **Model** (`critic/model.json`) | `go` | Low | Outer CV std estimated from 5 folds on 1,047 rows; expect wide holdout CI. *Disposition*: Reported with bootstrap CIs. |
| **Release** (`critic/release.json`) | `go` | Medium | Holdout ROC-AUC (`0.886`) exceeds CV (`0.855 ± 0.011`) by `+0.032` (~2.9 fold-SDs) despite `within_2_std: true`; however, holdout 95% CI `[0.839, 0.930]` contains the CV mean. *Disposition*: Reported explicitly as sampling noise on `n = 262`, not real improvement. |
| **Release** (`critic/release.json`) | `go` | Medium | Frozen threshold (`0.44`) metrics are on a different operating point than CV table metrics (`0.50`); at `0.50` holdout F1 is `0.777` vs `0.776` at `0.44`. *Disposition*: Compared like-with-like (OOF @ 0.44 vs holdout @ 0.44) and disclosed minimal threshold effect. |
| **Release** (`critic/release.json`) | `go` | Low | Small holdout (`n = 262`, ~100 positives) produces wide CIs; `dummy_stratified` was not evaluated on holdout; `logreg` selection was within 1 SD of alternatives. *Disposition*: Explicitly noted in Sections 6, 7, and 9. |
| **Release** (`critic/release.json`) | `go` | Low | Titanic is a small, historical, well-known dataset (`n = 1,309`) dominated by `sex`, `pclass`, and `title`; findings do not transfer to other settings. *Disposition*: Documented in Limitations below. |

---

## 9. Limitations & Next Steps

### Limitations
1. **Small sample size & wide uncertainty**: With 1,309 total rows and 262 holdout rows (~100 positives), 95% bootstrap CIs are wide (e.g., ROC-AUC `[0.839, 0.930]`, F1 `[0.714, 0.833]`, accuracy `[0.767, 0.859]`). Small metric differences across models or thresholds cannot be reliably resolved.
2. **Residual post-outcome back-fill risk (`cabin`, `home.dest`)**: Historical reconstruction of `cabin` and `home.dest` after the sinking means `has_cabin`, `cabin_deck`, and `has_home_dest` may contain subtle post-outcome information. Performance estimates should be interpreted with this optimism caveat.
3. **Mild probability miscalibration from class weighting**: Using `class_weight = "balanced"` slightly overestimates survival probabilities in the 0.15–0.75 range (`holdout_plots.png`), even though overall Brier score (`0.1306`) is strong.
4. **Statistical tie across models & incomplete holdout baseline**: `logreg`, `random_forest`, and `hist_gb` performed equivalently in CV; only `dummy_most_frequent` was evaluated on the holdout.
5. **Scope, transferability, and causality**: This is a historical dataset reflecting 1912 evacuation patterns (heavily driven by `sex`, `pclass`, and `title`). All findings are purely associational—no causal claims are made—and results do not transfer to modern decision systems. If similar demographic features were ever used in a modern setting, formal fairness auditing and subgroup error analysis (e.g., by `sex` and `pclass`) would be mandatory.

### Recommended Next Steps (without reopening this holdout)
1. **CV-only leakage ablation**: On the training split (or a fresh dataset/run), run a CV ablation removing `has_cabin`, `cabin_deck`, and `has_home_dest` to quantify how much ROC-AUC depends on potentially back-filled manifest fields.
2. **Post-hoc probability calibration**: Test CV-safe calibration (e.g., `CalibratedClassifierCV` with sigmoid/Platt scaling inside the Pipeline) or unweighted `logreg` if calibrated probabilities are prioritized over balanced recall.
3. **Subgroup error analysis**: Inspect OOF error rates and calibration stratified by `sex`, `pclass`, and `age` bands to understand where the 15 false negatives and 34 false positives occur.

---

## 10. Agent Trail

Source: [`orchestrator_log.md`](orchestrator_log.md).

| # | Time | Stage | Agent | Model | Attempts | Secs | Result |
|---:|---|---|---|---|---:|---:|---|
| 0 | 16:35:28 | `tool:validate contract` | dsk | deterministic | 1 | 2.6 | ok |
| 1 | 16:35:28 | `frame` | planner | agy:Gemini 4 Neon (Medium) | 1 | 41.2 | ok |
| 2 | 16:35:30 | `tool:split` | dsk | deterministic | 1 | 2.5 | ok |
| 3 | 16:35:33 | `tool:profile` | dsk | deterministic | 1 | 2.6 | ok |
| 4 | 16:35:36 | `tool:leakage` | dsk | deterministic | 1 | 3.3 | ok |
| 5 | 16:36:30 | `tool:validate leakage_decision` | dsk | deterministic | 1 | 2.5 | ok |
| 6 | 16:36:30 | `leakage` | leakage-auditor | codex:gpt-5.6-sol | 1 | 51.2 | ok |
| 7 | 16:36:33 | `tool:audit` | dsk | deterministic | 1 | 3.6 | ok |
| 8 | 16:36:54 | `gate-data` | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 21.0 | ok |
| 9 | 16:36:54 | `verdict-data` | critic | - | 1 | 0 | go |
| 10 | 16:36:57 | `tool:eda` | dsk | deterministic | 1 | 2.4 | ok |
| 11 | 16:38:32 | `eda` | eda-analyst | agy:Gemini 4 Neon (Medium) | 1 | 94.9 | ok |
| 12 | 16:39:58 | `tool:validate features` | dsk | deterministic | 1 | 2.6 | ok |
| 13 | 16:39:58 | `features` | feature-engineer | codex:gpt-5.6-sol | 1 | 83.7 | ok |
| 14 | 16:40:58 | `tool:validate model_plan` | dsk | deterministic | 1 | 3.4 | ok |
| 15 | 16:40:58 | `model-plan` | modeler | codex:gpt-5.6-sol | 1 | 56.6 | ok |
| 16 | 16:41:26 | `tool:cv` | dsk | deterministic | 1 | 28.3 | ok |
| 17 | 16:42:01 | `model-select` | modeler | codex:gpt-5.6-sol | 1 | 34.7 | ok |
| 18 | 16:42:05 | `tool:audit` | dsk | deterministic | 1 | 3.9 | ok |
| 19 | 16:42:31 | `gate-model` | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 26.2 | ok |
| 20 | 16:42:31 | `verdict-model` | critic | - | 1 | 0 | go |
| 21 | 16:42:41 | `tool:freeze` | dsk | deterministic | 1 | 9.8 | ok |
| 22 | 16:42:49 | `tool:holdout` | dsk | deterministic | 1 | 8.0 | ok |
| 23 | 16:42:52 | `tool:audit` | dsk | deterministic | 1 | 3.4 | ok |
| 24 | 16:42:56 | `tool:audit` | dsk | deterministic | 1 | 3.3 | ok |
| 25 | 16:43:17 | `gate-release` | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 21.0 | ok |
| 26 | 16:43:17 | `verdict-release` | critic | - | 1 | 0 | go |
| 27 | — | `report` *(this document)* | reporter | Gemini 4 Neon (Medium) | 1 | — | ok |
