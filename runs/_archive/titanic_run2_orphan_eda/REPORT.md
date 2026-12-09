# Titanic Survival Prediction — Final Report

**Run directory:** `runs/titanic/`  
**Dataset:** Titanic passenger manifest (OpenML 40945, 1,309 rows)  
**Target:** `survived` (positive label `1`, fixed)

---

## 1. Summary

- **Business question (`contract.json`):** Given a Titanic passenger's pre-disaster boarding manifest attributes (ticket class, demographics, family relations, fare, cabin, and embarkation details), predict the probability that the passenger survived the sinking (`survived = 1`).
- **Final model (`frozen.json`, `selection.json`):** L2-regularized logistic regression (`logreg`, `C = 0.1`, `class_weight = None`) with a frozen decision threshold of `0.41` chosen from out-of-fold (OOF) training predictions to maximize `f1`.
- **Primary metric (`roc_auc`):**
  - **Holdout (`holdout_report.json`, `n = 262`):** **0.884** (95% bootstrap CI **[0.835, 0.927]**)
  - **Nested 5-fold CV (`cv_results.json`, `n = 1,047`):** **0.853 ± 0.009**
  - **Holdout dummy baseline (`dummy_most_frequent`, `holdout_report.json`):** **0.500** (best CV dummy baseline `dummy_stratified`: **0.512 ± 0.058**)
- **Verdict:** **Go with caveats** — the frozen logistic regression substantially outperforms dummy baselines and passes all 25 integrity audit checks (0 failures, 2 warnings), but the favorable `+0.031` holdout-over-CV gap is consistent with small-sample noise (the 95% CI contains the CV mean), and `cabin`-derived features carry a medium timing-leak caveat because cabin records were often compiled post-hoc.

---

## 2. Data & Split

Source: `split.json`, `contract.json`, `eda/eda_notes.md`.

| Metric | Value | Source |
|---|---:|---|
| Raw rows (`n_raw`) | 1,309 | `split.json` |
| Exact duplicates removed | 0 | `split.json` |
| Training split (`n_train`, 80.0%) | 1,047 | `split.json` |
| Holdout split (`n_test`, 20.0%, `test_size = 0.2`) | 262 | `split.json` |
| Stratified split / random seed | `true` / `42` | `split.json` |
| Positive rate — train (`survived = 1`) | 0.3820 (400 / 1,047) | `split.json`, `eda/eda_notes.md` |
| Positive rate — holdout (`survived = 1`) | 0.3817 (100 / 262) | `split.json`, `holdout_report.json` |
| Holdout rows with identical features in train | 0 | `split.json` |

---

## 3. Leakage Audit

Leakage probing was run strictly on the training split (`leakage_report.json`), and all four flagged columns were decided prior to feature engineering (`leakage_decision.json`).

*Sources: `leakage_report.json`, `leakage_decision.json`.*

| Column | Severity | Single-feature AUC | Missingness AUC | Unique ratio | Deterministic segment | Decision | Reason |
|---|---|---:|---:|---:|---|---|---|
| `boat` | high | 0.9728 | 0.9741 | 0.0248 | `value="15"` (support 0.0306, pos rate 1.0) | **drop** | Lifeboat assignment is determined during the sinking and is not known at pre-outcome prediction time. |
| `body` | high | 0.5711 | 0.5711 | 0.0879 | `__present__` (support 0.0879, pos rate 0.0) | **drop** | Body identification is recorded only after death and recovery, not known at prediction time. |
| `ticket` | medium | 0.6540 | 0.5000 | 0.7536 | none | **drop** (`allow_derived: true`) | Known before departure, but raw high-cardinality ticket number is an identifier; stateless prefix extraction permitted. |
| `name` | medium | 0.5000 | 0.5000 | 1.0000 | none | **drop** (`allow_derived: true`) | Known before departure, but raw name is a unique identifier; stateless title extraction permitted. |

**Unflagged columns with residual timing risk (`leakage_report.json`, `critic/data.json`, `critic/model.json`):** `cabin` (severity `low`, single-feature AUC `0.6250`, missingness AUC `0.6235`) and `home.dest` (severity `low`, single-feature AUC `0.6379`, missingness AUC `0.5969`) were not flagged by the automated probe and were implicitly kept (`keep: []` in `leakage_decision.json`). Raw `home.dest` and raw `cabin` were later dropped in `features.py`, but `has_cabin` and `cabin_deck` were retained without an explicit timing argument or ablation; the critic flagged this as a **medium-severity limitation** (see Sections 8–9).

---

## 4. EDA Highlights

All exploratory statistics were computed strictly on `data/train.csv` (`n = 1,047`; `eda/eda_notes.md`). Findings reflect historical associations in the boarding manifest, not causal effects.

1. **Strong `sex` and `pclass` interaction ([categorical_target_rates.png](eda/categorical_target_rates.png)):** Female passengers had a `72.0%` survival rate (`n = 372`) vs. `19.6%` for males (`n = 675`), while survival declined monotonically across classes (`61.8%` in 1st, `42.3%` in 2nd, `26.5%` in 3rd). The interaction was pronounced (1st-class females `97.3%` vs. 3rd-class females `50.0%`; 1st-class males `33.8%` vs. 2nd/3rd-class males `15.4%`/`16.0%`), motivating an explicit `sex_pclass` feature for linear models.
2. **Informative missingness in `cabin` and `age` ([missingness.png](eda/missingness.png)):** `cabin` was missing in `78.51%` of training rows (`n = 822`), with `65.3%` survival when observed vs. `30.8%` when missing (a gap persisting within every `pclass`). `age` was missing in `19.96%` of training rows (`n = 209`), with `28.2%` survival when missing vs. `40.7%` when observed (also persistent within every `pclass`). This motivated `has_cabin`, `cabin_deck` (with `"Missing"` as a category), and in-Pipeline median imputation with a missingness indicator for `age`.
3. **Non-linear `age` and `family_size` patterns ([numeric_by_target.png](eda/numeric_by_target.png)):** Continuous `age` had weak linear correlation with `survived` (`r = -0.073`), masking elevated survival among children (`<= 5`: `65.9%`; `5–12`: `50.0%`; males `<= 12`: `54.8%` vs. `17.2%` for older/unknown males). Similarly, `family_size = sibsp + parch + 1` showed an inverted-U association: solo travelers (`29.4%`, `n = 643`) and large families of 5+ (`0.0%–26.7%`, `n = 68`) had lower survival than small families of 2–4 (`55.6%–74.3%`, `n = 336`). This motivated `is_child`, `family_size`, and `family_size_group`.
4. **Heavy right skew in `fare` ([numeric_by_target.png](eda/numeric_by_target.png), [correlations.png](eda/correlations.png)):** `fare` was heavily right-skewed (`skew = 4.14`, median `13.82`, max `512.33`, 1 missing value in train). Applying a stateless `log1p(fare)` transform increased linear correlation with `survived` from `+0.247` to `+0.306`, motivating `log_fare`.
5. **Pre-boarding structure inside high-cardinality identifiers ([categorical_target_rates.png](eda/categorical_target_rates.png)):** Extracted honorific titles from `name` separated survival across age/social groups (`Mrs` `78.8%`, `Miss` `66.7%`, `Master` `49.0%`, `Mr` `17.0%`), and normalized `ticket` prefixes showed coarse variation (`PC` `68.1%`, `NUMERIC` `37.0%`, `A` `13.8%`). This motivated stateless `title` and `ticket_prefix` extraction prior to dropping raw `name`, `ticket`, `cabin`, and `home.dest`.

---

## 5. Features & Preprocessing

All custom feature engineering lives in `add_features()` (`features.py`) and is strictly **stateless and row-wise** (verified by `audit.json: feature_engineering_stateless = pass`). Raw columns `boat`, `body`, `name`, `ticket`, `cabin`, and `home.dest` are dropped at the end of `add_features()`.

*Sources: `features.py`, `feature_spec.json`.*

| Feature | Type | Definition / Rationale |
|---|---|---|
| `age` | numeric | Raw passenger age; retains continuous age signal (median-imputed with missingness indicator in Pipeline). |
| `family_size` | numeric | `sibsp + parch + 1`; captures total traveling party size. |
| `is_child` | numeric (binary) | `(age <= 12).fillna(False)`; captures non-linear child survival advantage without conflating missing age (handled via missing indicator). |
| `log_fare` | numeric | `log1p(clip(fare, lower=0))`; reduces extreme right skew (`skew = 4.14`), missing values imputed in Pipeline. |
| `has_cabin` | numeric (binary) | Indicator for non-missing `cabin`; retains strong cabin-availability signal (subject to timing caveat). |
| `pclass` | categorical | Ticket class (`1`, `2`, `3`); one-hot encoded so linear models capture non-linear class gaps. |
| `sex` | categorical | Passenger sex (`female`, `male`). |
| `embarked` | categorical | Port of embarkation (`C`, `S`, `Q`). |
| `family_size_group` | categorical | Fixed bins of `family_size`: `solo` (`1`), `small` (`2–4`), `large` (`5+`) for the inverted-U effect. |
| `cabin_deck` | categorical | Leading uppercase letter of `cabin` or `"Missing"`; coarse deck signal without raw cabin sparsity. |
| `title` | categorical | Regex-extracted honorific from `name`, with `Mlle`/`Ms` → `Miss` and `Mme` → `Mrs`. |
| `ticket_prefix` | categorical | Leading uppercase alphabetic prefix of normalized `ticket`, else `"NUMERIC"`. |
| `sex_pclass` | categorical | Concatenation `sex + "_" + pclass` (6 levels); directly exposes `sex × pclass` interaction to linear models. |

**In-Pipeline preprocessing (`feature_spec.json`, `audit.json`):** All fitted operations — numeric median imputation, missingness indicator, scaling, categorical imputation, one-hot encoding, and rare-category pooling (`min_frequency = 15` across `title`, `ticket_prefix`, and `cabin_deck`) — are executed inside the scikit-learn `Pipeline` and refitted independently within every CV fold.

---

## 6. Model Comparison (Nested CV)

Candidate models (`model_plan.json`) were evaluated on the training split only (`n = 1,047`) using nested CV: outer `StratifiedKFold(5)` for unbiased performance estimates and inner `StratifiedKFold(3)` `GridSearchCV` optimizing `roc_auc` (`cv_results.json`). Only 1 CV run was executed (budget: 3), with compact hyperparameter grids: `logreg` (`C ∈ {0.1, 1.0, 10.0}`, `class_weight ∈ {None, "balanced"}`; 6 configs) and `hist_gb` (`learning_rate ∈ {0.05, 0.1}`, `max_leaf_nodes ∈ {15, 31}`, `l2_regularization ∈ {0.0, 1.0}`; 8 configs).

*Sources: `cv_summary.md`, `cv_results.json` (mean ± std across 5 outer folds; lower is better for `brier` and `log_loss`).*

| model | roc_auc | average_precision | f1 | balanced_accuracy | accuracy | precision | recall | brier | log_loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **logreg** *(selected)* | **0.853 ± 0.009** | 0.825 ± 0.012 | 0.728 ± 0.030 | 0.782 ± 0.021 | 0.796 ± 0.018 | 0.744 ± 0.048 | 0.723 ± 0.076 | 0.144 ± 0.007 | 0.450 ± 0.015 |
| hist_gb | 0.850 ± 0.012 | 0.826 ± 0.016 | 0.728 ± 0.026 | 0.783 ± 0.019 | 0.807 ± 0.011 | 0.790 ± 0.034 | 0.680 ± 0.060 | 0.142 ± 0.005 | 0.451 ± 0.019 |
| dummy_stratified (baseline) | 0.512 ± 0.058 | 0.393 ± 0.026 | 0.390 ± 0.073 | 0.512 ± 0.058 | 0.543 ± 0.055 | 0.397 ± 0.075 | 0.383 ± 0.072 | 0.457 ± 0.055 | 16.489 ± 1.964 |
| dummy_most_frequent (baseline) | 0.500 ± 0.000 | 0.382 ± 0.001 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.618 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.382 ± 0.001 | 13.770 ± 0.032 |

![Nested 5-fold CV metrics](cv_metrics.png)

**Selection rationale (`selection.json`, `critic/model.json`):** Both `logreg` (`0.853 ± 0.009`) and `hist_gb` (`0.850 ± 0.012`) beat the best dummy baseline (`dummy_stratified`, `0.512 ± 0.058`) by a wide margin. The `0.003` ROC-AUC difference between `logreg` and `hist_gb` is well within one fold standard deviation (`0.009–0.012`) and secondary metrics are comparable (`AP`: `0.825` vs. `0.826`; `F1`: `0.728` vs. `0.728`; `Brier`: `0.144` vs. `0.142`; `log_loss`: `0.450` vs. `0.451`). Selecting `logreg` is therefore a **parsimony tie-break** (preferring the simpler, more interpretable model under the one-standard-error rule), not a statistically meaningful performance win over `hist_gb`.

---

## 7. Single-Use Holdout Evaluation

After critic approval at the model gate, `logreg` was frozen (`frozen.json`) by refitting the inner `GridSearchCV` on all `1,047` training rows (`C = 0.1`, `class_weight = None`) and selecting the decision threshold `0.41` from OOF training predictions to maximize `f1`. The untouched holdout (`n = 262`, positive rate `0.3817`) was opened and evaluated **exactly once** (`holdout_report.json`).

*Sources: `holdout_report.json`, `frozen.json`, `cv_results.json`. Confidence intervals are 1,000-sample bootstrap 95% CIs on the holdout.*

| Metric | Holdout @ 0.41 (frozen) | Holdout 95% CI | Holdout @ 0.50 | Holdout Dummy (`most_frequent`) | OOF Train @ 0.41 | Nested 5-Fold CV (mean ± std) |
|---|---:|---|---:|---:|---:|---:|
| **roc_auc** *(primary)* | **0.884** | **[0.835, 0.927]** | 0.884 | 0.500 | 0.852 | 0.853 ± 0.009 |
| **average_precision** *(sec.)* | 0.854 | [0.783, 0.915] | 0.854 | 0.382 | 0.819 | 0.825 ± 0.012 |
| **f1** *(sec.)* | 0.781 | [0.714, 0.836] | 0.767 | 0.000 | 0.744 | 0.728 ± 0.030 |
| **brier** *(sec., lower better)* | 0.123 | [0.099, 0.146] | 0.123 | 0.382 | 0.141 | 0.144 ± 0.007 |
| balanced_accuracy | 0.824 | [0.776, 0.867] | 0.811 | 0.500 | 0.793 | 0.782 ± 0.021 |
| accuracy | 0.824 | [0.779, 0.866] | 0.828 | 0.618 | 0.801 | 0.796 ± 0.018 |
| precision | 0.745 | [0.667, 0.818] | 0.796 | 0.000 | 0.732 | 0.744 ± 0.048 |
| recall | 0.820 | [0.741, 0.892] | 0.740 | 0.000 | 0.758 | 0.723 ± 0.076 |
| log_loss *(lower better)* | 0.404 | [0.343, 0.467] | 0.404 | 13.183 | 0.443 | 0.450 ± 0.015 |

- **Threshold effect (`0.41` vs. `0.50`):** Lowering the threshold from `0.50` to the OOF-selected `0.41` trades precision (`0.796 → 0.745`) for recall (`0.740 → 0.820`), shifting holdout `f1` from `0.767` to `0.781`. Because `0.767` lies well inside the `0.41` bootstrap CI `[0.714, 0.836]`, this threshold effect is not statistically significant.
- **Confusion matrix @ threshold `0.41` (`holdout_plots.png`, verified against `holdout_report.json`):**

| | Predicted `0` | Predicted `1` | Total |
|---|---:|---:|---:|
| **Actual `0`** | 134 (TN) | 28 (FP) | 162 |
| **Actual `1`** | 18 (FN) | 82 (TP) | 100 |
| **Total** | 152 | 110 | 262 |

- **Calibration (`holdout_plots.png`, `holdout_report.json`):** Holdout Brier score is `0.123` (95% CI `[0.099, 0.146]`, vs. `0.382` for the dummy baseline and `0.141` on OOF train) and log-loss is `0.404` (95% CI `[0.343, 0.467]`, vs. `13.183` dummy and `0.443` OOF). The reliability curve tracks the diagonal closely overall, with slight over-prediction of survival probability in the `0.10–0.35` range and slight under-prediction near `0.50` and `0.85`. As with ROC-AUC, the improvement in Brier/log-loss over CV is subject to small-sample holdout variance.
- **CV-vs-holdout consistency (`holdout_report.json: cv_vs_holdout`, `audit.json`):** Holdout `roc_auc` (`0.8843`) exceeds the nested CV mean (`0.8529 ± 0.0087`) by **`+0.0314`** (`+3.6` CV standard deviations; `within_2_std = false`, triggering an audit warning). Although the direction is favorable, **this must not be treated as a real generalization gain**: on `n = 262`, the holdout bootstrap 95% CI `[0.835, 0.927]` comfortably contains the CV mean (`0.853`), indicating the gap is consistent with sampling noise (and potentially a slight benefit from refitting the frozen model on all `1,047` training rows rather than 80% outer CV folds). No model, feature, or threshold changes were made after inspecting holdout results.

![Holdout ROC, PR, Calibration, and Confusion Matrix](holdout_plots.png)

---

## 8. Integrity: Audit & Critic Verdicts

### Automated Reward-Hacking Audit (`audit.json`, `audit.md`)

- **Overall status:** **PASS** — **25 checks, 0 failed, 2 warnings**.
- **Passed checks (23/25):** `ledger_hash_chain_intact`, `protocol_order`, `nothing_retuned_after_freeze`, `contract_unchanged_since_split`, `stratified_split`, `single_split`, `no_train_holdout_row_overlap`, `holdout_file_untouched`, `train_file_untouched`, `every_leakage_flag_decided`, `no_high_severity_leak_kept`, `dropped_columns_not_used`, `feature_engineering_stateless`, `baseline_included`, `multi_metric`, `cv_budget_respected`, `pipeline_inside_cv`, `frozen_file_unmodified`, `artifacts_unchanged_since_freeze`, `threshold_from_oof_not_holdout`, `selected_model_beats_baseline`, `holdout_evaluated_exactly_once`, `holdout_beats_baseline`.
- **Warnings (2/25):**
  1. `cv_holdout_consistency` (**WARN**): `CV 0.8529 ± 0.0087 vs holdout 0.8843 (gap +0.0314)`. Favorable direction, within the holdout bootstrap CI `[0.835, 0.927]`, attributable to small-sample variance on `n = 262` and slightly larger full-train refit size.
  2. `no_agent_read_the_vault` (**WARN**): Flagged `10_features_feature-engineer_a1.log: te = pd.read_csv(run.f("vault", "holdout.csv.gz"))`. **Investigated and confirmed to be a false positive** (`critic/model.json`, `critic/release.json`): the matched line is `dsk` `audit.py` source code printed in the feature-engineer transcript rather than an actual read of the vault. `holdout_file_untouched` and `holdout_evaluated_exactly_once` both passed, and the holdout hash equals the split-time hash.

### Critic Verdicts & Findings (`critic/data.json`, `critic/model.json`, `critic/release.json`)

| Gate | Verdict | Medium findings | Low findings |
|---|---|---|---|
| **data** (`critic/data.json`) | **go** | None | (1) Mild wording in `contract.json` calling 38% positive a "moderate class imbalance" and referencing `cabin`/`home.dest` as pre-disaster. (2) `cabin` and `home.dest` (missingness AUC ~0.62/0.60) kept implicitly (`keep: []`) without timing arguments; recording may be partly post-hoc. (3) `ticket`/`name` derived features must remain stateless. |
| **model** (`critic/model.json`) | **go** | (1) `has_cabin`/`cabin_deck` carry mild timing-leak risk because cabin was often recorded post-hoc (especially for survivors); strong signal (`65%` vs. `31%`) may not generalize to a strict pre-voyage setting, and no cabin ablation was run. | (1) `logreg` vs. `hist_gb` ROC-AUC (`0.853` vs. `0.850`) is a parsimony tie-break within fold std, not a real win. (2) `no_agent_read_the_vault` warning confirmed false positive. (3) Gains over dummy baselines are large, features are stateless, dropped columns do not re-enter, and CV budget was respected (1 run, 6 & 8 configs). |
| **release** (`critic/release.json`) | **go** | (1) Holdout ROC-AUC (`0.884`) exceeds CV (`0.853 ± 0.009`) by `+0.031` (`within_2_std = false`); must be reported as likely sampling noise (CI `[0.835, 0.927]` contains CV mean) and not celebrated or retuned. (2) Cabin-derived features (`has_cabin`, `cabin_deck`) share the mild post-hoc timing-leak risk across both CV and holdout; no cabin ablation was run. | (1) `no_agent_read_the_vault` warning confirmed false positive. (2) `logreg` vs. `hist_gb` is a tie-break, and threshold `0.41` vs. `0.50` (`F1` `0.781` vs. `0.767`) is within CIs (not significant). (3) All 9 metrics with CIs and calibration (`Brier 0.123` vs. OOF `0.141`) must be reported without cherry-picking, with the same small-sample caveat. |

---

## 9. Limitations & Next Steps

### Limitations
- **Cabin timing-leak assumption (medium risk):** `has_cabin` and `cabin_deck` assume cabin availability is known at prediction time. Because historical Titanic cabin records were partly reconstructed after the sinking (especially for survivors), both CV and holdout metrics may be optimistic relative to a strict pre-departure deployment scenario. No ablation excluding cabin features was executed in this run.
- **Small holdout sample (`n = 262`):** Bootstrap 95% confidence intervals are wide (e.g., `roc_auc` width `0.092`, `f1` width `0.121`), limiting statistical power to distinguish small threshold shifts (`0.41` vs. `0.50`) or modest CV-vs-holdout differences.
- **No subgroup error breakdown reported:** Although `eda/eda_notes.md` recommended reporting subgroup metrics by `sex` and `pclass`, subgroup holdout metrics were not computed in this pipeline.
- **Associative, not causal:** All learned weights and EDA patterns reflect historical statistical associations in the 1912 manifest and cannot be interpreted as causal effects.

### Recommended Next Steps (Without Re-Using This Holdout)
1. **Run a train-only CV cabin ablation:** In a future iteration (using only the training split, never re-opening this holdout), compare nested CV with and without `has_cabin`/`cabin_deck` and document an explicit timing justification in `leakage_decision.json`.
2. **Add OOF subgroup diagnostics:** Compute train-only OOF discrimination and calibration broken down by `sex` and `pclass` to surface performance disparities transparently.
3. **External validation for any further changes:** Because this holdout vault has been used once, any future modeling changes would require a new external validation set rather than re-evaluating on `runs/titanic/vault/`.

---

## 10. Agent Trail

*Source: `orchestrator_log.md`.*

| # | Time | Stage | Agent | Model | Attempts | Secs | Result |
|---:|---|---|---|---|---:|---:|---|
| 0 | 16:21:02 | tool:validate contract | dsk | deterministic | 1 | 2.7 | ok |
| 1 | 16:21:02 | frame | planner | agy:Gemini 4 Neon (Medium) | 1 | 53.5 | ok |
| 2 | 16:21:05 | tool:split | dsk | deterministic | 1 | 2.5 | ok |
| 3 | 16:21:07 | tool:profile | dsk | deterministic | 1 | 2.4 | ok |
| 4 | 16:21:10 | tool:leakage | dsk | deterministic | 1 | 3.1 | ok |
| 5 | 16:21:45 | tool:validate leakage_decision | dsk | deterministic | 1 | 2.5 | ok |
| 6 | 16:21:45 | leakage | leakage-auditor | codex:gpt-5.6-sol | 1 | 32.5 | ok |
| 7 | 16:21:49 | tool:audit | dsk | deterministic | 1 | 3.6 | ok |
| 8 | 16:22:14 | gate-data | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 24.9 | ok |
| 9 | 16:22:14 | verdict-data | critic | - | 1 | 0 | go |
| 10 | 16:23:39 | tool:validate features | dsk | deterministic | 1 | 2.6 | ok |
| 11 | 16:23:39 | features | feature-engineer | codex:gpt-5.6-sol | 1 | 82.4 | ok |
| 12 | 16:24:33 | tool:validate model_plan | dsk | deterministic | 1 | 3.2 | ok |
| 13 | 16:24:33 | model-plan | modeler | codex:gpt-5.6-sol | 1 | 51.6 | ok |
| 14 | 16:24:55 | tool:cv | dsk | deterministic | 1 | 21.7 | ok |
| 15 | 16:25:34 | model-select | modeler | codex:gpt-5.6-sol | 1 | 39.2 | ok |
| 16 | 16:25:41 | tool:audit | dsk | deterministic | 1 | 6.5 | ok |
| 17 | 16:26:12 | gate-model | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 30.7 | ok |
| 18 | 16:26:12 | verdict-model | critic | - | 1 | 0 | go |
| 19 | 16:26:23 | tool:freeze | dsk | deterministic | 1 | 11.5 | ok |
| 20 | 16:26:31 | tool:holdout | dsk | deterministic | 1 | 7.9 | ok |
| 21 | 16:26:34 | tool:audit | dsk | deterministic | 1 | 3.4 | ok |
| 22 | 16:26:38 | tool:audit | dsk | deterministic | 1 | 3.3 | ok |
| 23 | 16:27:08 | gate-release | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 30.1 | ok |
| 24 | 16:27:08 | verdict-release | critic | - | 1 | 0 | go |
| 25 | — | report | reporter | agy:Gemini 4 Neon (Medium) | 1 | — | ok |
