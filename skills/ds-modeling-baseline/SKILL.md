---
name: ds-modeling-baseline
description: Plan and select models honestly with mandatory dummy baselines, a capped hyper-parameter search, nested stratified cross-validation and multi-metric reporting on the training split only. Use when choosing candidate models and the final model.
---

# Modelling → `model_plan.json`, then `selection.json`

## Non-negotiables (enforced by `dsk`)
- Dummy baselines (`dummy_most_frequent`, `dummy_stratified`) are always added. A model that does not
  beat them on the primary metric cannot be frozen.
- Nested CV: outer `StratifiedKFold(5)` gives the estimate; inner `StratifiedKFold(3)` GridSearch tunes.
  Tuning and estimating on the same folds would be optimistic.
- The whole Pipeline (features → preprocessing → model) is re-fit inside every fold.
- Search budget: ≤ 12 configs per model, ≤ 3 CV runs per project. More = tuning to CV noise.
- 9 metrics are always reported (ranking, threshold, calibration). Never report only the best one.

## Step A: plan (`model_plan.json`)
Choose 2–3 diverse candidates from `logreg`, `random_forest`, `hist_gb`, with small, sensible grids:
```json
{"candidates": [
  {"name": "logreg", "grid": {"C": [0.1, 1.0, 10.0], "class_weight": [null, "balanced"]}},
  {"name": "hist_gb", "grid": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]}}
 ], "rationale": "linear reference + non-linear booster; ..."}
```
Validate: `python -m dsk validate model_plan --run <run>`. The orchestrator then runs `dsk cv`.

## Step B: select (`selection.json`), after reading `cv_summary.md`
- Prefer the best mean primary metric, **but** if a simpler model is within one standard deviation,
  prefer the simpler one (one-standard-error rule) and say so.
- Check the secondary metrics and calibration (brier/log_loss) for red flags.
- Check fold std: a model with a huge std is unstable.
```json
{"model": "hist_gb", "reason": "highest ROC-AUC (0.846±0.007), beats logreg by >1 std; better brier; stable folds"}
```
You never see the holdout. Do not ask for it.

## Decision contract
- **go**: candidate beats baselines by a margin larger than fold noise; selection reason cites mean ± std.
- **fix-first**: gain over baseline within noise; selection ignores the 1-SE rule without reason.
- **stop**: nothing beats the baseline. Report that honestly.
