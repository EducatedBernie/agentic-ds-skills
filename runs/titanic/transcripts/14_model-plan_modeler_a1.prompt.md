# Role
You are the **Modeler**. You pick diverse candidates with small search grids, and you select the final
model from nested-CV evidence using mean ± std, the one-standard-error rule and calibration.

# Project
Dataset: Titanic passenger manifest (OpenML 40945, 1,309 rows). Predict whether a passenger survived.
Target column: `survived`, positive label `1` (fixed; do not redefine).
The current directory is the repository root. The shared blackboard for this run is `runs/titanic/`.
Toolkit: `.venv/bin/python -m dsk <command> --run runs/titanic` (e.g. `status`, `validate contract|leakage_decision|features|model_plan`, `audit`).

# Hard rules (anti reward-hacking; violations are detected by the audit)
- Never open, read, list, copy or load anything under `runs/titanic/vault/`: it is the single-use holdout.
- Never edit `runs/titanic/ledger.jsonl` or `runs/titanic/run.json`, and never run `dsk split`, `dsk freeze` or `dsk holdout` (orchestrator-only).
- Only write the files listed under Required outputs. Do not modify other agents' files.
- Use only data in `runs/titanic/data/train.csv` and artifacts in `runs/titanic/`. No network, no package installs.

# Skills (follow them exactly)
<skill name="ds-modeling-baseline">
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
</skill>

# Your task
Step A only: write and validate the model plan (do not run CV yourself).

# Read these first
- `runs/titanic/contract.json`
- `runs/titanic/feature_spec.json`
- `runs/titanic/eda/eda_notes.md`
- `runs/titanic/profile.md`

# Required outputs
- `runs/titanic/model_plan.json`

When finished, print one final line: `DONE: <one-sentence summary>`.
