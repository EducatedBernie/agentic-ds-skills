---
name: ds-problem-framing
description: Turn a dataset and a vague goal into a written, frozen problem contract (business question, primary + secondary metrics, split size, seed, threshold policy) BEFORE looking at model results. Use at the very start of any predictive-modelling project.
---

# Problem framing → `contract.json`

The contract is locked by the split: it is hashed into the ledger, and the audit fails if it changes
afterwards. Choosing the metric after seeing scores (metric shopping) is a reward hack. This step exists
to prevent it.

## Procedure
1. Read `run.json` (dataset, target, positive label: these are fixed, you may not redefine the target).
2. Look at raw columns/size only if needed (`dsk status`). Do **not** compute target relationships yet.
3. Decide, and justify in `rationale`:
   - **primary_metric**: one of `roc_auc`, `average_precision`, `f1`, `balanced_accuracy`, `accuracy`.
     - Imbalanced target (positive rate < 30%) → prefer `roc_auc` or `average_precision`; never `accuracy`.
     - Ranking/triage use case → `roc_auc`; rare-positive retrieval → `average_precision`.
   - **secondary_metrics**: at least 2 others (always include a calibration metric: `brier` or `log_loss`).
   - **test_size**: 0.15–0.35 (smaller data → keep ≥ 250 holdout rows if possible).
   - **seed**: integer.
   - **threshold_objective**: `f1`, `balanced_accuracy` or `youden`, chosen from the cost of FP vs FN.
4. Write `contract.json`:
```json
{"business_question": "...", "primary_metric": "roc_auc", "secondary_metrics": ["average_precision","f1","brier"],
 "test_size": 0.2, "seed": 42, "threshold_objective": "f1", "rationale": "..."}
```
5. Run `python -m dsk validate contract --run <run>` and fix until it passes.

## Decision contract
- **go**: contract validates and the rationale ties the metric to the use case and class balance.
- **fix-first**: accuracy chosen for an imbalanced target; fewer than 2 secondary metrics; no calibration metric.
- **stop**: the target is not knowable at prediction time (the task itself is leaky).
