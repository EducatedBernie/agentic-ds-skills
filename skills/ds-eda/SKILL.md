---
name: ds-eda
description: Exploratory data analysis restricted to the training split, written up as decisions for the feature engineer (missingness strategy, transformations, interactions, cardinality handling). Use after the leakage audit and before feature engineering.
---

# Train-only EDA → `eda/eda_notes.md`

EDA on the full dataset quietly leaks holdout information into human/agent decisions. All figures here are
produced by `python -m dsk eda --run <run>` from `data/train.csv` only.

## Procedure
1. Run `dsk eda` if `eda/` is empty. Read `eda/eda_summary.json` (and look at the PNGs if you can).
2. Write `eda/eda_notes.md` with these sections, each bullet ending in a **recommendation**:
   - **Target**: positive rate, imbalance implications for metrics and thresholds.
   - **Missingness**: per column, is it informative (missing-not-at-random)? → impute + indicator, or derive a flag.
   - **Numeric**: skew/outliers → log/binning? strongest univariate separations.
   - **Categorical**: target-rate spread, rare levels (→ `min_frequency`), high-cardinality columns.
   - **Redundancy**: near-duplicate columns (e.g. a label and its numeric code): keep one.
   - **Fairness/sensitive attributes**: flag them; say whether they are used and why.
   - **Hand-off to feature engineer**: a numbered list of concrete, stateless feature ideas.
3. Never quote holdout numbers (you have none) and never re-split.

## Decision contract
- **go**: every recommendation is traceable to a train-only statistic or figure.
- **fix-first**: statements without evidence; recommendations that need fitted statistics outside the Pipeline.
