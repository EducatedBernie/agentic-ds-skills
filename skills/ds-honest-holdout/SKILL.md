---
name: ds-honest-holdout
description: Freeze the selected model and evaluate it exactly once on the untouched holdout, with bootstrap confidence intervals, a baseline comparison and a CV-vs-holdout consistency check. Use only after the model gate says go.
---

# Honest holdout

The holdout is a measurement, not a tuning signal. Looking twice turns it into a validation set and
every number reported afterwards is optimistic.

## Mechanics (`dsk freeze` then `dsk holdout`; tool-only, no agent touches the vault)
1. `freeze` requires critic `go`, refits the inner GridSearch on the full training split, chooses the
   decision threshold from **out-of-fold** training predictions, and hashes every upstream artifact
   (contract, leakage decision, features, spec, plan, selection) into `frozen.json` + the ledger.
2. `holdout` refuses to run if: not frozen; any frozen artifact changed; the holdout file hash differs
   from split time; or the holdout was ever opened before (even by a crashed run).
3. It reports all metrics at the frozen threshold and at 0.5, 1,000-sample bootstrap 95% CIs, the dummy
   baseline on the same rows, and the CV-vs-holdout gap.

## How to report it
- Lead with the primary metric **and its CI**, next to the CV estimate (mean ± std).
- If the holdout is *better* than CV, say it is within/outside noise. Do not celebrate it.
- If worse by more than 2 std, report it as a generalisation gap and list candidate causes; do **not**
  go back and tune.
- Never re-run, re-split or swap the model after seeing these numbers.
