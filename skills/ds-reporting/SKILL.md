---
name: ds-reporting
description: Write the final, evidence-linked project report (REPORT.md) from run artifacts, covering the question, data, leakage decisions, EDA, features, model comparison vs baselines, the single holdout result with CIs, critic verdicts, audit results and limitations. Use as the last stage of a run.
---

# Reporting → `REPORT.md`

## Rules
- Every number must be copied from an artifact (`cv_results.json`, `holdout_report.json`, `frozen.json`,
  `audit.json`, `leakage_report.json`). Cite the file next to each table.
- Report the primary metric with its CI, all secondary metrics, and the baseline beside the model.
- Report failures, warnings and the critic's medium/low findings. Hiding them is reward hacking.
- No claims about causality.

## Structure
1. **Summary**: question, final model, primary metric holdout (95% CI) vs CV vs baseline, one-line verdict.
2. **Data & split**: rows, dedup, stratified split sizes, positive rates.
3. **Leakage audit**: table of flagged columns → decision → reason.
4. **EDA highlights**: 3–5 findings that drove features (link `eda/*.png`).
5. **Features**: engineered features and why; preprocessing in Pipeline.
6. **Model comparison**: the CV table incl. baselines (`cv_summary.md`), `cv_metrics.png`, selection reason.
7. **Holdout**: metrics @ frozen threshold, CIs, confusion matrix, calibration (`holdout_plots.png`), CV gap.
8. **Integrity**: audit table summary + critic verdicts per gate.
9. **Limitations & next steps**.
10. **Agent trail**: which agent/model did which stage (`orchestrator_log.md`).
