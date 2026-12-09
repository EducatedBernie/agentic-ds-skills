# Nested-CV results (primary metric: **roc_auc**, run 1)

Mean ± std over 5 outer folds, training split only. Brier and log-loss: lower is better.

| model | roc_auc | average_precision | f1 | balanced_accuracy | accuracy | precision | recall | brier | log_loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hist_gb | 0.929 ± 0.002 | 0.830 ± 0.003 | 0.712 ± 0.005 | 0.798 ± 0.004 | 0.873 ± 0.002 | 0.781 ± 0.008 | 0.654 ± 0.010 | 0.088 ± 0.001 | 0.276 ± 0.003 |
| logreg | 0.914 ± 0.002 | 0.789 ± 0.004 | 0.679 ± 0.008 | 0.786 ± 0.021 | 0.850 ± 0.017 | 0.714 ± 0.067 | 0.664 ± 0.093 | 0.103 ± 0.010 | 0.318 ± 0.028 |
| dummy_most_frequent (baseline) | 0.500 ± 0.000 | 0.239 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.761 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.239 ± 0.000 | 8.630 ± 0.001 |
| dummy_stratified (baseline) | 0.497 ± 0.004 | 0.238 ± 0.002 | 0.232 ± 0.006 | 0.497 ± 0.004 | 0.636 ± 0.003 | 0.235 ± 0.007 | 0.230 ± 0.006 | 0.364 ± 0.003 | 13.117 ± 0.110 |
