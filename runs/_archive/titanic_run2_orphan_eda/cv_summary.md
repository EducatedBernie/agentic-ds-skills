# Nested-CV results (primary metric: **roc_auc**, run 1)

Mean ± std over 5 outer folds, training split only. Brier and log-loss: lower is better.

| model | roc_auc | average_precision | f1 | balanced_accuracy | accuracy | precision | recall | brier | log_loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logreg | 0.853 ± 0.009 | 0.825 ± 0.012 | 0.728 ± 0.030 | 0.782 ± 0.021 | 0.796 ± 0.018 | 0.744 ± 0.048 | 0.723 ± 0.076 | 0.144 ± 0.007 | 0.450 ± 0.015 |
| hist_gb | 0.850 ± 0.012 | 0.826 ± 0.016 | 0.728 ± 0.026 | 0.783 ± 0.019 | 0.807 ± 0.011 | 0.790 ± 0.034 | 0.680 ± 0.060 | 0.142 ± 0.005 | 0.451 ± 0.019 |
| dummy_stratified (baseline) | 0.512 ± 0.058 | 0.393 ± 0.026 | 0.390 ± 0.073 | 0.512 ± 0.058 | 0.543 ± 0.055 | 0.397 ± 0.075 | 0.383 ± 0.072 | 0.457 ± 0.055 | 16.489 ± 1.964 |
| dummy_most_frequent (baseline) | 0.500 ± 0.000 | 0.382 ± 0.001 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.618 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.382 ± 0.001 | 13.770 ± 0.032 |
