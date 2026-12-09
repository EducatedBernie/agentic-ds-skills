"""The single, honest holdout evaluation."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix

from .ledger import sha256_file
from .modeling import LOWER_IS_BETTER, metric_values, registry
from .pipeline import build_pipeline
from .run import GuardError, Run, target_vector


def evaluate(run: Run, n_boot: int = 1000) -> dict:
    led = run.ledger
    run.require("freeze", "freeze a model first (`dsk freeze`)")
    if led.count("holdout"):
        raise GuardError("the holdout has already been evaluated. It is single-use: a second look turns it into a validation set.")
    if led.count("holdout_open"):
        raise GuardError("the holdout was opened before (a previous evaluation crashed after opening it). "
                         "Re-opening is refused; report the crash instead.")
    frozen = run.read_json("frozen.json")
    if sha256_file(run.f("frozen.json")) != led.last("freeze")["payload"]["sha"]:
        raise GuardError("frozen.json was modified after freezing")
    changed = [f for f, h in frozen["hashes"].items() if sha256_file(run.f(f)) != h]
    if changed:
        raise GuardError(f"files changed after freeze: {changed}. The evaluated model must be exactly the frozen one.")
    cfg, contract = run.cfg, run.read_json("contract.json")
    seed, primary = int(contract["seed"]), contract["primary_metric"]
    if sha256_file(run.f("vault", "holdout.csv.gz")) != led.last("split")["payload"]["holdout_sha"]:
        raise GuardError("holdout file does not match the one written at split time")

    led.append("holdout_open", model=frozen["model"])
    X, y = run.load_train()
    test = pd.read_csv(run.f("vault", "holdout.csv.gz"))
    yt = target_vector(test, cfg).to_numpy()
    Xt = test.drop(columns=[cfg["target"]])
    spec = run.read_json("feature_spec.json")

    model = build_pipeline(run, spec, clone(registry(seed)[frozen["model"]]).set_params(**frozen["params"])).fit(X, y)
    base = build_pipeline(run, spec, clone(registry(seed)["dummy_most_frequent"])).fit(X, y)
    p = model.predict_proba(Xt)[:, 1]
    pb = base.predict_proba(Xt)[:, 1]
    thr = frozen["threshold"]
    point = {k: float(v) for k, v in metric_values(yt, p, thr).items()}
    at_05 = {k: float(v) for k, v in metric_values(yt, p, 0.5).items()}
    baseline = {k: float(v) for k, v in metric_values(yt, pb, 0.5).items()}

    rng = np.random.default_rng(seed)
    boots = {k: [] for k in point}
    n = len(yt)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if yt[idx].min() == yt[idx].max():
            continue
        for k, v in metric_values(yt[idx], p[idx], thr).items():
            boots[k].append(v)
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()}

    cv_mean, cv_std = frozen["cv_primary_mean"], frozen["cv_primary_std"]
    gap = point[primary] - cv_mean
    report = {
        "model": frozen["model"],
        "params": frozen["params"],
        "threshold": thr,
        "n_holdout": int(n),
        "positive_rate_holdout": float(yt.mean()),
        "primary_metric": primary,
        "metrics_at_frozen_threshold": point,
        "bootstrap_95ci": ci,
        "metrics_at_0.5": at_05,
        "baseline_dummy_most_frequent": baseline,
        "cv_vs_holdout": {
            "cv_mean": cv_mean, "cv_std": cv_std, "holdout": point[primary], "gap": gap,
            "within_2_std": bool(abs(gap) <= 2 * cv_std + 0.01),
        },
        "evaluations_of_this_holdout": 1,
    }
    run.write_json("holdout_report.json", report)
    _plots(run, yt, p, thr, frozen["model"])
    led.append("holdout", primary=primary, score=point[primary], ci=ci[primary], gap=gap, sha=sha256_file(run.f("holdout_report.json")))
    return report


def _plots(run, y, p, thr, name):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    RocCurveDisplay.from_predictions(y, p, ax=axes[0, 0], name=name, plot_chance_level=True)
    axes[0, 0].set_title("ROC (holdout)")
    PrecisionRecallDisplay.from_predictions(y, p, ax=axes[0, 1], name=name, plot_chance_level=True)
    axes[0, 1].set_title("Precision-Recall (holdout)")
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    axes[1, 0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1, 0].plot(mean, frac, "o-")
    axes[1, 0].set(title="Calibration (holdout)", xlabel="mean predicted probability", ylabel="observed positive rate")
    ConfusionMatrixDisplay(confusion_matrix(y, (p >= thr).astype(int))).plot(ax=axes[1, 1], colorbar=False)
    axes[1, 1].set_title(f"Confusion matrix @ threshold {thr:.2f}")
    fig.tight_layout()
    fig.savefig(run.f("holdout_plots.png"), dpi=130)
    plt.close(fig)
