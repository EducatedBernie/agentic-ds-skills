"""Baselines + candidate models, nested stratified CV, multi-metric reporting, freeze."""
from __future__ import annotations

import itertools
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate

from .ledger import sha256_file
from .pipeline import build_pipeline
from .run import GuardError, Run

MAX_CONFIGS_PER_MODEL = 12
MAX_CV_RUNS = 3
BASELINES = ["dummy_most_frequent", "dummy_stratified"]


def registry(seed: int) -> dict:
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "dummy_stratified": DummyClassifier(strategy="stratified", random_state=seed),
        "logreg": LogisticRegression(max_iter=3000),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
        "hist_gb": HistGradientBoostingClassifier(random_state=seed),
    }


SCORERS = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "f1": make_scorer(f1_score, zero_division=0),
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "brier": "neg_brier_score",
    "log_loss": "neg_log_loss",
}
LOWER_IS_BETTER = {"brier", "log_loss"}


def metric_values(y, p, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "roc_auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, pc, labels=[0, 1]),
    }


def validate_plan(run: Run) -> dict:
    plan = run.read_json("model_plan.json")
    seed = int(run.read_json("contract.json")["seed"])
    reg = registry(seed)
    errs = []
    cands = plan.get("candidates")
    if not isinstance(cands, list) or not cands:
        raise GuardError("model_plan.json needs a non-empty 'candidates' list")
    names = []
    for c in cands:
        name, grid = c.get("name"), c.get("grid", {})
        if name not in reg or name in BASELINES:
            errs.append(f"unknown/non-candidate model {name!r}; choose from {[k for k in reg if k not in BASELINES]}")
            continue
        names.append(name)
        valid = reg[name].get_params().keys()
        for k, v in grid.items():
            if k not in valid:
                errs.append(f"{name}: unknown hyper-parameter {k!r}")
            if not isinstance(v, list) or not v:
                errs.append(f"{name}: grid values for {k!r} must be a non-empty list")
        n = int(np.prod([len(v) for v in grid.values() if isinstance(v, list)])) if grid else 1
        if n > MAX_CONFIGS_PER_MODEL:
            errs.append(f"{name}: {n} configs exceeds search budget {MAX_CONFIGS_PER_MODEL} (limits garden-of-forking-paths overfitting)")
    if len(set(names)) < 2:
        errs.append("need at least 2 distinct non-baseline candidates")
    if errs:
        raise GuardError("model_plan.json invalid: " + "; ".join(errs))
    return plan


def _estimator(run, spec, name, grid, seed, primary):
    pipe = build_pipeline(run, spec, clone(registry(seed)[name]))
    if not grid:
        return pipe, 1
    pgrid = {f"model__{k}": v for k, v in grid.items()}
    n = int(np.prod([len(v) for v in grid.values()]))
    inner = StratifiedKFold(3, shuffle=True, random_state=seed + 1)
    return GridSearchCV(pipe, pgrid, scoring=SCORERS[primary], cv=inner, n_jobs=-1, refit=True), n


def run_cv(run: Run) -> dict:
    led = run.ledger
    run.require("features_validated", "validate features first (`dsk validate features`)")
    if led.count("freeze"):
        raise GuardError("model is frozen; CV after freeze is not allowed")
    if led.count("cv") >= MAX_CV_RUNS:
        raise GuardError(f"CV budget exhausted ({MAX_CV_RUNS} runs). More reruns = tuning to the CV noise.")
    feats = led.last("features_validated")["payload"]
    if sha256_file(run.f("features.py")) != feats["features_sha"] or sha256_file(run.f("feature_spec.json")) != feats["spec_sha"]:
        raise GuardError("features changed since validation; re-run `dsk validate features`")
    plan = validate_plan(run)
    contract = run.read_json("contract.json")
    seed, primary = int(contract["seed"]), contract["primary_metric"]
    spec = run.read_json("feature_spec.json")
    X, y = run.load_train()
    outer = StratifiedKFold(5, shuffle=True, random_state=seed)
    entries = [{"name": b, "grid": {}} for b in BASELINES] + plan["candidates"]
    results = []
    for c in entries:
        est, n_cfg = _estimator(run, spec, c["name"], c.get("grid", {}), seed, primary)
        t0 = time.time()
        cvres = cross_validate(est, X, y, cv=outer, scoring=SCORERS, n_jobs=1 if n_cfg > 1 else -1, error_score="raise")
        metrics = {}
        for m in SCORERS:
            v = cvres[f"test_{m}"]
            if m in LOWER_IS_BETTER:
                v = -v
            metrics[m] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": [float(x) for x in v]}
        results.append({
            "model": c["name"], "baseline": c["name"] in BASELINES, "grid": c.get("grid", {}),
            "n_configs": n_cfg, "seconds": round(time.time() - t0, 1), "metrics": metrics,
        })
        print(f"[cv] {c['name']:<20} {primary}={metrics[primary]['mean']:.4f} ± {metrics[primary]['std']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    sign = -1 if primary in LOWER_IS_BETTER else 1
    ranked = sorted(results, key=lambda r: -sign * r["metrics"][primary]["mean"])
    best_baseline = max((r for r in results if r["baseline"]), key=lambda r: sign * r["metrics"][primary]["mean"])
    out = {
        "protocol": "nested CV: outer StratifiedKFold(5) for estimates, inner StratifiedKFold(3) GridSearch on the primary metric; "
                    "all preprocessing inside the Pipeline (re-fit per fold); training split only",
        "primary_metric": primary,
        "cv_run": led.count("cv") + 1,
        "ranking": [r["model"] for r in ranked],
        "best_baseline": best_baseline["model"],
        "results": results,
    }
    run.write_json("cv_results.json", out)
    _cv_table(run, out)
    _cv_plot(run, out)
    led.append("cv", primary=primary, ranking=out["ranking"], best=ranked[0]["model"],
               best_score=ranked[0]["metrics"][primary]["mean"], baseline_score=best_baseline["metrics"][primary]["mean"],
               n_configs_total=int(sum(r["n_configs"] for r in results)), sha=sha256_file(run.f("cv_results.json")))
    return out


def _cv_table(run, out):
    ms = list(SCORERS)
    lines = [f"# Nested-CV results (primary metric: **{out['primary_metric']}**, run {out['cv_run']})\n",
             "Mean ± std over 5 outer folds, training split only. Brier and log-loss: lower is better.\n",
             "| model | " + " | ".join(ms) + " |", "|---|" + "---:|" * len(ms)]
    for name in out["ranking"]:
        r = next(x for x in out["results"] if x["model"] == name)
        cells = [f"{r['metrics'][m]['mean']:.3f} ± {r['metrics'][m]['std']:.3f}" for m in ms]
        lines.append(f"| {name}{' (baseline)' if r['baseline'] else ''} | " + " | ".join(cells) + " |")
    run.f("cv_summary.md").write_text("\n".join(lines) + "\n")


def _cv_plot(run, out):
    ms = ["roc_auc", "average_precision", "f1", "balanced_accuracy", "accuracy"]
    models = out["ranking"]
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.8 / len(models)
    for i, name in enumerate(models):
        r = next(x for x in out["results"] if x["model"] == name)
        ax.bar(np.arange(len(ms)) + i * w, [r["metrics"][m]["mean"] for m in ms], w,
               yerr=[r["metrics"][m]["std"] for m in ms], label=name, capsize=2, alpha=0.9 if not r["baseline"] else 0.45)
    ax.set_xticks(np.arange(len(ms)) + w * (len(models) - 1) / 2, ms)
    ax.set_ylim(0, 1)
    ax.set_title(f"Nested 5-fold CV on training split (primary: {out['primary_metric']})")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(run.f("cv_metrics.png"), dpi=130)
    plt.close(fig)


def _choose_threshold(y, p, objective: str) -> float:
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    def score(t):
        pred = (p >= t).astype(int)
        if objective == "f1":
            return f1_score(y, pred, zero_division=0)
        if objective == "balanced_accuracy":
            return balanced_accuracy_score(y, pred)
        tpr = recall_score(y, pred)
        tnr = recall_score(1 - y, 1 - pred)
        return tpr + tnr - 1
    return float(max(grid, key=score))


def freeze(run: Run) -> dict:
    led = run.ledger
    run.require("cv", "run `dsk cv` first")
    if led.count("freeze"):
        raise GuardError("already frozen; the frozen model is final")
    critic = run.f("critic", "model.json")
    if not critic.exists() or run.read_json("critic/model.json").get("verdict") != "go":
        raise GuardError("the critic's model gate (critic/model.json) must say verdict='go' before freezing")
    sel = run.read_json("selection.json")
    cvres = run.read_json("cv_results.json")
    by = {r["model"]: r for r in cvres["results"]}
    name = sel.get("model")
    if name not in by or by[name]["baseline"]:
        raise GuardError(f"selection.json model {name!r} must be a non-baseline model from the latest CV run")
    if len(str(sel.get("reason", ""))) < 20:
        raise GuardError("selection.json needs a 'reason'")
    contract = run.read_json("contract.json")
    seed, primary = int(contract["seed"]), contract["primary_metric"]
    sign = -1 if primary in LOWER_IS_BETTER else 1
    if sign * by[name]["metrics"][primary]["mean"] <= sign * by[cvres["best_baseline"]]["metrics"][primary]["mean"]:
        raise GuardError(f"{name} does not beat the best baseline on {primary}; nothing worth shipping")
    spec = run.read_json("feature_spec.json")
    X, y = run.load_train()
    est, n_cfg = _estimator(run, spec, name, by[name]["grid"], seed, primary)
    est.fit(X, y)
    params = {k.replace("model__", ""): v for k, v in est.best_params_.items()} if n_cfg > 1 else {}
    pipe = build_pipeline(run, spec, clone(registry(seed)[name]).set_params(**params))
    oof = cross_val_predict(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed + 2), method="predict_proba", n_jobs=-1)[:, 1]
    thr = _choose_threshold(y.to_numpy(), oof, contract["threshold_objective"])
    frozen = {
        "model": name,
        "params": params,
        "threshold": thr,
        "threshold_objective": contract["threshold_objective"],
        "threshold_source": "out-of-fold predictions on the training split (holdout untouched)",
        "oof_metrics_at_threshold": {k: float(v) for k, v in metric_values(y.to_numpy(), oof, thr).items()},
        "cv_primary_mean": by[name]["metrics"][primary]["mean"],
        "cv_primary_std": by[name]["metrics"][primary]["std"],
        "selection_reason": sel["reason"],
        "hashes": {f: sha256_file(run.f(f)) for f in ["contract.json", "leakage_decision.json", "features.py", "feature_spec.json", "model_plan.json", "selection.json"]},
    }
    run.write_json("frozen.json", frozen)
    led.append("freeze", model=name, params=params, threshold=thr, sha=sha256_file(run.f("frozen.json")))
    return frozen
