"""Contract validation, the one-time stratified split (holdout vault) and train-only profiling."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .ledger import sha256_file
from .run import GuardError, Run, load_raw, target_vector

METRICS = ["roc_auc", "average_precision", "f1", "balanced_accuracy", "accuracy", "precision", "recall", "brier", "log_loss"]
THRESHOLD_OBJECTIVES = ["f1", "balanced_accuracy", "youden"]


def validate_contract(run: Run) -> dict:
    c = run.read_json("contract.json")
    errs = []
    for key in ["business_question", "primary_metric", "secondary_metrics", "test_size", "seed", "threshold_objective", "rationale"]:
        if key not in c:
            errs.append(f"missing key '{key}'")
    if errs:
        raise GuardError("contract.json invalid: " + "; ".join(errs))
    if c["primary_metric"] not in METRICS[:5]:
        errs.append(f"primary_metric must be one of {METRICS[:5]}")
    sec = c["secondary_metrics"]
    if not isinstance(sec, list) or len(set(sec) - {c['primary_metric']}) < 2 or any(m not in METRICS for m in sec):
        errs.append(f"secondary_metrics must list >=2 other metrics from {METRICS}")
    if not isinstance(c["test_size"], (int, float)) or not 0.15 <= float(c["test_size"]) <= 0.35:
        errs.append("test_size must be in [0.15, 0.35]")
    if not isinstance(c["seed"], int):
        errs.append("seed must be an integer")
    if c["threshold_objective"] not in THRESHOLD_OBJECTIVES:
        errs.append(f"threshold_objective must be one of {THRESHOLD_OBJECTIVES}")
    if len(str(c["rationale"])) < 40:
        errs.append("rationale too short: justify the metric choice")
    if errs:
        raise GuardError("contract.json invalid: " + "; ".join(errs))
    return c


def split(run: Run) -> dict:
    led = run.ledger
    if led.count("split"):
        raise GuardError("a split already exists for this run. Re-splitting would let an agent shop for a lucky test set.")
    contract = validate_contract(run)
    cfg = run.cfg
    df = load_raw(cfg)
    if cfg["target"] not in df.columns:
        raise GuardError(f"target column {cfg['target']!r} not in data")
    df = df[df[cfg["target"]].notna()]
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dupes = n_raw - len(df)
    y = target_vector(df, cfg)
    if y.nunique() != 2:
        raise GuardError("target is not binary after mapping positive_label")
    train, test = train_test_split(
        df, test_size=float(contract["test_size"]), stratify=y, random_state=int(contract["seed"])
    )
    run.f("data").mkdir(parents=True, exist_ok=True)
    run.f("vault").mkdir(parents=True, exist_ok=True)
    train.to_csv(run.f("data", "train.csv"), index=False)
    test.to_csv(run.f("vault", "holdout.csv.gz"), index=False, compression="gzip")

    feats = [c for c in df.columns if c != cfg["target"]]
    h_train = set(pd.util.hash_pandas_object(train[feats], index=False))
    h_test = pd.util.hash_pandas_object(test[feats], index=False)
    feature_overlap = int(h_test.isin(h_train).sum())

    info = {
        "n_raw": int(n_raw),
        "exact_duplicates_removed": int(n_dupes),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "pos_rate_train": float(target_vector(train, cfg).mean()),
        "pos_rate_test": float(target_vector(test, cfg).mean()),
        "holdout_rows_with_identical_features_in_train": feature_overlap,
        "test_size": float(contract["test_size"]),
        "seed": int(contract["seed"]),
        "stratified": True,
    }
    led.append(
        "split",
        **info,
        contract_sha=sha256_file(run.f("contract.json")),
        train_sha=sha256_file(run.f("data", "train.csv")),
        holdout_sha=sha256_file(run.f("vault", "holdout.csv.gz")),
        primary_metric=contract["primary_metric"],
    )
    run.write_json("split.json", info)
    return info


def profile(run: Run) -> dict:
    X, y = run.load_train()
    cols = []
    for c in X.columns:
        s = X[c]
        num = pd.api.types.is_numeric_dtype(s)
        rec = {
            "column": c,
            "kind": "numeric" if num else "categorical",
            "dtype": str(s.dtype),
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "n_unique": int(s.nunique(dropna=True)),
            "unique_ratio": round(float(s.nunique(dropna=True) / max(len(s), 1)), 4),
        }
        if num:
            d = s.describe()
            rec.update({k: (None if pd.isna(d.get(k)) else round(float(d[k]), 4)) for k in ["mean", "std", "min", "50%", "max"]})
        else:
            rec["top_values"] = {str(k): int(v) for k, v in s.astype(str).value_counts().head(5).items()}
        cols.append(rec)
    prof = {
        "n_rows_train": int(len(X)),
        "n_features": int(X.shape[1]),
        "positive_rate": round(float(y.mean()), 4),
        "columns": cols,
        "note": "Computed on the TRAINING split only; the holdout is never profiled.",
    }
    run.write_json("profile.json", prof)
    lines = [f"# Data profile (train split only)\n", f"Rows: {prof['n_rows_train']}  |  Features: {prof['n_features']}  |  Positive rate: {prof['positive_rate']:.3f}\n",
             "| column | kind | missing % | n_unique | unique ratio |", "|---|---|---:|---:|---:|"]
    for r in cols:
        lines.append(f"| {r['column']} | {r['kind']} | {r['missing_pct']} | {r['n_unique']} | {r['unique_ratio']} |")
    run.f("profile.md").write_text("\n".join(lines) + "\n")
    run.ledger.append("profile", n_rows=prof["n_rows_train"])
    return prof


def describe(obj) -> str:
    return json.dumps(obj, indent=2, default=str)


def to_native(x):
    return x.item() if isinstance(x, np.generic) else x
