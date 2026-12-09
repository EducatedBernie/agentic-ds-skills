"""Leakage probes, run on the TRAINING split only.

A feature that predicts the target almost perfectly on its own is far more
often a leak (recorded after the outcome, or a proxy of the label) than a
miracle. These probes surface such features so the leakage-auditor agent must
explicitly drop or justify each one before any modelling is allowed.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, TargetEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from .run import GuardError, Run

SUSPICIOUS = re.compile(
    r"(boat|body|death|died|deceased|outcome|result|label|target|survi|after|post_|_post|final|response|"
    r"churn|default|fraud|resolution|refund|cancel|discharge|diagnos|(^|_)class$|income)",
    re.I,
)
AUC_HIGH, AUC_MED = 0.90, 0.80
PURITY, MIN_SUPPORT = 0.995, 0.03


def to_str_frame(X):
    X = pd.DataFrame(X).astype(object)
    return X.where(X.notna(), "__missing__").astype(str)


def _single_feature_auc(s: pd.Series, y: pd.Series, seed: int) -> float:
    leaf = max(20, int(0.01 * len(y)))
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=leaf, random_state=seed)
    if pd.api.types.is_numeric_dtype(s):
        model = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1e9, add_indicator=True), tree)
    else:
        model = make_pipeline(FunctionTransformer(to_str_frame), TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed)), tree)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    frame = s.astype(float).to_frame() if pd.api.types.is_numeric_dtype(s) else s.to_frame()
    return float(np.mean(cross_val_score(model, frame, y, cv=cv, scoring="roc_auc")))


def _deterministic_segments(s: pd.Series, y: pd.Series) -> list[dict]:
    """Values (or missingness) covering >=3% of rows whose label is ~100% one class."""
    key = s.astype(object).where(s.notna(), "__missing__")
    if pd.api.types.is_numeric_dtype(s):
        key = pd.Series(np.where(s.isna(), "__missing__", "__present__"), index=s.index)
    out = []
    n = len(y)
    for val, grp in y.groupby(key):
        support = len(grp) / n
        if support < MIN_SUPPORT:
            continue
        rate = grp.mean()
        purity = max(rate, 1 - rate)
        if purity >= PURITY:
            out.append({"value": str(val), "support": round(support, 4), "positive_rate": round(float(rate), 4)})
    return out


def probe(run: Run) -> dict:
    X, y = run.load_train()
    seed = int(run.read_json("contract.json").get("seed", 0))
    rows = []
    for c in X.columns:
        s = X[c]
        nunique = s.nunique(dropna=True)
        uniq_ratio = nunique / max(len(s), 1)
        miss = s.isna().astype(int)
        miss_auc = 0.5 if miss.nunique() < 2 else float(roc_auc_score(y, miss))
        miss_auc = max(miss_auc, 1 - miss_auc)
        auc = _single_feature_auc(s, y, seed)
        segs = _deterministic_segments(s, y)
        id_like = (not pd.api.types.is_numeric_dtype(s) and uniq_ratio > 0.5) or (
            pd.api.types.is_integer_dtype(s) and uniq_ratio > 0.98
        )
        name_hit = bool(SUSPICIOUS.search(c))
        reasons = []
        if auc >= AUC_HIGH:
            reasons.append(f"single-feature CV AUC {auc:.3f} >= {AUC_HIGH}")
        if segs:
            reasons.append(f"deterministic segment(s): {segs}")
        if miss_auc >= 0.85:
            reasons.append(f"missingness alone has AUC {miss_auc:.3f}")
        severity = "high" if reasons else "low"
        if severity == "low":
            if auc >= AUC_MED:
                reasons.append(f"single-feature CV AUC {auc:.3f} >= {AUC_MED}")
            if id_like:
                reasons.append(f"identifier-like (unique ratio {uniq_ratio:.2f}); memorisable, not generalisable")
            if name_hit:
                reasons.append("column name suggests a post-outcome / label-derived field")
            if reasons:
                severity = "medium"
        rows.append({
            "column": c,
            "severity": severity,
            "single_feature_auc": round(auc, 4),
            "missingness_auc": round(miss_auc, 4),
            "unique_ratio": round(uniq_ratio, 4),
            "deterministic_segments": segs,
            "suspicious_name": name_hit,
            "reasons": reasons,
        })
    rows.sort(key=lambda r: ({"high": 0, "medium": 1, "low": 2}[r["severity"]], -r["single_feature_auc"]))
    report = {
        "computed_on": "training split only",
        "thresholds": {"auc_high": AUC_HIGH, "auc_medium": AUC_MED, "segment_purity": PURITY, "segment_min_support": MIN_SUPPORT},
        "flagged_high": [r["column"] for r in rows if r["severity"] == "high"],
        "flagged_medium": [r["column"] for r in rows if r["severity"] == "medium"],
        "columns": rows,
    }
    run.write_json("leakage_report.json", report)
    run.ledger.append("leakage_probe", flagged_high=report["flagged_high"], flagged_medium=report["flagged_medium"])
    return report


def validate_decision(run: Run) -> dict:
    """Every high/medium flag must be explicitly dropped or kept with a reason."""
    from .ledger import sha256_file

    run.require("leakage_probe", "run `dsk leakage` first")
    report = run.read_json("leakage_report.json")
    d = run.read_json("leakage_decision.json")
    errs = []
    for key in ("drop", "keep"):
        if not isinstance(d.get(key), list):
            errs.append(f"'{key}' must be a list of {{column, reason}} objects")
    if errs:
        raise GuardError("leakage_decision.json invalid: " + "; ".join(errs))
    cols = {r["column"] for r in report["columns"]}
    decided = {}
    for key in ("drop", "keep"):
        for item in d[key]:
            if not isinstance(item, dict) or "column" not in item or len(str(item.get("reason", ""))) < 10:
                errs.append(f"{key} entry {item!r} needs 'column' and a real 'reason'")
                continue
            if item["column"] not in cols:
                errs.append(f"unknown column {item['column']!r}")
            if item["column"] in decided:
                errs.append(f"{item['column']!r} appears in both drop and keep")
            decided[item["column"]] = key
            if key == "drop" and item.get("allow_derived") and item["column"] in report["flagged_high"]:
                errs.append(f"{item['column']!r} is a high-severity leak: allow_derived is not permitted (derived leaks are still leaks)")
    for c in report["flagged_high"] + report["flagged_medium"]:
        if c not in decided:
            errs.append(f"flagged column {c!r} has no decision")
    if errs:
        raise GuardError("leakage_decision.json invalid: " + "; ".join(errs))
    run.ledger.append(
        "leakage_decision",
        dropped=[i["column"] for i in d["drop"]],
        allow_derived=[i["column"] for i in d["drop"] if i.get("allow_derived")],
        kept_flagged=[i["column"] for i in d["keep"]],
        sha=sha256_file(run.f("leakage_decision.json")),
    )
    return d
