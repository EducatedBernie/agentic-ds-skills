"""Leak-proof sklearn Pipeline construction.

All learned preprocessing (imputation, scaling, one-hot vocabularies) lives
inside a single sklearn Pipeline, so it is re-fitted on the training folds of
every CV split and never sees validation or holdout rows. Agent-written
feature engineering (`<run>/features.py::add_features`) must be *stateless*
(row-wise): that is checked mechanically, because a function that computes,
say, a column mean over the frame it receives would leak fold statistics.
"""
from __future__ import annotations

import importlib.util
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .ledger import sha256_file
from .run import GuardError, Run


def to_str_frame(X):
    X = pd.DataFrame(X).astype(object)
    return X.where(X.notna(), "__missing__").astype(str)


@lru_cache(maxsize=16)
def _load_fn(path: str, mtime: float):
    spec = importlib.util.spec_from_file_location(f"dsk_features_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "add_features", None)
    if not callable(fn):
        raise GuardError(f"{path} must define add_features(df) -> df")
    return fn


class FeatureStep(BaseEstimator, TransformerMixin):
    """Applies the run's stateless add_features(); pickles as a file path (works with joblib workers)."""

    def __init__(self, path: str | None = None):
        self.path = path

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not self.path:
            return X
        fn = _load_fn(self.path, Path(self.path).stat().st_mtime)
        out = fn(X.copy())
        if not isinstance(out, pd.DataFrame) or len(out) != len(X):
            raise GuardError("add_features must return a DataFrame with the same number of rows")
        return out


def feature_fn(run: Run):
    p = run.f("features.py")
    return FeatureStep(str(p) if p.exists() else None)


def check_stateless(step: FeatureStep, X: pd.DataFrame, n: int = 60, seed: int = 0) -> list[str]:
    """Row-wise test: transforming a row alone must equal transforming it inside a batch."""
    problems = []
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    batch = step.transform(X).iloc[idx].reset_index(drop=True)
    single = pd.concat([step.transform(X.iloc[[i]]) for i in idx], ignore_index=True)
    if list(batch.columns) != list(single.columns):
        return ["columns differ between single-row and batch transforms"]
    for c in batch.columns:
        a, b = batch[c], single[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            same = np.isclose(a.astype(float), b.astype(float), equal_nan=True)
        else:
            same = ((a.astype(object).astype(str) == b.astype(object).astype(str)) | (a.isna() & b.isna())).to_numpy()
        if not same.all():
            problems.append(f"feature {c!r} depends on other rows in the batch (not stateless): would leak fold/holdout statistics")
    return problems


def validate_features(run: Run) -> dict:
    run.require("leakage_decision", "the leakage auditor must decide on flagged columns first")
    X, _ = run.load_train()
    spec = run.read_json("feature_spec.json")
    decision = run.read_json("leakage_decision.json")
    dropped = {d["column"] for d in decision["drop"]}
    no_derive = {d["column"] for d in decision["drop"] if not d.get("allow_derived")}
    errs = []
    num, cat = spec.get("numeric", []), spec.get("categorical", [])
    if not isinstance(num, list) or not isinstance(cat, list) or not (num or cat):
        raise GuardError("feature_spec.json needs non-empty 'numeric' and/or 'categorical' lists")
    step = feature_fn(run)
    try:
        Xt = step.transform(X)
    except GuardError:
        raise
    except Exception as e:  # agent code errors surface as validation failures
        raise GuardError(f"add_features failed: {type(e).__name__}: {e}") from e
    errs += check_stateless(step, X)
    overlap = set(num) & set(cat)
    if overlap:
        errs.append(f"columns in both numeric and categorical: {sorted(overlap)}")
    for c in num + cat:
        if c not in Xt.columns:
            errs.append(f"column {c!r} not produced by add_features / not in data")
        if c in dropped:
            errs.append(f"column {c!r} was dropped by the leakage decision and cannot be used")
    for c in num:
        if c in Xt.columns and not pd.api.types.is_numeric_dtype(Xt[c]):
            errs.append(f"numeric column {c!r} is not numeric")
    if run.f("features.py").exists():
        src = run.f("features.py").read_text()
        for c in no_derive:
            pat = re.compile(rf"['\"]{re.escape(c)}['\"]")
            bad = [ln for ln in src.splitlines() if pat.search(ln) and "drop" not in ln and not ln.strip().startswith("#")]
            if bad:
                errs.append(f"features.py uses dropped column {c!r} outside a drop (derived features from a leaky column are still leaky): {bad[0].strip()!r}")
        if "vault" in src or "holdout" in src:
            errs.append("features.py references the holdout vault")
    mf = spec.get("min_frequency", 10)
    if not isinstance(mf, int) or mf < 1:
        errs.append("min_frequency must be a positive integer")
    if errs:
        raise GuardError("feature validation failed: " + "; ".join(errs))
    out = {"n_numeric": len(num), "n_categorical": len(cat), "stateless": True}
    run.ledger.append(
        "features_validated",
        **out,
        features_sha=sha256_file(run.f("features.py")),
        spec_sha=sha256_file(run.f("feature_spec.json")),
    )
    return out


def build_preprocessor(spec: dict) -> ColumnTransformer:
    num, cat = spec.get("numeric", []), spec.get("categorical", [])
    parts = []
    if num:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([
            ("to_str", FunctionTransformer(to_str_frame)),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=spec.get("min_frequency", 10), sparse_output=False)),
        ]), cat))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=True)


def build_pipeline(run: Run, spec: dict, model) -> Pipeline:
    return Pipeline([("features", feature_fn(run)), ("prep", build_preprocessor(spec)), ("model", model)])
