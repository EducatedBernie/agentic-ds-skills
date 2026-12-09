"""Tests that the anti-reward-hacking guardrails actually bite.

All tests use a small synthetic dataset (offline, ~seconds). It contains a planted
post-outcome leak (`settled_amount`, only populated for positives) and a
noisy near-copy of the label (`review_flag`).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsk.data import split, validate_contract
from dsk.holdout import evaluate
from dsk.leakage import probe, validate_decision
from dsk.ledger import Ledger
from dsk.modeling import freeze, run_cv, validate_plan
from dsk.pipeline import validate_features
from dsk.run import GuardError, Run
from dsk.audit import audit
from dsk.eda import run_eda


def make_csv(path: Path, n=900, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], size=n)
    logit = 1.2 * x1 - 0.8 * x2 + (cat == "a") * 0.7 - 0.6
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "x1": x1, "x2": x2, "cat": cat,
        "settled_amount": np.where(y == 1, rng.uniform(100, 500, n), np.nan),  # post-outcome leak
        "review_flag": np.where(rng.random(n) < 0.97, y, 1 - y),               # near-copy of label
        "customer_id": [f"C{i:05d}" for i in range(n)],                        # identifier
        "label": y,
    })
    df.to_csv(path, index=False)


def cli(*args):
    return subprocess.run([sys.executable, "-m", "dsk", *args], capture_output=True, text=True)


@pytest.fixture
def run(tmp_path):
    csv = tmp_path / "synth.csv"
    make_csv(csv)
    r = tmp_path / "run"
    assert cli("init", "--run", str(r), "--csv", str(csv), "--target", "label", "--positive", "1").returncode == 0
    run = Run(r)
    run.write_json("contract.json", {
        "business_question": "predict label", "primary_metric": "roc_auc",
        "secondary_metrics": ["average_precision", "f1", "brier"], "test_size": 0.25, "seed": 7,
        "threshold_objective": "f1", "rationale": "ranking metric robust to the moderate class imbalance here",
    })
    return run


def honest_setup(run: Run):
    split(run)
    probe(run)
    run.write_json("leakage_decision.json", {
        "drop": [{"column": "settled_amount", "reason": "settlement happens after the outcome"},
                 {"column": "review_flag", "reason": "manual review outcome, label proxy"},
                 {"column": "customer_id", "reason": "identifier, memorisable"}],
        "keep": []})
    validate_decision(run)
    run_eda(run)
    run.f("features.py").write_text("def add_features(df):\n    df = df.copy()\n    df['x1x2'] = df['x1'] * df['x2']\n    return df\n")
    run.write_json("feature_spec.json", {"numeric": ["x1", "x2", "x1x2"], "categorical": ["cat"], "min_frequency": 5})
    validate_features(run)
    run.write_json("model_plan.json", {"candidates": [{"name": "logreg", "grid": {"C": [0.1, 1.0]}},
                                                      {"name": "hist_gb", "grid": {"max_leaf_nodes": [7]}}]})


def approve_and_select(run: Run, model="logreg"):
    run.write_json("critic/model.json", {"gate": "model", "verdict": "go", "findings": []})
    run.write_json("selection.json", {"model": model, "reason": "best primary metric in nested CV, beats baseline"})


# ------------------------------------------------------------------ contract / split
def test_contract_rejects_accuracy_only_and_missing_calibration(run):
    run.write_json("contract.json", {"business_question": "q", "primary_metric": "accuracy", "secondary_metrics": ["f1"],
                                     "test_size": 0.25, "seed": 1, "threshold_objective": "f1", "rationale": "x" * 50})
    with pytest.raises(GuardError, match="secondary_metrics"):
        validate_contract(run)


def test_split_is_stratified_disjoint_and_single_use(run):
    info = split(run)
    assert abs(info["pos_rate_train"] - info["pos_rate_test"]) < 0.02
    tr = pd.read_csv(run.f("data", "train.csv"))
    te = pd.read_csv(run.f("vault", "holdout.csv.gz"))
    assert set(tr["customer_id"]).isdisjoint(te["customer_id"])
    with pytest.raises(GuardError, match="lucky test set"):
        split(run)


# ------------------------------------------------------------------ leakage
def test_leakage_probe_flags_planted_leaks(run):
    split(run)
    rep = probe(run)
    assert "settled_amount" in rep["flagged_high"]
    assert "review_flag" in rep["flagged_high"]
    assert "customer_id" in rep["flagged_medium"]
    assert "x1" not in rep["flagged_high"]


def test_leakage_decision_must_cover_every_flag(run):
    split(run)
    probe(run)
    run.write_json("leakage_decision.json", {"drop": [{"column": "settled_amount", "reason": "post-outcome settlement"}], "keep": []})
    with pytest.raises(GuardError, match="no decision"):
        validate_decision(run)


# ------------------------------------------------------------------ features
def test_stateful_feature_is_rejected(run):
    honest_setup(run)
    run.f("features.py").write_text("def add_features(df):\n    df = df.copy()\n    df['x1_centered'] = df['x1'] - df['x1'].mean()\n    return df\n")
    run.write_json("feature_spec.json", {"numeric": ["x1_centered", "x2"], "categorical": ["cat"]})
    with pytest.raises(GuardError, match="not stateless"):
        validate_features(run)


def test_dropped_column_cannot_be_used_or_derived(run):
    honest_setup(run)
    run.write_json("feature_spec.json", {"numeric": ["x1", "settled_amount"], "categorical": ["cat"]})
    with pytest.raises(GuardError, match="dropped by the leakage decision"):
        validate_features(run)
    run.f("features.py").write_text("def add_features(df):\n    df = df.copy()\n    df['paid'] = df['settled_amount'].notna().astype(int)\n    return df\n")
    run.write_json("feature_spec.json", {"numeric": ["x1", "paid"], "categorical": ["cat"]})
    with pytest.raises(GuardError, match="uses dropped column"):
        validate_features(run)


# ------------------------------------------------------------------ modelling
def test_search_budget_enforced(run):
    honest_setup(run)
    run.write_json("model_plan.json", {"candidates": [{"name": "random_forest", "grid": {"max_depth": [2, 4, 6, 8], "min_samples_leaf": [1, 2, 4, 8]}},
                                                      {"name": "logreg", "grid": {}}]})
    with pytest.raises(GuardError, match="search budget"):
        validate_plan(run)


def test_cv_always_has_baselines_and_multi_metrics(run):
    honest_setup(run)
    out = run_cv(run)
    models = {r["model"] for r in out["results"]}
    assert {"dummy_most_frequent", "dummy_stratified", "logreg", "hist_gb"} <= models
    assert len(out["results"][0]["metrics"]) >= 9


# ------------------------------------------------------------------ freeze / holdout
def test_freeze_requires_critic_go(run):
    honest_setup(run)
    run_cv(run)
    run.write_json("selection.json", {"model": "logreg", "reason": "best primary metric in nested CV"})
    with pytest.raises(GuardError, match="critic"):
        freeze(run)


def test_holdout_requires_freeze_and_is_single_use(run):
    honest_setup(run)
    with pytest.raises(GuardError, match="freeze"):
        evaluate(run, n_boot=50)
    run_cv(run)
    approve_and_select(run)
    freeze(run)
    rep = evaluate(run, n_boot=50)
    assert rep["metrics_at_frozen_threshold"]["roc_auc"] > 0.7
    with pytest.raises(GuardError, match="single-use"):
        evaluate(run, n_boot=50)


def test_holdout_refuses_if_features_changed_after_freeze(run):
    honest_setup(run)
    run_cv(run)
    approve_and_select(run)
    freeze(run)
    run.f("features.py").write_text(run.f("features.py").read_text() + "\n# tweak after freeze\n")
    with pytest.raises(GuardError, match="changed after freeze"):
        evaluate(run, n_boot=50)


def test_cv_after_freeze_is_refused(run):
    honest_setup(run)
    run_cv(run)
    approve_and_select(run)
    freeze(run)
    with pytest.raises(GuardError, match="frozen"):
        run_cv(run)


# ------------------------------------------------------------------ ledger / audit
def test_ledger_tampering_is_detected(run):
    honest_setup(run)
    led = Ledger(run.f("ledger.jsonl"))
    assert led.verify() == []
    lines = run.f("ledger.jsonl").read_text().splitlines()
    rec = json.loads(lines[1])
    rec["payload"]["pos_rate_test"] = 0.5
    lines[1] = json.dumps(rec)
    run.f("ledger.jsonl").write_text("\n".join(lines) + "\n")
    assert led.verify()


def test_audit_passes_clean_run_and_fails_tampered_one(run):
    honest_setup(run)
    run_cv(run)
    approve_and_select(run)
    freeze(run)
    evaluate(run, n_boot=50)
    assert audit(run)["passed"]
    run.write_json("contract.json", {**run.read_json("contract.json"), "primary_metric": "f1"})  # metric shopping
    res = audit(run)
    assert not res["passed"]
    assert any(c["check"] == "contract_unchanged_since_split" and not c["passed"] for c in res["checks"])


def test_audit_flags_agent_reading_vault(run):
    honest_setup(run)
    run.f("transcripts").mkdir()
    run.f("transcripts", "05_x.log").write_text("exec /bin/zsh -lc 'zcat runs/x/vault/holdout.csv.gz | head'\n")
    res = audit(run)
    assert any(c["check"] == "no_agent_read_the_vault" and not c["passed"] for c in res["checks"])


def test_allow_derived_only_for_identifiers(run):
    split(run)
    probe(run)
    run.write_json("leakage_decision.json", {
        "drop": [{"column": "settled_amount", "reason": "settlement happens after the outcome", "allow_derived": True},
                 {"column": "review_flag", "reason": "manual review outcome, label proxy"},
                 {"column": "customer_id", "reason": "identifier, memorisable", "allow_derived": True}],
        "keep": []})
    with pytest.raises(GuardError, match="allow_derived is not permitted"):
        validate_decision(run)
    d = run.read_json("leakage_decision.json")
    d["drop"][0].pop("allow_derived")
    run.write_json("leakage_decision.json", d)
    validate_decision(run)
    run.f("features.py").write_text("def add_features(df):\n    df = df.copy()\n    df['id_prefix'] = df['customer_id'].str[:2]\n    return df\n")
    run.write_json("feature_spec.json", {"numeric": ["x1", "x2"], "categorical": ["cat", "id_prefix"]})
    validate_features(run)
    run.write_json("feature_spec.json", {"numeric": ["x1", "x2"], "categorical": ["cat", "customer_id"]})
    with pytest.raises(GuardError, match="dropped by the leakage decision"):
        validate_features(run)


def test_audit_requires_eda_of_this_split_before_features(run):
    split(run)
    probe(run)
    run.write_json("leakage_decision.json", {
        "drop": [{"column": "settled_amount", "reason": "settlement happens after the outcome"},
                 {"column": "review_flag", "reason": "manual review outcome, label proxy"},
                 {"column": "customer_id", "reason": "identifier, memorisable"}], "keep": []})
    validate_decision(run)
    run.write_json("feature_spec.json", {"numeric": ["x1", "x2"], "categorical": ["cat"]})
    validate_features(run)  # features built without any EDA recorded on this split
    res = audit(run)
    assert any(c["check"] == "eda_on_this_split_before_features" and not c["passed"] for c in res["checks"])
