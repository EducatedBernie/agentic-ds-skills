"""`python -m dsk <command> --run runs/<name>`: the only interface agents use to touch data."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from .run import DATASETS, GuardError, Run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dsk", description="Guarded data-science toolkit (anti reward-hacking)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="create a run directory")
    p.add_argument("--run", required=True)
    p.add_argument("--dataset", help=f"built-in: {sorted(DATASETS)}")
    p.add_argument("--csv"); p.add_argument("--target"); p.add_argument("--positive")
    for name, hlp in [
        ("split", "one-time stratified train/holdout split (reads contract.json)"),
        ("profile", "train-only data profile"),
        ("leakage", "train-only leakage probes"),
        ("eda", "train-only EDA figures"),
        ("cv", "baselines + candidates, nested stratified CV, multi-metric"),
        ("freeze", "freeze selection.json's model (needs critic go)"),
        ("holdout", "single-use holdout evaluation of the frozen model"),
        ("audit", "deterministic reward-hacking audit"),
        ("status", "show ledger"),
    ]:
        sub.add_parser(name, help=hlp).add_argument("--run", required=True)
    v = sub.add_parser("validate", help="validate an agent-written artifact")
    v.add_argument("what", choices=["contract", "leakage_decision", "features", "model_plan"])
    v.add_argument("--run", required=True)
    a = ap.parse_args(argv)

    run = Run(a.run)
    try:
        if a.cmd == "init":
            if run.f("run.json").exists():
                raise GuardError(f"{run.path} already initialised")
            if a.dataset:
                if a.dataset not in DATASETS:
                    raise GuardError(f"unknown dataset {a.dataset}")
                cfg = {"dataset": a.dataset, "source": "openml", **{k: DATASETS[a.dataset][k] for k in ("target", "positive_label", "description")}}
            elif a.csv and a.target and a.positive is not None:
                cfg = {"dataset": run.path.name, "source": "csv", "csv_path": a.csv, "target": a.target, "positive_label": a.positive,
                       "description": f"custom CSV {a.csv}"}
            else:
                raise GuardError("give --dataset or --csv/--target/--positive")
            cfg["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            run.path.mkdir(parents=True, exist_ok=True)
            run.write_json("run.json", cfg)
            run.ledger.append("init", **{k: v for k, v in cfg.items() if k != "created"})
            out = cfg
        elif a.cmd == "split":
            from .data import split; out = split(run)
        elif a.cmd == "profile":
            from .data import profile; out = {"written": ["profile.json", "profile.md"], "n_rows": profile(run)["n_rows_train"]}
        elif a.cmd == "leakage":
            from .leakage import probe; r = probe(run); out = {"flagged_high": r["flagged_high"], "flagged_medium": r["flagged_medium"]}
        elif a.cmd == "eda":
            from .eda import run_eda; run_eda(run); out = {"written": sorted(str(p.relative_to(run.path)) for p in run.f("eda").iterdir())}
        elif a.cmd == "cv":
            from .modeling import run_cv; r = run_cv(run); out = {"ranking": r["ranking"], "summary": "cv_summary.md"}
        elif a.cmd == "freeze":
            from .modeling import freeze; out = freeze(run)
        elif a.cmd == "holdout":
            from .holdout import evaluate; out = evaluate(run)
        elif a.cmd == "audit":
            from .audit import audit; r = audit(run); out = {"passed": r["passed"], "failed": r["n_failed"], "warnings": r["n_warnings"], "report": "audit.md"}
        elif a.cmd == "status":
            out = [{"seq": e["seq"], "event": e["event"], "ts": e["ts"]} for e in run.ledger.entries()]
        elif a.cmd == "validate":
            if a.what == "contract":
                from .data import validate_contract; out = validate_contract(run)
            elif a.what == "leakage_decision":
                from .leakage import validate_decision; out = validate_decision(run)
            elif a.what == "features":
                from .pipeline import validate_features; out = validate_features(run)
            else:
                from .modeling import validate_plan; out = validate_plan(run)
        print(json.dumps(out, indent=2, default=str))
        return 0
    except GuardError as e:
        print(f"GUARD: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
