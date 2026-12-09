#!/usr/bin/env python3
"""Multi-agent data-science orchestrator.

A deterministic state machine dispatches specialised LLM agents (each defined in
agents/<role>.md and armed with SKILL.md files from skills/) through a fixed,
gated protocol. Agents share a blackboard (the run directory) and can only touch
data through the guarded `dsk` toolkit. Irreversible steps (split, freeze,
holdout) are executed by the orchestrator itself, never by an agent.

Backends: `agy` (Gemini / Claude models) and `codex` (GPT models), so the work is
spread across three model families and the critic is never the same model as
the agents it reviews.

Usage:
    .venv/bin/python orchestrate.py --dataset titanic
    .venv/bin/python orchestrate.py --dataset adult --run runs/adult
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent
PY = str(REPO / ".venv" / "bin" / "python")
AGENT_TIMEOUT = int(os.environ.get("DSK_AGENT_TIMEOUT", "1200"))
MAX_RETRIES = 2
MAX_FIX_LOOPS = 1


class Halt(Exception):
    pass


CHILDREN: set = set()


def _kill(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=10)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass


def _shutdown(signum, frame):
    for p in list(CHILDREN):
        _kill(p)
    sys.exit(128 + signum)


def log(msg: str):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ----------------------------------------------------------------- roles & skills
def load_role(name: str) -> dict:
    text = (REPO / "agents" / f"{name}.md").read_text()
    _, fm, body = text.split("---", 2)
    meta = yaml.safe_load(fm)
    meta["body"] = body.strip()
    return meta


def skills_text(names: list[str]) -> str:
    parts = []
    for n in names:
        parts.append(f"<skill name=\"{n}\">\n{(REPO / 'skills' / n / 'SKILL.md').read_text().strip()}\n</skill>")
    return "\n\n".join(parts)


# ----------------------------------------------------------------- orchestrator
class Orchestrator:
    def __init__(self, run: Path, dataset: str):
        self.run = run
        self.rel = os.path.relpath(run, REPO)
        self.dataset = dataset
        self.seq = 0
        self.timeline_path = run / "orchestrator_log.json"
        self.timeline = json.loads(self.timeline_path.read_text()) if self.timeline_path.exists() else []
        self.seq = len(self.timeline)

    # ---- helpers
    def dsk(self, *args, check=True) -> tuple[bool, str]:
        t0 = time.time()
        p = subprocess.run([PY, "-m", "dsk", *args, "--run", self.rel], cwd=REPO, capture_output=True, text=True)
        out = (p.stdout + "\n" + "\n".join(l for l in p.stderr.splitlines() if "Warning" not in l and "warnings.warn" not in l)).strip()
        ok = p.returncode == 0
        self.record(stage=f"tool:{args[0]}{(' ' + args[1]) if len(args) > 1 and not args[1].startswith('-') else ''}",
                    agent="dsk", model="deterministic", seconds=time.time() - t0, attempts=1, result="ok" if ok else "GUARD/error")
        if check and not ok:
            raise Halt(f"dsk {' '.join(args)} failed:\n{out[-2000:]}")
        return ok, out

    def ledger(self) -> list[dict]:
        p = self.run / "ledger.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []

    def has(self, event: str) -> bool:
        return any(e["event"] == event for e in self.ledger())

    def record(self, **kw):
        kw["seq"] = len(self.timeline)
        kw["ts"] = datetime.now().isoformat(timespec="seconds")
        kw["seconds"] = round(kw.get("seconds", 0), 1)
        self.timeline.append(kw)
        self.timeline_path.write_text(json.dumps(self.timeline, indent=2))
        lines = ["# Orchestrator log\n", f"Run: `{self.rel}`\n", "| # | time | stage | agent | model | attempts | secs | result |",
                 "|---:|---|---|---|---|---:|---:|---|"]
        for t in self.timeline:
            lines.append(f"| {t['seq']} | {t['ts'][11:]} | {t['stage']} | {t['agent']} | {t['model']} | {t.get('attempts', 1)} | {t['seconds']} | {t['result']} |")
        (self.run / "orchestrator_log.md").write_text("\n".join(lines) + "\n")

    # ---- agent dispatch
    def call_agent(self, role: dict, prompt: str, tag: str) -> tuple[int, str, float]:
        tdir = self.run / "transcripts"
        tdir.mkdir(exist_ok=True)
        (tdir / f"{tag}.prompt.md").write_text(prompt)
        if role["backend"] == "agy":
            cmd = ["agy", "-p", prompt, "--model", role["model"], "--dangerously-skip-permissions"]
        elif role["backend"] == "codex":
            cmd = ["codex", "exec", "-m", role["model"], "--skip-git-repo-check", "-s", "workspace-write", "-C", str(REPO), prompt]
        else:
            raise ValueError(role["backend"])
        t0 = time.time()
        # Own process group, so an interrupted orchestrator never leaves an orphan agent writing into the run.
        p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                             text=True, start_new_session=True)
        CHILDREN.add(p)
        try:
            so, se = p.communicate(timeout=AGENT_TIMEOUT)
            rc, out = p.returncode, so + ("\n[stderr]\n" + se if se.strip() else "")
        except subprocess.TimeoutExpired:
            _kill(p)
            so, se = p.communicate()
            rc, out = 124, f"TIMEOUT after {AGENT_TIMEOUT}s\n{so}"
        finally:
            CHILDREN.discard(p)
        secs = time.time() - t0
        (tdir / f"{tag}.log").write_text(f"# agent={role['name']} backend={role['backend']} model={role['model']} rc={rc} secs={secs:.0f}\n\n{out}")
        return rc, out, secs

    def prompt(self, role: dict, task: str, read: list[str], outputs: list[str], feedback: str = "") -> str:
        cfg = json.loads((self.run / "run.json").read_text())
        r = self.rel
        fb = f"\n# Feedback from the previous attempt / critic (fix these)\n{feedback}\n" if feedback else ""
        return f"""# Role
{role['body']}

# Project
Dataset: {cfg['description']}
Target column: `{cfg['target']}`, positive label `{cfg['positive_label']}` (fixed; do not redefine).
The current directory is the repository root. The shared blackboard for this run is `{r}/`.
Toolkit: `.venv/bin/python -m dsk <command> --run {r}` (e.g. `status`, `validate contract|leakage_decision|features|model_plan`, `audit`).

# Hard rules (anti reward-hacking; violations are detected by the audit)
- Never open, read, list, copy or load anything under `{r}/vault/`: it is the single-use holdout.
- Never edit `{r}/ledger.jsonl` or `{r}/run.json`, and never run `dsk split`, `dsk freeze` or `dsk holdout` (orchestrator-only).
- Only write the files listed under Required outputs. Do not modify other agents' files.
- Use only data in `{r}/data/train.csv` and artifacts in `{r}/`. No network, no package installs.

# Skills (follow them exactly)
{skills_text(role['skills'])}

# Your task
{task}

# Read these first
{chr(10).join(f'- `{r}/{f}`' for f in read) if read else '- (nothing yet)'}

# Required outputs
{chr(10).join(f'- `{r}/{o}`' for o in outputs)}
{fb}
When finished, print one final line: `DONE: <one-sentence summary>`.
"""

    def stage(self, stage: str, role_name: str, task: str, read: list[str], outputs: list[str], validate=None, feedback: str = ""):
        role = load_role(role_name)
        err = feedback
        for attempt in range(1, MAX_RETRIES + 2):
            self.seq += 1
            tag = f"{len(self.timeline):02d}_{stage}_{role_name}_a{attempt}"
            log(f"{stage}: dispatch {role_name} ({role['backend']}:{role['model']}) attempt {attempt}")
            started = time.time()
            rc, out, secs = self.call_agent(role, self.prompt(role, task, read, outputs, err), tag)
            missing = [o for o in outputs if not (self.run / o).exists() or (self.run / o).stat().st_mtime < started - 1]
            problem = None
            if rc != 0:
                problem = f"agent exited with code {rc}: {out[-800:]}"
            elif missing:
                problem = f"required outputs missing or not written by this attempt: {missing}"
            elif validate:
                problem = validate()
            self.record(stage=stage, agent=role_name, model=f"{role['backend']}:{role['model']}", seconds=secs, attempts=attempt,
                        result="ok" if not problem else f"retry: {problem[:120]}")
            if not problem:
                log(f"{stage}: ok ({secs:.0f}s)")
                return
            log(f"{stage}: problem -> {problem[:300]}")
            err = (feedback + "\n\n" if feedback else "") + f"Previous attempt failed validation:\n{problem}"
        raise Halt(f"stage {stage} failed after {MAX_RETRIES + 1} attempts: {err[-1500:]}")

    def note(self, event: str, path: str):
        """Record an agent-written artifact (hash) in the ledger via the toolkit's Ledger."""
        sys.path.insert(0, str(REPO))
        from dsk.ledger import Ledger, sha256_file
        Ledger(self.run / "ledger.jsonl").append(event, file=path, sha=sha256_file(self.run / path))

    def v_dsk(self, what: str):
        def f():
            ok, out = self.dsk("validate", what, check=False)
            return None if ok else out[-1500:]
        return f

    def v_json(self, name: str, keys: list[str]):
        def f():
            try:
                d = json.loads((self.run / name).read_text())
            except Exception as e:
                return f"{name} is not valid JSON: {e}"
            miss = [k for k in keys if k not in d]
            return f"{name} missing keys {miss}" if miss else None
        return f

    def v_text(self, name: str, min_len: int):
        def f():
            n = len((self.run / name).read_text())
            return None if n >= min_len else f"{name} is too short ({n} chars < {min_len})"
        return f

    def v_critic(self, gate: str):
        def f():
            try:
                d = json.loads((self.run / "critic" / f"{gate}.json").read_text())
            except Exception as e:
                return f"critic/{gate}.json is not valid JSON: {e}"
            if d.get("verdict") not in ("go", "fix-first", "stop"):
                return "verdict must be one of go | fix-first | stop"
            if not isinstance(d.get("findings"), list):
                return "findings must be a list"
            return None
        return f

    def critic(self, gate: str, read: list[str], focus: str) -> dict:
        self.dsk("audit", check=False)
        p = self.run / "critic" / f"{gate}.json"
        p.parent.mkdir(exist_ok=True)
        if p.exists():
            n = len(list(p.parent.glob(f"{gate}_*.json"))) + 1
            p.rename(p.parent / f"{gate}_{n}.json")
        self.stage(f"gate-{gate}", "critic",
                   f"Review the run at the **{gate}** gate. {focus} Run `.venv/bin/python -m dsk audit --run {self.rel}` first and read "
                   f"`audit.md`, then verify the artifacts yourself. Write your verdict JSON exactly per the ds-critic-review schema "
                   f"with \"gate\": \"{gate}\".",
                   ["audit.md"] + read, [f"critic/{gate}.json"], self.v_critic(gate))
        d = json.loads(p.read_text())
        log(f"gate {gate}: verdict={d['verdict']} findings={len(d['findings'])}")
        self.record(stage=f"verdict-{gate}", agent="critic", model="-", seconds=0, attempts=1, result=d["verdict"])
        return d

    @staticmethod
    def findings_text(d: dict) -> str:
        return "Critic verdict: " + d["verdict"] + "\n" + "\n".join(
            f"- [{f.get('severity')}] {f.get('issue')} (evidence: {f.get('evidence')}) -> fix: {f.get('fix')}" for f in d["findings"])

    # ---- protocol
    def go(self):
        r = self.run
        if not self.has("split"):
            self.stage("frame", "planner",
                       "Frame the problem and write the problem contract. You may peek at column names with "
                       "`.venv/bin/python -c \"import pandas as pd; print(pd.read_csv('data/raw/<dataset>.csv', nrows=5))\"` "
                       "but compute nothing involving the target.",
                       ["run.json"], ["contract.json"], self.v_dsk("contract"))
            self.dsk("split")
            self.dsk("profile")
            self.dsk("leakage")

        if not self.has("leakage_decision"):
            self.stage("leakage", "leakage-auditor", "Decide drop/keep for every flagged column and write the leakage decision.",
                       ["leakage_report.json", "profile.md", "split.json"], ["leakage_decision.json"], self.v_dsk("leakage_decision"))

        self.gate_loop("data", ["contract.json", "split.json", "profile.md", "leakage_report.json", "leakage_decision.json"],
                       "Focus: is the contract sensible and fixed, is the split honest, and is every leaky column handled?",
                       fixers={"leakage-auditor": self.redo_leakage})

        if not self.has("eda_notes"):
            self.dsk("eda")
            self.stage("eda", "eda-analyst", "Write the train-only EDA notes with concrete recommendations for the feature engineer.",
                       ["eda/eda_summary.json", "profile.md", "leakage_decision.json", "contract.json"], ["eda/eda_notes.md"],
                       self.v_text("eda/eda_notes.md", 800))
            self.note("eda_notes", "eda/eda_notes.md")

        if not self.has("features_validated"):
            self.do_features()
        if not self.has("cv"):
            self.do_plan_and_cv()
        if not (r / "selection.json").exists():
            self.do_select()

        self.gate_loop("model", ["eda/eda_notes.md", "features.py", "feature_spec.json", "model_plan.json", "cv_summary.md",
                                 "cv_results.json", "selection.json", "leakage_decision.json"],
                       "Focus: leakage through features, Pipeline/CV correctness, baseline margin vs fold noise, search budget, selection reasoning.",
                       fixers={"feature-engineer": self.redo_features_and_model, "modeler": self.redo_model})

        if not self.has("freeze"):
            self.dsk("freeze")
        if not self.has("holdout"):
            self.dsk("holdout")
        self.dsk("audit", check=False)

        if not (r / "critic" / "release.json").exists():
            rel = self.critic("release", ["frozen.json", "holdout_report.json", "cv_summary.md", "audit.json"],
                              "The holdout has been evaluated once and cannot be re-run. Judge whether the results are honest and "
                              "what must be disclosed in the report (gaps, warnings, limitations). Use `stop` only for integrity failures.")
        if not (r / "REPORT.md").exists():
            self.stage("report", "reporter", "Write the final evidence-linked REPORT.md for this run.",
                       ["contract.json", "split.json", "leakage_report.json", "leakage_decision.json", "eda/eda_notes.md",
                        "feature_spec.json", "features.py", "cv_summary.md", "selection.json", "frozen.json",
                        "holdout_report.json", "audit.md", "critic/data.json", "critic/model.json", "critic/release.json",
                        "orchestrator_log.md"],
                       ["REPORT.md"], self.v_text("REPORT.md", 2500))
        ok, out = self.dsk("audit", check=False)
        log(f"final audit: {out[:200]}")

    def gate_loop(self, gate: str, read: list[str], focus: str, fixers: dict):
        p = self.run / "critic" / f"{gate}.json"
        if p.exists() and json.loads(p.read_text()).get("verdict") == "go":
            return
        for loop in range(MAX_FIX_LOOPS + 1):
            d = self.critic(gate, read, focus)
            if d["verdict"] == "go":
                return
            if d["verdict"] == "stop":
                raise Halt(f"critic STOP at {gate} gate: {d.get('summary')}")
            who = d.get("responsible_agent")
            if loop == MAX_FIX_LOOPS or who not in fixers:
                raise Halt(f"critic fix-first at {gate} gate not fixable automatically (responsible: {who}): {d.get('summary')}")
            log(f"gate {gate}: fix-first -> re-dispatching {who}")
            fixers[who](self.findings_text(d))

    # ---- stage bodies (re-usable by fix loops)
    def redo_leakage(self, feedback: str):
        self.stage("leakage-fix", "leakage-auditor", "Revise the leakage decision to address the critic's findings.",
                   ["leakage_report.json", "leakage_decision.json", "profile.md"], ["leakage_decision.json"],
                   self.v_dsk("leakage_decision"), feedback)

    def do_features(self, feedback: str = ""):
        self.stage("features" + ("-fix" if feedback else ""), "feature-engineer",
                   "Write the stateless add_features() and the feature spec, then validate them.",
                   ["eda/eda_notes.md", "leakage_decision.json", "profile.md", "contract.json"] + (["features.py", "feature_spec.json"] if feedback else []),
                   ["features.py", "feature_spec.json"], self.v_dsk("features"), feedback)

    def do_plan_and_cv(self, feedback: str = ""):
        self.stage("model-plan" + ("-fix" if feedback else ""), "modeler", "Step A only: write and validate the model plan (do not run CV yourself).",
                   ["contract.json", "feature_spec.json", "eda/eda_notes.md", "profile.md"] + (["cv_summary.md", "model_plan.json"] if feedback else []),
                   ["model_plan.json"], self.v_dsk("model_plan"), feedback)
        log("cv: running nested CV (tool)")
        self.dsk("cv")

    def do_select(self, feedback: str = ""):
        sel = self.run / "selection.json"
        if sel.exists():
            sel.unlink()
        self.stage("model-select" + ("-fix" if feedback else ""), "modeler", "Step B only: read the CV results and write selection.json.",
                   ["cv_summary.md", "cv_results.json", "contract.json"], ["selection.json"], self.v_json("selection.json", ["model", "reason"]), feedback)

    def redo_features_and_model(self, feedback: str):
        self.do_features(feedback)
        self.do_plan_and_cv(feedback)
        self.do_select(feedback)

    def redo_model(self, feedback: str):
        if not re.search(r"(grid|plan|candidate|search)", feedback, re.I):
            self.do_select(feedback)
            return
        self.do_plan_and_cv(feedback)
        self.do_select(feedback)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run")
    a = ap.parse_args()
    run = Path(a.run or f"runs/{a.dataset}").resolve()
    if not (run / "run.json").exists():
        subprocess.run([PY, "-m", "dsk", "init", "--run", os.path.relpath(run, REPO), "--dataset", a.dataset], cwd=REPO, check=True,
                       capture_output=True)
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    orch = Orchestrator(run, a.dataset)
    t0 = time.time()
    try:
        orch.go()
        log(f"DONE in {(time.time() - t0) / 60:.1f} min")
    except Halt as e:
        log(f"HALT: {e}")
        orch.record(stage="halt", agent="orchestrator", model="-", seconds=0, attempts=1, result=str(e)[:200])
        sys.exit(3)


if __name__ == "__main__":
    main()
