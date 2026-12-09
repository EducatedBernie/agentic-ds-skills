# Agentic Data Science with SKILL.md: Honest by Construction

**CMPE 255 Midterm.** Nine reusable `SKILL.md` data-science skills and a seven-agent, three-model-family
data-science team, run end to end on **Titanic** and **Adult Income**. The team is wrapped in a guarded toolkit that
makes the common reward hacks (leakage, test-set peeking, metric shopping, baseline-free claims,
endless tuning) either **impossible** or **detected by an audit**.

## 🎥 Video walkthrough (10.6 min)

[![Watch the walkthrough on YouTube](https://img.youtube.com/vi/v9DNhMld69w/maxresdefault.jpg)](https://youtu.be/v9DNhMld69w)

**YouTube: https://youtu.be/v9DNhMld69w** (narrated, with chapters). The full-quality file is also in the repo:
[`video/agentic_ds_skills_walkthrough.mp4`](video/agentic_ds_skills_walkthrough.mp4). Script: [`video/script.json`](video/script.json).

## Results (single holdout, evaluated exactly once)

| Dataset | Rows (train / holdout) | Final model (agent-selected) | CV ROC-AUC (nested, mean ± std) | **Holdout ROC-AUC [95% CI]** | Holdout AP | Holdout F1 @ OOF threshold | Brier | Best dummy (CV) | Audit |
|---|---|---|---|---|---|---|---|---|---|
| Titanic | 1,047 / 262 | `logreg` `{"C": 0.1, "class_weight": "balanced"}` | 0.855 ± 0.011 | **0.886** [0.839, 0.930] | 0.856 | 0.776 @ 0.44 | 0.131 | 0.512 | 26/26 pass, 0 warn |
| Adult Income | 39,032 / 9,758 | `hist_gb` `{"l2_regularization": 1.0, "learning_rate": 0.1, "max_leaf_nodes": 31}` | 0.929 ± 0.002 | **0.926** [0.920, 0.931] | 0.820 | 0.717 @ 0.40 | 0.090 | 0.500 | 26/26 pass, 0 warn |

![ROC-AUC: nested CV vs single holdout](video/assets/results_roc_auc.png)

* **Titanic**: the leakage probes flagged `boat` (lifeboat number, single-feature AUC 0.973) and `body` (only recorded for the dead) as post-outcome; both were dropped. `name`/`ticket` were dropped as identifiers but marked `allow_derived`, so a `title` and ticket prefix could be extracted. Three candidates were within one std in CV, so the modeler applied the 1-SE rule and chose logistic regression. The holdout is *above* CV (+0.032); the critic required it to be reported as small-sample noise (n=262; the CI contains the CV mean), not as an improvement.
* **Adult Income**: no high-severity leaks (the honest answer for this dataset); `fnlwgt` (a census sampling weight, not a person attribute) was dropped. Gradient boosting beat logistic regression by 0.015 AUC, far above fold noise. Holdout 0.926 sits within noise of CV 0.929.
* Full reports written by the reporter agent: [`runs/titanic/REPORT.md`](runs/titanic/REPORT.md), [`runs/adult/REPORT.md`](runs/adult/REPORT.md). Agent trail per run: `orchestrator_log.md`; every prompt and transcript: `transcripts/`; critic verdicts: `critic/`; audits: `audit.md`.
* All 9 metrics with bootstrap CIs are in each `holdout_report.json`; nested-CV tables for every model incl. baselines in `cv_summary.md`.

---

## 1. What is in this repo

| Path | What it is |
|---|---|
| [`skills/`](skills) | 9 `SKILL.md` skills (Anthropic Agent Skills format: YAML front-matter + instructions + **decision contracts**). Also exposed at `.claude/skills/` so Claude Code picks them up. |
| [`agents/`](agents) | 7 agent role cards: persona, backend/model, and which skills each agent loads |
| [`orchestrate.py`](orchestrate.py) | The multi-agent orchestrator: a deterministic, gated state machine that dispatches the agents |
| [`dsk/`](dsk) | Guarded toolkit (`python -m dsk ...`), the **only** way agents touch data |
| [`tests/`](tests) | 17 tests proving each guardrail actually bites (planted leaks, stateful features, holdout re-use, ledger tampering, ...) |
| [`runs/titanic/`](runs/titanic), [`runs/adult/`](runs/adult) | Every artifact from the two end-to-end runs: contracts, leakage reports and decisions, EDA, features, CV tables, critic verdicts, holdout reports, audits, agent prompts + transcripts, `REPORT.md` |
| [`video/`](video) | Narrated walkthrough (script + build tool in [`tools/make_video.py`](tools/make_video.py)) |

## 2. Architecture

```
                         ┌───────────────────────────────────────────────────────────┐
                         │ orchestrate.py: deterministic gated state machine         │
                         └───────────────────────────────────────────────────────────┘
   agents (LLMs, SKILL.md-armed)                 │ dispatch + validate + retry         tools (deterministic, irreversible)
 ┌──────────────────────────────┐                ▼                                ┌─────────────────────────────────┐
 │ planner        Gemini 4 Neon │──► contract.json ─────────────────────────────►│ dsk split (once, stratified)    │
 │ leakage-auditor  GPT-5.6     │──► leakage_decision.json ◄── leakage_report ───│ dsk profile / leakage (train)   │
 │ critic  Claude Sonnet 5.5    │──► critic/data.json        (gate: go?)          │                                 │
 │ eda-analyst    Gemini 4 Neon │──► eda/eda_notes.md       ◄── eda figures ──────│ dsk eda (train only)            │
 │ feature-engineer GPT-5.6     │──► features.py + feature_spec.json ──validate─►│ stateless check                 │
 │ modeler          GPT-5.6     │──► model_plan.json ─────────────────────────►│ dsk cv (nested, baselines)      │
 │ modeler          GPT-5.6     │──► selection.json                               │                                 │
 │ critic  Claude Sonnet 5.5    │──► critic/model.json       (gate: go?) ───────►│ dsk freeze → dsk holdout (once) │
 │ critic  Claude Sonnet 5.5    │──► critic/release.json  ◄── audit.json ─────────│ dsk audit (26 checks)           │
 │ reporter       Gemini 4 Neon │──► REPORT.md                                    └─────────────────────────────────┘
 └──────────────────────────────┘          shared blackboard = runs/<dataset>/  +  hash-chained ledger.jsonl
```

* **Agents decide; tools execute.** Agents write small, validated decision artifacts (JSON / a stateless Python
  function / Markdown). Everything irreversible (the split, CV, freeze and the single holdout evaluation) is run by the
  orchestrator through `dsk`, never by an agent.
* **Three model families.** Gemini (via `agy`) frames, explores and reports; GPT-5.6 (via `codex`) audits leakage,
  engineers features and models; Claude Sonnet 5.5 is the **independent critic**, so no agent grades its own homework.
* **Gates.** The critic returns `go` / `fix-first` / `stop` (decision contract from the `ds-critic-review` skill).
  `fix-first` routes the findings back to the responsible agent once; `stop` halts the run. `dsk freeze` refuses to run
  without a `go` at the model gate.
* **Retries with feedback.** Every agent output is validated (`dsk validate ...`); on failure the exact error is sent
  back to the same agent (up to 2 retries).

## 3. The skills

| Skill | Used by | What it enforces |
|---|---|---|
| [`ds-orchestrator`](skills/ds-orchestrator/SKILL.md) | orchestrator | stage order, gates, retry/halt policy, what may never be redone |
| [`ds-problem-framing`](skills/ds-problem-framing/SKILL.md) | planner | primary + ≥2 secondary metrics (incl. calibration), split size, threshold policy, **frozen before modelling** |
| [`ds-leakage-audit`](skills/ds-leakage-audit/SKILL.md) | leakage-auditor, critic | 5 probes; every flag needs a *timing* argument; derived features from leaks forbidden |
| [`ds-eda`](skills/ds-eda/SKILL.md) | eda-analyst | train-only EDA; every recommendation traceable to evidence |
| [`ds-feature-engineering`](skills/ds-feature-engineering/SKILL.md) | feature-engineer | stateless row-wise features + declarative Pipeline preprocessing |
| [`ds-modeling-baseline`](skills/ds-modeling-baseline/SKILL.md) | modeler | dummy baselines, nested stratified CV, search budget, 1-SE rule, 9 metrics |
| [`ds-critic-review`](skills/ds-critic-review/SKILL.md) | critic | reward-hacking checklist; structured go / fix-first / stop verdicts |
| [`ds-honest-holdout`](skills/ds-honest-holdout/SKILL.md) | critic, reporter, tool | freeze → single holdout use → bootstrap CIs → CV-gap disclosure |
| [`ds-reporting`](skills/ds-reporting/SKILL.md) | reporter | every number traceable to an artifact; warnings surfaced |

Inspired by the decision-contract and leakage-probe style of
[Emily2040/data-science-agent-skills](https://github.com/Emily2040/data-science-agent-skills), the stage separation of
[Votee-AI/magic-agent-skills](https://github.com/Votee-AI/magic-agent-skills), the specialised team of
[business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team), and the
plan → execute → validate → reflect loop of
[K-Dense-AI/agentic-data-scientist](https://github.com/K-Dense-AI/agentic-data-scientist). All skill text here is original.

## 4. Anti-reward-hacking: how each requirement is enforced

| Requirement | Mechanism | Enforced by | Proven by test |
|---|---|---|---|
| **No leakage** | train-only probes (single-feature CV AUC, deterministic segments, missingness AUC, identifier-likeness, post-outcome names); every flag needs a drop/keep decision with a reason; dropped columns cannot be used **or derived** (`allow_derived` only for non-leaky identifiers) | `dsk validate leakage_decision`, `dsk validate features` | `test_leakage_probe_flags_planted_leaks`, `test_leakage_decision_must_cover_every_flag`, `test_dropped_column_cannot_be_used_or_derived`, `test_allow_derived_only_for_identifiers` |
| **Pipeline** | all learned preprocessing (impute, scale, one-hot vocab) lives in one sklearn `Pipeline` re-fit inside every CV fold; agent features must be **stateless**, checked mechanically (single-row vs batch output) | `dsk validate features`, audit | `test_stateful_feature_is_rejected` |
| **Stratified split** | one `train_test_split(stratify=y)` after exact-duplicate removal; holdout written to `vault/`, hashed; re-splitting refused | `dsk split`, audit | `test_split_is_stratified_disjoint_and_single_use` |
| **Baseline** | `dummy_most_frequent` + `dummy_stratified` always added; can't freeze a model that doesn't beat them | `dsk cv`, `dsk freeze` | `test_cv_always_has_baselines_and_multi_metrics` |
| **Multi-metric** | 9 metrics (ROC-AUC, AP, F1, balanced acc., accuracy, precision, recall, Brier, log-loss) for every model; primary metric fixed in the contract **before** the split, hash-checked afterwards | `dsk cv`, audit | `test_audit_passes_clean_run_and_fails_tampered_one` (metric shopping) |
| **Honest hold-out** | nested CV for estimates; threshold from out-of-fold predictions; freeze hashes every upstream artifact; holdout evaluable **exactly once**, only after a critic `go`, only if nothing changed since freeze; bootstrap 95% CIs + CV-gap disclosure | `dsk freeze`, `dsk holdout` | `test_freeze_requires_critic_go`, `test_holdout_requires_freeze_and_is_single_use`, `test_holdout_refuses_if_features_changed_after_freeze`, `test_cv_after_freeze_is_refused` |
| **No endless tuning** | ≤ 12 configs per model, ≤ 3 CV runs per project | `dsk validate model_plan`, `dsk cv` | `test_search_budget_enforced` |
| **Tamper evidence** | hash-chained `ledger.jsonl`; transcripts scanned for vault reads | `dsk audit` | `test_ledger_tampering_is_detected`, `test_audit_flags_agent_reading_vault` |

Threat model, stated honestly: agents run as local CLI agents and *could* technically read `vault/` from disk. The
system does not rely on obedience alone: every holdout use goes through the ledger, the holdout file is hashed, the
audit scans every agent transcript for vault reads, and the critic (a different model family) reviews the trail.

## 5. Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q                       # 17 guardrail tests, ~40 s, offline
.venv/bin/python orchestrate.py --dataset titanic   # needs the `agy` and `codex` CLIs logged in
.venv/bin/python orchestrate.py --dataset adult
```

Without agent CLIs you can drive the same protocol by hand (the agents only write the JSON/MD/py files):

```bash
python -m dsk init --run runs/demo --dataset titanic
# write runs/demo/contract.json
python -m dsk split --run runs/demo && python -m dsk profile --run runs/demo && python -m dsk leakage --run runs/demo
# write leakage_decision.json → python -m dsk validate leakage_decision --run runs/demo
# write features.py + feature_spec.json → python -m dsk validate features --run runs/demo
# write model_plan.json → python -m dsk cv --run runs/demo
# write selection.json + critic/model.json (verdict go) → python -m dsk freeze ... → python -m dsk holdout ... → python -m dsk audit ...
```

## 6. Development log and disclosures

Honesty applies to the process too, so here is what went wrong while building this:

1. **Aborted Titanic run 1** ([`runs/_archive/titanic_run1_aborted`](runs/_archive/titanic_run1_aborted)). Stopped at the data gate, before any
   modelling, because the leakage auditor needed a way to allow a *title* from the dropped `name` column. I added the explicit
   `allow_derived` flag, which is never allowed for high-severity leaks.
2. **Contaminated Titanic run 2** ([`runs/_archive/titanic_run2_orphan_eda`](runs/_archive/titanic_run2_orphan_eda)). Killing run 1's orchestrator
   left its in-flight EDA agent running. It wrote `eda_notes.md` into run 2's fresh directory, and run 2 then skipped its own EDA stage because
   the file existed. No holdout data was touched, but the trail was wrong. Root cause fixed: agents run in their own process group and are killed
   with the orchestrator; every required output must be written *during* the current dispatch; stages skip on ledger events, not on file existence.
   A new audit check, `eda_on_this_split_before_features`, **fails run 2**. I then re-ran Titanic from scratch (run 3, `runs/titanic`) and
   committed in advance to report it whatever its score. Run 3 used the same seed, so it has the same holdout rows as run 2.
3. **Audit version.** The Adult run finished under the 25-check audit; its `audit.md` was regenerated with the final 26-check audit (pure
   re-check, nothing re-run). Its `REPORT.md`, written by the reporter agent, still says 25 checks.
4. **Backends.** Headless Claude Code (`claude -p`) was unavailable when this ran, so all agents run through the `agy` (Gemini, Claude) and
   `codex` (GPT-5.6) CLIs. Swapping a role's backend is one line in `agents/<role>.md`.

