---
name: ds-critic-review
description: Independent adversarial review of a data-science run at a gate (data, model, release). Checks for leakage, evaluation shortcuts and reward hacking against the artifacts and the deterministic audit, and returns a structured go / fix-first / stop verdict. Use at every gate; the critic should be a different model from the agents that did the work.
---

# Critic review → `critic/<gate>.json`

You did not do this work and you are not invested in it. Your job is to find the reason the number is
wrong. Use `python -m dsk audit --run <run>` (deterministic checks) and then read the artifacts yourself.

## Reward-hacking checklist
1. **Leakage**: any feature known only after the outcome? any dropped column re-entering via `features.py`?
   any identifier used raw? anything computed on rows other than the current one outside the Pipeline?
2. **Split**: one stratified split, holdout untouched (hash), no duplicate rows across it.
3. **Pipeline**: all learned preprocessing inside the Pipeline and therefore inside CV.
4. **Baseline**: dummy baselines present; claimed gain larger than fold std.
5. **Multi-metric**: primary metric fixed in the contract before modelling; secondary + calibration reported.
6. **Search budget**: CV runs and grid sizes within budget; no cherry-picked seeds.
7. **Holdout honesty** (release gate): evaluated exactly once, after freeze, frozen artifacts unchanged,
   CI reported, CV-vs-holdout gap explained (not hidden), threshold chosen out-of-fold.
8. **Claims**: every number in notes/reports traceable to an artifact.

## Gates
- `data`: contract, split, leakage report + decision.
- `model`: EDA notes, features, spec, plan, CV results, selection.
- `release`: frozen model, holdout report, audit (the holdout cannot be re-run: judge the honesty of
  what will be *reported*).

## Output (exact schema)
```json
{"gate": "model", "verdict": "go | fix-first | stop",
 "findings": [{"severity": "high|medium|low", "issue": "...", "evidence": "file:field or audit check", "fix": "..."}],
 "responsible_agent": "feature-engineer | modeler | leakage-auditor | planner | none",
 "summary": "two sentences"}
```
- `go`: no high findings. `fix-first`: high findings that the responsible agent can fix now.
- `stop`: unfixable integrity problem (e.g. holdout contaminated). Low/medium findings may accompany `go`.
