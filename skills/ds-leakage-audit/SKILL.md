---
name: ds-leakage-audit
description: Find and neutralise target leakage before modelling. Interprets train-only leakage probes (single-feature AUC, deterministic segments, missingness signal, identifier-likeness, post-outcome names) and records an explicit drop/keep decision for every flagged column. Use after the split and before any feature engineering or model fitting.
---

# Leakage audit → `leakage_decision.json`

Leakage = information in a feature that would not exist at prediction time, or that encodes the label.
It is the most common way an "agentic" pipeline reward-hacks: the score goes up, the model is useless.

## Probes (`python -m dsk leakage --run <run>` → `leakage_report.json`, training split only)
| probe | high-severity trigger | typical cause |
|---|---|---|
| single-feature CV AUC | ≥ 0.90 | feature recorded after the outcome |
| deterministic segment | a value/missingness covering ≥3% of rows with ≥99.5% one class | outcome-dependent field (e.g. only filled for the dead) |
| missingness AUC | ≥ 0.85 | field only populated after the event |
| identifier-like | unique ratio > 0.5 (medium) | memorisation; doesn't generalise |
| suspicious name | regex on post-outcome words (medium) | `*_after`, `outcome`, `refund`, ... |

## Procedure
1. Run the probe (if not already run) and read `leakage_report.json` and `profile.md`.
2. For **each** high or medium flag ask the timing question: *"At the moment we would make the
   prediction, would this value already be known?"* Use domain knowledge, write it down.
3. High severity → **drop**, unless you can state concretely why it is known at prediction time.
4. Identifiers → drop the raw column. If it hides real *pre-outcome* signal (e.g. a title inside a name),
   add `"allow_derived": true` to that drop entry so the feature engineer may extract it with a
   **stateless** row-wise rule. `allow_derived` is refused for high-severity leaks: a feature derived
   from a post-outcome column is still post-outcome.
5. Also look at the low-severity rows: anything whose *meaning* is post-outcome must go even if its AUC is low.
6. Write:
```json
{"drop": [{"column": "boat", "reason": "lifeboat number is assigned during the sinking: post-outcome"},
          {"column": "name", "reason": "unique identifier; title inside it is known at boarding", "allow_derived": true}],
 "keep": [{"column": "pclass", "reason": "ticket class is known at boarding"}]}
```
7. `python -m dsk validate leakage_decision --run <run>` must pass (every flag decided, reasons given).

## Decision contract
- **go**: every flag decided with a timing argument; no high-severity column kept without proof.
- **fix-first**: a high-severity column kept "because it helps"; a reason that is about accuracy, not timing.
- **stop**: the label itself (or a 1:1 proxy) is in the features and cannot be removed.
