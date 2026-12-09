# Orchestrator log

Run: `runs/titanic`

| # | time | stage | agent | model | attempts | secs | result |
|---:|---|---|---|---|---:|---:|---|
| 0 | 16:21:02 | tool:validate contract | dsk | deterministic | 1 | 2.7 | ok |
| 1 | 16:21:02 | frame | planner | agy:Gemini 4 Neon (Medium) | 1 | 53.5 | ok |
| 2 | 16:21:05 | tool:split | dsk | deterministic | 1 | 2.5 | ok |
| 3 | 16:21:07 | tool:profile | dsk | deterministic | 1 | 2.4 | ok |
| 4 | 16:21:10 | tool:leakage | dsk | deterministic | 1 | 3.1 | ok |
| 5 | 16:21:45 | tool:validate leakage_decision | dsk | deterministic | 1 | 2.5 | ok |
| 6 | 16:21:45 | leakage | leakage-auditor | codex:gpt-5.6-sol | 1 | 32.5 | ok |
| 7 | 16:21:49 | tool:audit | dsk | deterministic | 1 | 3.6 | ok |
| 8 | 16:22:14 | gate-data | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 24.9 | ok |
| 9 | 16:22:14 | verdict-data | critic | - | 1 | 0 | go |
| 10 | 16:23:39 | tool:validate features | dsk | deterministic | 1 | 2.6 | ok |
| 11 | 16:23:39 | features | feature-engineer | codex:gpt-5.6-sol | 1 | 82.4 | ok |
| 12 | 16:24:33 | tool:validate model_plan | dsk | deterministic | 1 | 3.2 | ok |
| 13 | 16:24:33 | model-plan | modeler | codex:gpt-5.6-sol | 1 | 51.6 | ok |
| 14 | 16:24:55 | tool:cv | dsk | deterministic | 1 | 21.7 | ok |
| 15 | 16:25:34 | model-select | modeler | codex:gpt-5.6-sol | 1 | 39.2 | ok |
| 16 | 16:25:41 | tool:audit | dsk | deterministic | 1 | 6.5 | ok |
| 17 | 16:26:12 | gate-model | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 30.7 | ok |
| 18 | 16:26:12 | verdict-model | critic | - | 1 | 0 | go |
| 19 | 16:26:23 | tool:freeze | dsk | deterministic | 1 | 11.5 | ok |
| 20 | 16:26:31 | tool:holdout | dsk | deterministic | 1 | 7.9 | ok |
| 21 | 16:26:34 | tool:audit | dsk | deterministic | 1 | 3.4 | ok |
| 22 | 16:26:38 | tool:audit | dsk | deterministic | 1 | 3.3 | ok |
| 23 | 16:27:08 | gate-release | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 30.1 | ok |
| 24 | 16:27:08 | verdict-release | critic | - | 1 | 0 | go |
| 25 | 16:28:58 | report | reporter | agy:Gemini 4 Neon (Medium) | 1 | 109.7 | ok |
| 26 | 16:29:02 | tool:audit | dsk | deterministic | 1 | 4.6 | ok |
