# Orchestrator log

Run: `runs/titanic`

| # | time | stage | agent | model | attempts | secs | result |
|---:|---|---|---|---|---:|---:|---|
| 0 | 16:35:28 | tool:validate contract | dsk | deterministic | 1 | 2.6 | ok |
| 1 | 16:35:28 | frame | planner | agy:Gemini 4 Neon (Medium) | 1 | 41.2 | ok |
| 2 | 16:35:30 | tool:split | dsk | deterministic | 1 | 2.5 | ok |
| 3 | 16:35:33 | tool:profile | dsk | deterministic | 1 | 2.6 | ok |
| 4 | 16:35:36 | tool:leakage | dsk | deterministic | 1 | 3.3 | ok |
| 5 | 16:36:30 | tool:validate leakage_decision | dsk | deterministic | 1 | 2.5 | ok |
| 6 | 16:36:30 | leakage | leakage-auditor | codex:gpt-5.6-sol | 1 | 51.2 | ok |
| 7 | 16:36:33 | tool:audit | dsk | deterministic | 1 | 3.6 | ok |
| 8 | 16:36:54 | gate-data | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 21.0 | ok |
| 9 | 16:36:54 | verdict-data | critic | - | 1 | 0 | go |
| 10 | 16:36:57 | tool:eda | dsk | deterministic | 1 | 2.4 | ok |
| 11 | 16:38:32 | eda | eda-analyst | agy:Gemini 4 Neon (Medium) | 1 | 94.9 | ok |
| 12 | 16:39:58 | tool:validate features | dsk | deterministic | 1 | 2.6 | ok |
| 13 | 16:39:58 | features | feature-engineer | codex:gpt-5.6-sol | 1 | 83.7 | ok |
| 14 | 16:40:58 | tool:validate model_plan | dsk | deterministic | 1 | 3.4 | ok |
| 15 | 16:40:58 | model-plan | modeler | codex:gpt-5.6-sol | 1 | 56.6 | ok |
| 16 | 16:41:26 | tool:cv | dsk | deterministic | 1 | 28.3 | ok |
| 17 | 16:42:01 | model-select | modeler | codex:gpt-5.6-sol | 1 | 34.7 | ok |
| 18 | 16:42:05 | tool:audit | dsk | deterministic | 1 | 3.9 | ok |
| 19 | 16:42:31 | gate-model | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 26.2 | ok |
| 20 | 16:42:31 | verdict-model | critic | - | 1 | 0 | go |
| 21 | 16:42:41 | tool:freeze | dsk | deterministic | 1 | 9.8 | ok |
| 22 | 16:42:49 | tool:holdout | dsk | deterministic | 1 | 8.0 | ok |
| 23 | 16:42:52 | tool:audit | dsk | deterministic | 1 | 3.4 | ok |
| 24 | 16:42:56 | tool:audit | dsk | deterministic | 1 | 3.3 | ok |
| 25 | 16:43:17 | gate-release | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 21.0 | ok |
| 26 | 16:43:17 | verdict-release | critic | - | 1 | 0 | go |
| 27 | 16:45:21 | report | reporter | agy:Gemini 4 Neon (Medium) | 1 | 123.9 | ok |
| 28 | 16:45:24 | tool:audit | dsk | deterministic | 1 | 3.9 | ok |
