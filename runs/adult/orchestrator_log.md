# Orchestrator log

Run: `runs/adult`

| # | time | stage | agent | model | attempts | secs | result |
|---:|---|---|---|---|---:|---:|---|
| 0 | 16:19:37 | tool:validate contract | dsk | deterministic | 1 | 2.5 | ok |
| 1 | 16:19:37 | frame | planner | agy:Gemini 4 Neon (Medium) | 1 | 50.4 | ok |
| 2 | 16:19:40 | tool:split | dsk | deterministic | 1 | 3.3 | ok |
| 3 | 16:19:45 | tool:profile | dsk | deterministic | 1 | 4.4 | ok |
| 4 | 16:19:49 | tool:leakage | dsk | deterministic | 1 | 3.9 | ok |
| 5 | 16:20:30 | tool:validate leakage_decision | dsk | deterministic | 1 | 4.1 | ok |
| 6 | 16:20:30 | leakage | leakage-auditor | codex:gpt-5.6-sol | 1 | 37.0 | ok |
| 7 | 16:20:34 | tool:audit | dsk | deterministic | 1 | 4.3 | ok |
| 8 | 16:20:55 | gate-data | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 20.5 | ok |
| 9 | 16:20:55 | verdict-data | critic | - | 1 | 0 | go |
| 10 | 16:20:57 | tool:eda | dsk | deterministic | 1 | 2.6 | ok |
| 11 | 16:22:31 | eda | eda-analyst | agy:Gemini 4 Neon (Medium) | 1 | 93.6 | ok |
| 12 | 16:24:01 | tool:validate features | dsk | deterministic | 1 | 2.6 | ok |
| 13 | 16:24:01 | features | feature-engineer | codex:gpt-5.6-sol | 1 | 87.2 | ok |
| 14 | 16:24:57 | tool:validate model_plan | dsk | deterministic | 1 | 4.4 | ok |
| 15 | 16:24:57 | model-plan | modeler | codex:gpt-5.6-sol | 1 | 52.2 | ok |
| 16 | 16:26:12 | tool:cv | dsk | deterministic | 1 | 74.6 | ok |
| 17 | 16:26:43 | model-select | modeler | codex:gpt-5.6-sol | 1 | 31.0 | ok |
| 18 | 16:26:47 | tool:audit | dsk | deterministic | 1 | 3.9 | ok |
| 19 | 16:27:14 | gate-model | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 27.2 | ok |
| 20 | 16:27:14 | verdict-model | critic | - | 1 | 0 | go |
| 21 | 16:27:38 | tool:freeze | dsk | deterministic | 1 | 24.5 | ok |
| 22 | 16:27:53 | tool:holdout | dsk | deterministic | 1 | 14.9 | ok |
| 23 | 16:27:57 | tool:audit | dsk | deterministic | 1 | 3.6 | ok |
| 24 | 16:28:00 | tool:audit | dsk | deterministic | 1 | 3.3 | ok |
| 25 | 16:28:23 | gate-release | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 22.8 | ok |
| 26 | 16:28:23 | verdict-release | critic | - | 1 | 0 | go |
| 27 | 16:30:29 | report | reporter | agy:Gemini 4 Neon (Medium) | 1 | 125.9 | ok |
| 28 | 16:30:33 | tool:audit | dsk | deterministic | 1 | 3.9 | ok |
