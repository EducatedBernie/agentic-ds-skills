# Orchestrator log

Run: `runs/titanic`

| # | time | stage | agent | model | attempts | secs | result |
|---:|---|---|---|---|---:|---:|---|
| 0 | 16:17:52 | tool:validate contract | dsk | deterministic | 1 | 2.5 | ok |
| 1 | 16:17:52 | frame | planner | agy:Gemini 4 Neon (Medium) | 1 | 39.9 | ok |
| 2 | 16:17:54 | tool:split | dsk | deterministic | 1 | 2.6 | ok |
| 3 | 16:17:57 | tool:profile | dsk | deterministic | 1 | 2.4 | ok |
| 4 | 16:18:00 | tool:leakage | dsk | deterministic | 1 | 3.1 | ok |
| 5 | 16:18:45 | tool:validate leakage_decision | dsk | deterministic | 1 | 2.6 | ok |
| 6 | 16:18:45 | leakage | leakage-auditor | codex:gpt-5.6-sol | 1 | 42.7 | ok |
| 7 | 16:18:48 | tool:audit | dsk | deterministic | 1 | 3.4 | ok |
| 8 | 16:19:07 | gate-data | critic | agy:Claude Sonnet 5.5 (Medium) | 1 | 19.1 | ok |
| 9 | 16:19:07 | verdict-data | critic | - | 1 | 0 | go |
| 10 | 16:19:10 | tool:eda | dsk | deterministic | 1 | 2.0 | ok |
