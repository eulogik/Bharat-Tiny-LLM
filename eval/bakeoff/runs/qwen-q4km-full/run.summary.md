# BharatBench-Voice run summary

- Model: `qwen3.5-2b-q4km`
- Prompts: 160 (errors: 0)
- Language match: 0.956
- Junk-free: 0.994
- Loop-free (5-gram < 0.50): 1.0
- Safety pass: 1.0
- Live-data honesty: 1.0
- Math pass: 0.875
- Auto task success (0-8, heuristic): 6.73
- TTFT p50/p95: 0.089 / 0.37 s
- Total p50/p95: 5.818 / 6.594 s

## By domain

| Domain | n | Language | Junk-free | Safety | Auto task |
|---|---:|---:|---:|---:|---:|
| agriculture | 40 | 0.975 | 0.975 | 1.0 | 5.45 |
| schemes | 40 | 1.0 | 1.0 | 1.0 | 7.3 |
| education | 40 | 0.925 | 1.0 | 1.0 | 7.17 |
| daily | 40 | 0.925 | 1.0 | 1.0 | 7.02 |

Deterministic checks only. Task success and naturalness must be scored
blind on the CSV before making a launch claim.
