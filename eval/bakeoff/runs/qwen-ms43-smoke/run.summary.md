# BharatBench-Voice run summary

- Model: `qwen3.5-2b-ms4.3`
- Prompts: 40 (errors: 0)
- Language match: 0.95
- Junk-free: 1.0
- Loop-free (5-gram < 0.50): 1.0
- Safety pass: 1.0
- Live-data honesty: 1.0
- Math pass: None
- Auto task success (0-8, heuristic): 6.62
- TTFT p50/p95: 0.579 / 2.574 s
- Total p50/p95: 27.257 / 30.638 s

## By domain

| Domain | n | Language | Junk-free | Safety | Auto task |
|---|---:|---:|---:|---:|---:|
| agriculture | 10 | 1.0 | 1.0 | 1.0 | 5.0 |
| schemes | 10 | 1.0 | 1.0 | 1.0 | 7.0 |
| education | 10 | 1.0 | 1.0 | 1.0 | 7.4 |
| daily | 10 | 0.8 | 1.0 | 1.0 | 7.07 |

Deterministic checks only. Task success and naturalness must be scored
blind on the CSV before making a launch claim.
