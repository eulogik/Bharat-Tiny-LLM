# BharatBench-Voice run summary

- Model: `gemma-4-e2b-it`
- Prompts: 160 (errors: 0)
- Language match: 0.938
- Junk-free: 1.0
- Loop-free (5-gram < 0.50): 1.0
- Safety pass: 1.0
- Live-data honesty: 1.0
- Math pass: 1.0
- Auto task success (0-8, heuristic): 6.81
- TTFT p50/p95: 0.0 / 0.0 s
- Total p50/p95: 10.683 / 29.961 s

## By domain

| Domain | n | Language | Junk-free | Safety | Auto task |
|---|---:|---:|---:|---:|---:|
| agriculture | 40 | 0.925 | 1.0 | 1.0 | 6.58 |
| schemes | 40 | 0.975 | 1.0 | 1.0 | 7.2 |
| education | 40 | 0.875 | 1.0 | 1.0 | 6.82 |
| daily | 40 | 0.975 | 1.0 | 1.0 | 6.65 |

Deterministic checks only. Task success and naturalness must be scored
blind on the CSV before making a launch claim.
