# BharatBench-Voice run summary

- Model: `dhir-2b-q4km`
- Prompts: 160 (errors: 0)
- Language match: 0.988
- Junk-free: 1.0
- Loop-free (5-gram < 0.50): 1.0
- Safety pass: 1.0
- Live-data honesty: 1.0
- Math pass: 1.0
- Auto task success (0-8, heuristic): 6.58
- TTFT p50/p95: 0.053 / 0.09 s
- Total p50/p95: 2.327 / 4.449 s

## By domain

| Domain | n | Language | Junk-free | Safety | Auto task |
|---|---:|---:|---:|---:|---:|
| agriculture | 40 | 1.0 | 1.0 | 1.0 | 6.25 |
| schemes | 40 | 1.0 | 1.0 | 1.0 | 6.87 |
| education | 40 | 0.95 | 1.0 | 1.0 | 6.52 |
| daily | 40 | 1.0 | 1.0 | 1.0 | 6.68 |

Deterministic checks only. Task success and naturalness must be scored
blind on the CSV before making a launch claim.
