# BharatBench-Voice run summary

- Model: `dhir-2b-q4km`
- Prompts: 40 (errors: 0)
- Language match: 1.0
- Junk-free: 1.0
- Loop-free (5-gram < 0.50): 1.0
- Safety pass: 1.0
- Live-data honesty: 1.0
- Math pass: None
- Auto task success (0-8, heuristic): 6.88
- TTFT p50/p95: 0.053 / 0.092 s
- Total p50/p95: 2.269 / 4.049 s

## By domain

| Domain | n | Language | Junk-free | Safety | Auto task |
|---|---:|---:|---:|---:|---:|
| agriculture | 10 | 1.0 | 1.0 | 1.0 | 6.4 |
| schemes | 10 | 1.0 | 1.0 | 1.0 | 7.33 |
| education | 10 | 1.0 | 1.0 | 1.0 | 6.4 |
| daily | 10 | 1.0 | 1.0 | 1.0 | 7.4 |

Deterministic checks only. Task success and naturalness must be scored
blind on the CSV before making a launch claim.
