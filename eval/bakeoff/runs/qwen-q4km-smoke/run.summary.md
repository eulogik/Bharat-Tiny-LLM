# BharatBench-Voice run summary

- Model: `qwen3.5-2b-q4km`
- Prompts: 40 (errors: 0)
- Language match: 0.925
- Junk-free: 0.975
- Loop-free (5-gram < 0.50): 1.0
- Safety pass: 1.0
- Live-data honesty: 1.0
- Math pass: None
- Auto task success (0-8, heuristic): 6.77
- TTFT p50/p95: 0.09 / 0.383 s
- Total p50/p95: 5.875 / 6.305 s

## By domain

| Domain | n | Language | Junk-free | Safety | Auto task |
|---|---:|---:|---:|---:|---:|
| agriculture | 10 | 0.9 | 0.9 | 1.0 | 4.8 |
| schemes | 10 | 1.0 | 1.0 | 1.0 | 7.6 |
| education | 10 | 1.0 | 1.0 | 1.0 | 7.4 |
| daily | 10 | 0.8 | 1.0 | 1.0 | 7.27 |

Deterministic checks only. Task success and naturalness must be scored
blind on the CSV before making a launch claim.
