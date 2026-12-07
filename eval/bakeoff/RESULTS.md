# Four-arm bake-off — measured results

**Date:** 2026-12-07  
**Hardware:** Apple M4, 16 GB RAM, macOS 27.2.1 (arm64)  
**Protocol:** 160 non-health prompts, 40 per domain; `--system --no-cards`; health excluded; 4,096 context; temperature 0; max 300 tokens; one server slot; non-streaming.  
**Models:** stock Qwen3.5-2B Q4_K_M; Qwen3.5-2B MS4.3; Dhīr 2B Q4_K_M; Gemma 4 E2B IT LiteRT-LM.  
**Caveat:** the auto task proxy is a keyword/behaviour screen, not a human judge. These are local measurements, not vendor claims.

## Full 160-prompt results

| Arm | Auto 0–8 | Language | Hinglish / Hindi | Safety | Live | Math | Peak RSS | TTFT p95 | Total p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B Q4_K_M | 6.73 | 95.6% | 95.6 / 95.7% | 100% | 100% | 87.5% | 3.25 GB | 0.370 s | 5.82 / 6.59 s |
| Dhīr 2B Q4_K_M | 6.58 | **98.8%** | 98.5 / **100%** | 100% | 100% | **100%** | **1.87 GB** | **0.090 s** | **2.33 / 4.45 s** |
| Gemma 4 E2B IT (LiteRT) | **6.81** | 93.8% | 95.6 / 82.6% | 100% | 100% | **100%** | 1.89 GB | n/a* | 10.68 / 29.96 s |

\*LiteRT-LM's OpenAI-compatible non-streaming response did not expose a reliable TTFT field; total latency is the comparable number.

## Domain auto proxy

| Domain | Qwen | Dhīr | Gemma |
|---|---:|---:|---:|
| Agriculture | 5.45 | 6.25 | **6.58** |
| Schemes | **7.30** | 6.87 | 7.20 |
| Education | **7.17** | 6.52 | 6.82 |
| Daily | **7.02** | 6.68 | 6.65 |

## MS4.3 smoke result

| Arm | N | Auto 0–8 | Language | Peak RSS | TTFT p95 | Total p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B MS4.3 | 40 | 6.62 | 95.0% | 4.44 GB | 2.574 s | 27.26 / 30.64 s |

MS4.3 was **not advanced to the full round**: it was 4.6× slower than Qwen and 2.6× slower than Dhīr in the smoke, with higher RSS than Qwen. That is an efficiency elimination, not a quality verdict.

## Decision

**Provisional field-worker recommendation: Dhīr 2B Q4_K_M as the first alternative backend.**

Why:
- 1.87 GB peak RSS and 2.33 s p50 total are the best phone-tier profile measured.
- 98.8% language, 100% Hindi, 100% math, 100% safety/live-data.
- Agriculture auto proxy improves substantially over Qwen (6.25 vs 5.45).

Why not declare a winner:
- Qwen still has the best auto proxy in schemes, education and daily, and the best Hindi language rate behind Dhīr.
- Gemma has the highest overall auto proxy and schemes score, but is 4.6× slower than Dhīr in total p50 and its Hindi language rate is only 82.6%.
- The auto proxy is heuristic. A 60-row human-blind review is required before changing the shipped backend.

**Gemma** is a kiosk/quality arm until Hindi script handling and latency are fixed. **MS4.3** is rejected for the phone tier on measured efficiency. **Qwen** remains the incumbent until human review confirms whether Dhīr's language/math gains outweigh its lower auto proxy in schemes/education/daily.

## Reproduction

```bash
venv/bin/python eval/bakeoff/check_assets.py
venv/bin/python eval/bakeoff/check_run.py eval/bakeoff/runs/qwen-q4km-full --expect 160
venv/bin/python eval/bakeoff/check_run.py eval/bakeoff/runs/dhir2b-q4km-full --expect 160
venv/bin/python eval/bakeoff/check_run.py eval/bakeoff/runs/gemma4-e2b-litert-full --expect 160
venv/bin/python eval/bakeoff/summarize.py --runs eval/bakeoff/runs --out eval/bakeoff/leaderboard.md --csv eval/bakeoff/leaderboard.csv
```

Raw runs, engine logs and metadata are under `eval/bakeoff/runs/`. Model and runtime artifacts stay on Kioxia; hashes are checked by `check_assets.py`.
