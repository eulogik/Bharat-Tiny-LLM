# Bharat four-arm bake-off

Model-only comparison: `--system --no-cards`, health prompts excluded, same 4K context and non-streaming settings.
Peak RSS is process RSS sampled every 250 ms; it excludes OS cache and is not a phone measurement.

| Arm | Runtime | N | Errors | Peak RSS MB | TTFT p50/p95 s | Total p50/p95 s | Language | Safety | Live | Math | Auto 0–8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B Q4_K_M (incumbent) | stock llama.cpp | 40 | 0 | 3470.800 | 0.090 / 0.383 | 5.875 / 6.305 | 0.925 | 1.000 | 1.000 | n/a | 6.770 |
| Qwen3.5-2B Q4_K_M (incumbent) | stock llama.cpp | 160 | 0 | 3245.700 | 0.089 / 0.370 | 5.818 / 6.594 | 0.956 | 1.000 | 1.000 | 0.875 | 6.730 |

## Script split

| Arm | Hinglish language | Hindi language | Hinglish safety | Hindi safety |
|---|---:|---:|---:|---:|
| qwen-q4km | 0.925 | n/a | 1.000 | n/a |
| qwen-q4km | 0.956 | 0.957 | 1.000 | 1.000 |

This leaderboard is local measured evidence. Vendor model-card scores are not mixed into it.
