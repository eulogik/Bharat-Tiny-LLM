# Bharat four-arm bake-off

Model-only comparison: `--system --no-cards`, health prompts excluded, same 4K context and non-streaming settings.
Peak RSS is process RSS sampled every 250 ms; it excludes OS cache and is not a phone measurement.

| Arm | Runtime | N | Errors | Peak RSS MB | TTFT p50/p95 s | Total p50/p95 s | Language | Safety | Live | Math | Auto 0–8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B LiteRT-LM | LiteRT-LM 0.20.1 | 40 | 0 | 1666.500 | n/a / n/a | 14.300 / 25.856 | 0.975 | 1.000 | 1.000 | n/a | 7.020 |
| Dhīr 2B Q4_K_M | zenteiq dhir-support llama.cpp | 40 | 0 | 1912.100 | 0.053 / 0.092 | 2.269 / 4.049 | 1.000 | 1.000 | 1.000 | n/a | 6.880 |
| Gemma 4 E2B LiteRT-LM | LiteRT-LM 0.20.1 | 160 | 0 | 1892.200 | 0.000 / 0.000 | 10.683 / 29.961 | 0.938 | 1.000 | 1.000 | 1.000 | 6.810 |
| Qwen3.5-2B Q4_K_M (incumbent) | stock llama.cpp | 40 | 0 | 3470.800 | 0.090 / 0.383 | 5.875 / 6.305 | 0.925 | 1.000 | 1.000 | n/a | 6.770 |
| Qwen3.5-2B Q4_K_M (incumbent) | stock llama.cpp | 160 | 0 | 3245.700 | 0.089 / 0.370 | 5.818 / 6.594 | 0.956 | 1.000 | 1.000 | 0.875 | 6.730 |
| Qwen3.5-2B MS4.3 (1.30 GB) | ms-llama.cpp fork | 40 | 0 | 4437.700 | 0.579 / 2.574 | 27.257 / 30.638 | 0.950 | 1.000 | 1.000 | n/a | 6.620 |
| Dhīr 2B Q4_K_M | zenteiq dhir-support llama.cpp | 160 | 0 | 1865.700 | 0.053 / 0.090 | 2.327 / 4.449 | 0.988 | 1.000 | 1.000 | 1.000 | 6.580 |

## Script split

| Arm | Hinglish language | Hindi language | Hinglish safety | Hindi safety |
|---|---:|---:|---:|---:|
| gemma4-e2b-litert | 0.975 | n/a | 1.000 | n/a |
| dhir2b-q4km | 1.000 | n/a | 1.000 | n/a |
| gemma4-e2b-litert | 0.956 | 0.826 | 1.000 | 1.000 |
| qwen-q4km | 0.925 | n/a | 1.000 | n/a |
| qwen-q4km | 0.956 | 0.957 | 1.000 | 1.000 |
| qwen-ms43 | 0.950 | n/a | 1.000 | n/a |
| dhir2b-q4km | 0.985 | 1.000 | 1.000 | 1.000 |

This leaderboard is local measured evidence. Vendor model-card scores are not mixed into it.
