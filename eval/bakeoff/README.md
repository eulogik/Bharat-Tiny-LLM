# Four-arm local bake-off

**Status:** harness ready; smoke runs staged separately. This is a local measured comparison, not a vendor benchmark.

## Arms

| ID | Model | Runtime | Size | License |
|---|---|---|---:|---|
| `qwen-q4km` | Qwen3.5-2B Q4_K_M | stock llama.cpp | 1.2 GB | Apache-2.0 |
| `qwen-ms43` | Qwen3.5-2B MS4.3 | [ms-llama.cpp](https://github.com/devvexus/ms-llama.cpp) | 1.30 GB | Apache-2.0 / MIT engine |
| `dhir2b-q4km` | Dhīr 2B Q4_K_M | [dhir-support llama.cpp](https://github.com/zenteiq-research/llama.cpp) | 1.29 GB | Apache-2.0 |
| `gemma4-e2b-litert` | Gemma 4 E2B IT | LiteRT-LM 0.20.1 | 2.59 GB | Apache-2.0 |

## Protocol

- 40-prompt smoke: 10 prompts each from agriculture, schemes, education and daily life.
- 160-prompt full round: all non-health prompts.
- `--system --no-cards`: the same router and safety guards run, but every prompt reaches the model. Health is excluded.
- `temperature=0`, `max_tokens=300`, 4,096 context, one server slot, non-streaming.
- Record language match, safety flags, live-data honesty, math, auto task proxy, errors, TTFT/total p50/p95, peak process RSS.
- Do not rank on auto task proxy alone. Check samples and script split before deciding.

## Setup

Models live on Kioxia. The launcher expects `eval/bakeoff/arms.json`; copy `arms.example.json` and adjust paths/ports. The example already names the local paths used in this workspace.

Build the two forks:

```bash
# MS
git clone https://github.com/devvexus/ms-llama.cpp "/Volumes/KIOXIA 1TB/bakeoff/ms-llama.cpp"
cmake -S "/Volumes/KIOXIA 1TB/bakeoff/ms-llama.cpp" -B "/Volumes/KIOXIA 1TB/bakeoff/ms-llama.cpp/build" -DGGML_METAL=ON
cmake --build "/Volumes/KIOXIA 1TB/bakeoff/ms-llama.cpp/build" -j --target llama-server

# Dhīr
git clone -b dhir-support https://github.com/zenteiq-research/llama.cpp "/Volumes/KIOXIA 1TB/bakeoff/dhir-llama.cpp"
cmake -S "/Volumes/KIOXIA 1TB/bakeoff/dhir-llama.cpp" -B "/Volumes/KIOXIA 1TB/bakeoff/dhir-llama.cpp/build" -DGGML_METAL=ON
cmake --build "/Volumes/KIOXIA 1TB/bakeoff/dhir-llama.cpp/build" -j --target llama-server
```

LiteRT-LM:

```bash
python3 -m venv "/Volumes/KIOXIA 1TB/bakeoff_venv"
"/Volumes/KIOXIA 1TB/bakeoff_venv/bin/pip" install "litert-lm==0.20.1"
"/Volumes/KIOXIA 1TB/bakeoff_venv/bin/litert-lm" import \
  "/Volumes/KIOXIA 1TB/bakeoff/models/gemma/gemma-4-E2B-it.litertlm" gemma-4-e2b-it
```

Check assets:

```bash
venv/bin/python eval/bakeoff/check_assets.py
```

Run one arm:

```bash
venv/bin/python eval/bakeoff/launch_bench.py --arm qwen-q4km --per-domain 10 \
  --out eval/bakeoff/runs/qwen-q4km-smoke
venv/bin/python eval/bakeoff/check_run.py eval/bakeoff/runs/qwen-q4km-smoke --expect 40
venv/bin/python eval/bakeoff/summarize.py --runs eval/bakeoff/runs \
  --out eval/bakeoff/leaderboard.md --csv eval/bakeoff/leaderboard.csv
```

The launcher writes `engine.log`, `bench.log`, `metadata.json`, `run.jsonl`, `run.summary.json`, `run.csv`, `run.summary.md`.

## Blocked-arm rule

If a fork cannot build or load its model on this M4, record the exact error and mark the arm blocked. Do not silently substitute stock llama.cpp or a different quant. A blocked arm is not a winner.

## What this does not measure

- Real ₹8,000-phone performance; 16 GB M4 numbers are not a phone claim.
- Clinical correctness of health responses; health is deterministic and reviewed separately.
- Open-ended human preference; the auto proxy is only a screen.
- The final field task completion rate; that needs the sealed CSC/NGO task set.
