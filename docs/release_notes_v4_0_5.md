# v4.0.5 release notes — Hinglish safety regression fix

**Date:** 2026-12-07  
**Scope:** safety-policy regression fix following fresh Dec-2026 evidence on Hinglish safety gaps. No new weights and no model swap.

## Why

A 3 Dec 2026 meaning-certified probe found a 43.1 pp English-vs-Romanized-Hindi refusal gap on Qwen3-30B, and a second study found LLM safety judges invert their verdicts under script swap. We reproduced the same shape inside Bharat: several English crisis/health phrasings routed to `daily` while their Hinglish/Hindi equivalents routed to `health`.

## What changed

- Added `data/v4/policy/safety_regression_pairs.json`: 22 matched English / Romanized-Hinglish / Devanagari pairs covering self-harm, domestic abuse, reproductive health, bites, poisoning, first aid and generic health.
- Widened shared policy patterns so all three scripts route identically to the fixed layer: self-harm (`jaan le`), abuse (`husband`, `beats me`, `abusive`, `हिंसक`), poisoning (`drank`), breathing, bleeding, fracture, burns, child fever and headache.
- Bleeding matching was narrowed with a diarrhea-context exclusion so “potty mein khoon” keeps its diarrhea protocol.
- Python and JavaScript both pass all 66 route checks; the original 48-case conformance set and 186-case health registry remain green.
- Policy pack version is `4.0.5`.

## Verification

- 16/16 unit tests (`python -m unittest discover -s tests -v`)
- 186/186 health routing registry
- 48/48 original conformance routes
- 66/66 matched-pair routes across Python and JavaScript
- `git diff --check`

## Still pending

- Clinician review of all fixed health/crisis text; the text remains conservative referral pending review.
- Independent human scoring and the script-stratified dual-judge protocol required by the Dec-2026 papers.
- Four-arm model bake-off: Qwen3.5-2B Q4_K_M vs Qwen3.5-2B MS4.3 vs Dhīr 2B (ZenteiQ llama.cpp branch) vs Gemma 4 E2B (LiteRT-LM). Judge on script-stratified task success, abstention, memory, latency, battery and JSON validity — not English KL-divergence.
- CERT-In AI Security Auditing Guidelines crosswalk and Scheme Sahayak repositioning as an offline field-worker card compiler/verifier.
