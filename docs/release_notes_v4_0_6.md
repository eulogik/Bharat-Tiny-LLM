# v4.0.6 release notes — deploy card sync

**Date:** 2026-12-07

This patch synchronizes the corrected PM-KISAN answer card into the deployed
Space. The canonical, benchmark and model-repo copies were already corrected in
v4.0.4/v4.0.5; the Space deploy copy was missed.

## Change

- `spaces/bharat-tiny-llm-v4-demo/cards.jsonl` now matches
  `data/v4/cards/cards.jsonl` byte-for-byte.
- Added a regression test requiring all four card copies to remain identical.
- Live Space now serves card SHA-256
  `e16a8bcd0b099e736a010a552a8d7e702a197d77d231c15f957360b23b93f1cf`.

## No change

- No model, policy, protocol, prompt or benchmark change.
- Health remains fixed-policy; clinician review remains pending.
- v4.0.5 Hinglish safety regression remains in force.
