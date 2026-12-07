# v4.0.4 release notes — safety hotfix

**Date:** 2026-12-07  
**Scope:** safety and governance hotfix only. No new weights, no new fine-tune, no new general capability claim.

## What changed

- Crisis/self-harm, domestic-abuse and reproductive-health questions now route to fixed conservative referral protocols instead of the generative model.
- Critical referral text names Tele-MANAS **14416 / 1-800-891-4416**, and **112** or **108** for immediate danger.
- Animal-bite and poisoning matching now handles reversed natural phrasing such as “Kaat liya kutte ne”, “Dog bit me” and “Zehar kha liya”.
- Python and the browser compile one shared JSON policy pack. A 48-case conformance set checks that both runtimes produce the same domain routing.
- Missing/corrupt policy, card or safety-module data now aborts startup/readiness. The browser Ask button stays disabled until both policy and cards load successfully.
- Browser card matching now respects the card's domain. Health questions never match non-health cards.
- The PM-KISAN card no longer says installment dates are state-specific. It now states the national four-month periods: April–July, August–November and December–March.
- A content manifest records source URL, jurisdiction, reviewer role, review date and review-due date. Only PM-KISAN is marked `source_verified`; all other cards are explicitly `source_review_pending`.
- Browser HF-token persistence and the unverified Featherless endpoint were removed entirely. No hosted-token inference is advertised.
- Component licensing is now explicit: Apache-2.0 for code/weights/conversion, CC-BY-4.0 for cards/protocols/benchmark data. `NOTICE.md` preserves the upstream Alibaba Cloud Qwen attribution.
- The existing health-routing regression suite remains at 186/186.

## Explicit non-claims

- Crisis and health text is **pending clinician review**. It is fixed, conservative referral text, not a clinical protocol or a medical device.
- This release does not claim independent human scoring, clinician sign-off, or a new open-ended model score.
- It does not claim that all 131 cards are source-verified. Only the PM-KISAN date correction is verified in this release.
- It does not restore hosted Qwen3.5-2B inference. A verified endpoint is future work.
- It does not claim voice/vision capability. The benchmark still has no recorded audio or vision prompts.

## Verification

- Python unit suite: `python -m unittest discover -s tests -v`
- Health routing: `python scripts/test_health_routing.py --strict` → 186/186
- Python/JS policy conformance: `node tests/policy_conformance.mjs`
- Git whitespace: `git diff --check`
- unlazy gate ledger: `.unlazy/v4-0-4-hotfix/GATES.md`

## External handoffs still pending

1. **Clinician review** of all 13 first-aid protocols and the three new crisis/referral protocols. Until this is complete, do not describe them as clinically vetted.
2. **Independent human scoring** of the 60-row blind packet and the planned sealed field set.
3. **Eulogik website corrections** — the source of `eulogik.com` was not present in this repository, so the live pages were not edited. Required wording:
   - Mark `Bharat-Tiny-LLM v3` as **legacy**, not “frontier”.
   - Replace “33–45% fewer tokens / zero byte fragmentation” with: “Tokenizer research reported 16.57% fewer Hinglish and 12.62% overall tokens in a parked experiment; a label-shifted bits/char claim was retracted. No fine-tuned tokenizer ships in v4.”
   - Remove unqualified “WebGPU, tool-use, banking/legal workflows” claims; link to the v4 system card and corrected claims audit.
   - Add a link to `https://github.com/eulogik/Bharat-Tiny-LLM/releases/tag/v4.0.4`.
4. **Backend bake-off** — Qwen3.5-2B vs Dhīr 2B on the sealed field set and the exact target device. The hotfix deliberately did not change the base model.
