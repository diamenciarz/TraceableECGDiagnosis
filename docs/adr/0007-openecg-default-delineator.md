# 0007. OpenECG is the only default delineator

Status: Accepted (2026-11-10). The approval was relayed by Grok Bot on Stan's behalf (STA-366).
Date: 2026-11-10
Linear: [STA-366](https://linear.app/stan-ostaszewski/issue/STA-366/after-thursday-switch-to-openecg-delineation-everywhere-app-demo)

## Context

The app, the demo, and evaluation each picked a delineator, and an env var could change the app default. OpenECG could fall back to NeurokitProminence, and a missing `onnxruntime` could fall through to torch. PR 304 (STA-377/378) already records one delineator identity and refuses a comparison when that identity differs. STA-364 (beat-ir-2) owns the QRS-anchor beat cut.

## Decision

We will resolve every empty delineator request to `OpenEcg` through `resolve_delineator` in `src/symptom_detection/delineation_runtime.py`. `DEFAULT_DELINEATOR` is that one constant. The `DEFAULT_DELINEATION_STRATEGY` env var is removed, and startup fails when it is still set.

We will not substitute another delineator. `get_delineator` calls `require_verified` and loads the OpenECG session before returning. Constructing `OpenEcgDelineator` runs the same pin check. A missing package is `DelineatorUnavailable`. A pin that does not match the loaded bytes is `DelineatorUnverified`. Both are HTTP 409 with `{strategy, status, reason}`. An inference error stays on that span as `DelineatorInferenceError`.

We will own the only `onnxruntime.InferenceSession` in `OpenEcg.build_openecg_session`: CPU provider, `ORT_ENABLE_BASIC`, one thread, sequential mode, batch size 1, built from the hashed package bytes. We will not call `openecg.report()` and we will not load `codec_v6.pt`.

We will extend PR 304's identity in `src/delineation/delineator_identity.py`. The comparison fields add onnxruntime version, graph optimization level, thread count, CPU class (architecture plus ISA tier, never a brand string), neurokit2 version, scipy version, and the adapter revision. That digest is in the delineation cache key and in the run provenance. A comparison whose identity differs is refused or flagged, and the flag names the fields.

We will read a run's delineation by the strategy and identity the run recorded. A run with no recorded identity shows "delineation not recorded" and does not call `get_delineator`.

The committed pin is `src/delineation/openecg_pin.json`. Its values are Researcher's verified record for `openecg==0.11.0`. The local hash is compared to that pin. It is not the pin.

## Consequences

A machine without the pinned wheel cannot delineate, evaluate, or confirm an OpenECG setup. Neurokit and ground truth remain selectable by name. Cache entries and reasoning entries from a different identity are not served as the current result. Boundaries are not claimed to be bit-identical across CPUs or onnxruntime versions. The viewer TypeScript default literals follow this constant. The viewer is not built by the change that records the ADR.
