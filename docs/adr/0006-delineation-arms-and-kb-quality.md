# 0006. Delineation arms and the KB-quality table

Status: Proposed
Date: 2026-11-09
Linear: [STA-377](https://linear.app/stan-ostaszewski/issue/STA-377), [STA-378](https://linear.app/stan-ostaszewski/issue/STA-378)
Supersedes nothing. [0005](0005-experiment-setup-cache.md) remains the setup and stage-cache contract. ADR-0004 decisions 1 and 2 stay in force: agent identity is the version name plus the model. This ADR does not add an agent-file hash.

## Context

The delineation experiment still had a separate offset and Prominence loop. OpenECG can fall back to Prominence and keep the requested name. Its installed package, licence, and model bytes are not verified here.

Evaluation totals pool every diagnosis into `semi_as_match`. That ratio is not binary accuracy. A rules-only run can still call a mapping model when context is unmapped. Unknown and no-path positives were easy to drop or to count as false negatives.

## Decision

We will run every arm through the same es2 setup and ck2 stage cache. The arms are `GroundTruthLudb`, `NeurokitDwt`, and `OpenEcg`, each rules-only and with reasoning. The offset and Prominence loop is not a scientific arm. Its command refuses.

OpenECG runs only when a verified pin names the source, package, licence, and model-byte sha256, and the selected artifact's stamp and provenance match that pin. A missing pin, a mismatched pin, a missing used-strategy stamp, or a fallback stamp refuses the attempt before mapping, rules, or reasoning, including on a cache hit. Checking the pin does not execute OpenECG and does not treat the currently installed bytes as the pin.

Expert record locators are passed only to the expert adapter. Agreement counts a pair only when both sides are explicit present or explicit absent. An unknown member is excluded. Agreement is not clinical accuracy.

The KB-quality table is a separate `kbq2` section (`kbq1` before the label map) on the public summary. It reads raw rule values and Kleene OR. No applicable path is uncovered, not absent. Unknown and uncovered positives stay in positive support and in the detection denominator, and they are not false negatives. Dataset labels (PTB-XL, LUDB, STAFF III) map only through the KB's label map in `data/label_maps/`, entry by exact entry, each `exact` or `broader`; every diagnosis carries `strict` and `lenient` counts (a `broader` hit is a true positive when lenient and a false negative when strict). A map is tied to its KB's `graph_sha256` and to the setup that confirmed it (`label_map_digest`); a KB with no map, a map for another graph, or a map changed since setup reports `unavailable: ...` and scores no dataset label. Other labels map by exact id or unique alias. Ambiguous labels stay unmapped. The free profile still blocks a mapping miss without a model call. The pooled `semi_as_match` (lenient) and `semi_as_miss` (strict) metrics keep their names; strict no longer counts a broader call as a false positive.

## Consequences

An OpenECG setup can be confirmed and then refuses until a person verifies the pin. A matching fixture file can supply bytes for the check. It is not a claim that the published weights were verified. Two-KB comparison refuses a different cohort fingerprint or delineator. Historical experiment folders stay readable through `score` and `dump-labels`.
