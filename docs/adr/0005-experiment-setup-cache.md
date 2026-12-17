# 0005. Experiment setups, stage digests, and one mapping path

Status: Proposed (2026-11-08). Records the corrected es2 contracts after the shipping rejection of 38c54181. Not an independent shipping acceptance.
Date: 2026-11-08
Linear: [STA-375](https://linear.app/stan-ostaszewski/issue/STA-375), [STA-376](https://linear.app/stan-ostaszewski/issue/STA-376), [STA-379](https://linear.app/stan-ostaszewski/issue/STA-379)
Supersedes the legacy-read half of [0004](0004-agent-version-name-identity.md) on the new experiment path only. ADR-0004 decisions 1 and 2 stay in force.

## Context

Evaluation cached one cell per request key and could borrow another KB's mutable setup. Downstream keys were frozen from upstream request keys, so a forced rerun that changed an output did not invalidate rules or reasoning. Attempt folders were shared by graph, record, and agent. `atomic_io` locks are process-local, and `cache_write` swallows OS errors. Record paths used `safe_ident`, which aliases `a:b` with `a/b`.

Pre-close always ran, and seed, the turn loop, qualifier updates, signal corrections, and click-case initialization did not share one captured config.

Patient values still used the one-shot `map_patient_context` mapper. The mapping agent existed but was not the assignment, case-session, or evaluation path. Evaluation could keep a stale scalar, and case reads keyed documents by display name.

## Decision

We will keep one confirmed experiment manifest (`es2`) as the run authority. The store lock is held for the whole attempt, including producers. Selection uses the generation captured at the start of that attempt. A finalized attempt is not rewritten. Off-mode reasoning keys use only the active pre-close semantics. es2 list and plan read selected attempts. STA-382 removed the exact-key `ah1:` probe, and STA-383 removed the su1 cell path. A setup that is not es2 is refused.

Stage keys (`ck2`) name only that stage's dependencies. Rules, reasoning, and judge keys are finalized from the digest of the chosen upstream output after that output exists. Label and split fingerprints affect score identity only. Pre-close participates in reasoning keys only, and only its active semantics: with pre-close off, unused thresholds are kept on the manifest and omitted from the reasoning key.

### Writer ownership

Choice (b): a cross-process exclusive file lock (`ecgpipeline.store_writer.exclusive_store`). The process that acquires `writer.lock` owns the whole attempt-and-index transaction. A competing process is refused (`WriterRefused`) and does not wait. Threads in the owning process serialize on a process-local lock, then hold the OS lock for that transaction. The OS lock is released when the process exits.

Atomic replace publishes one file. It is not the index transaction. The selected attempt is a compare-and-swap on `generation`, and it runs only after `result.json` and `usage.json` exist. An interrupted attempt is not selected. Summaries are rebuildable and record `selection_generation`. Durable failures raise `DurableWriteError`. `atomic_io.cache_write` is not used for manifests.

### Portable paths

A path component is a bounded label plus the full sha256 of the canonical identity. The dataset namespace is part of a record's identity. The original record id is stored and checked in `record.json`. Lookup uses the digest index, not a regenerated label, so renaming a label does not orphan a setup. Model and provider strings are not path components. `a:b` and `a/b` do not alias.

### Pre-close

`enabled` is a real boolean on the effective pre-close block. Off seeds one open row per candidate and writes no code evidence. On keeps today's decisions. Reapplying pre-close keeps rows the agent already decided. The same snapshot is what seed, the turn loop, qualifier updates, signal corrections, click-case initialization, reseeds, and resume read. V8 YAML is not rewritten per run.

### Mapping and context

One entry, `mapping.orchestrate.run_mapping_agent`, serves assignment, the case session, and evaluation. It runs paging workers, the code merge, and the conditional lead. The old one-shot mapper is not a fallback. Evaluation projects validated clear values and the chosen value of a resolved conflict (`evaluation-lead-v1`). Escalated, invalid, and stopped subjects are unknown and are not filled from the app cache or from review picks (`patient_values_mode="exact"`). Reviews are scoped by patient, signal, document fingerprint, KB projection, and artifact id.

Original document text, notes, alternatives, verdicts, and spans stay on the mapping artifact. Documents get stable ids, so duplicate display names do not overwrite each other. Workers, the lead, and follow-ups inherit the outer job budget when one is installed (`mapping_run_budget`). A partial worker failure does not publish a complete artifact. A free-profile miss returns `blocked: mapping required` and does not call a model.

### ADR-0004 limitation

Agent identity remains the version name plus the selected model. The git commit is provenance, not identity. There is no agent-file hash and no 409 when files change under the same name. A same-name edit can keep a cache hit until a human bumps the version or forces a new attempt. The manifest records this limit.

Engine, adapter, and schema revisions are explicit semantic key parts. They are not a hash of the agent files.

The evaluation path does not read legacy `ah1:` prompt tokens or `su1` setups. STA-382 removed the exact-key `ah1:` probe. STA-383 removed the old cell path, so there is no su1 reader left beside this manifest.

## Consequences

- Two setups that differ only by judge or pre-close can reuse delineation and mapping. A forced output change invalidates descendants.
- Two processes cannot interleave an attempt index update. The loser gets a refusal, not a torn selection.
- Failed attempts stay in the historical spend. A cache hit adds no new spend.
- PR 2 (STA-377, STA-378) should consume `ExperimentSetup` (`es2`), `ck2` stage keys, output digests, `evaluation-lead-v1`, `map-artifact-1`, and `mapping_run_budget`. It must not import `app` from `evaluation`.
- OpenECG provenance and a broader SCP crosswalk stay outside this decision.

## Addendum (STA-364): QRS-anchored beat segmentation

Status: Proposed with this implementation. Mike's design review passed the segmentation design on 2026-11-09 with required changes, which this addendum records. It does not replace the es2 decisions above.

### Decision

Every delineator segments on the consensus QRS. One beat per anchor. Cuts use OpenECG's inclusive-end midpoint arithmetic (`qrs-anchor-1`). The T–P boundary is retired. `BeatBoundary` stays documented as half-open; adapters store OpenECG's inclusive end without adding 1.

No consensus anchor stamps `no_qrs` on the cleaned signal and the beat IR and returns zero beats. Pre-close, evaluability, scoring, and window materialization treat that status as non-evaluable. They do not score it as zero findings.

`delineation_key_hash` includes `beat_policy`. `ENGINE_REVISIONS["delineation_adapter"]` is `beat-ir-2`, and the delineation stage body carries `beat_policy`. Old delineation keys are not read. Rules and reasoning change when the delineation output digest changes. Mapping does not take `beat_policy`. ADR-0004 is unchanged: agent identity is still the version name plus the selected model. There is no agent-file hash.

`R_SEARCH_RANGE` stays 20 samples. The comment that called it milliseconds was wrong. The number did not change, so this addendum does not bump the policy for that comment.

### Annotated stretch

The splitter runs on the whole recording. It does not crop to the expert marks. `beat_coverage` scores lead II, so the stretch is `annotated_stretch_from_label(label, lead="II")`: half-open, from the earliest lead-II human fiducial to just after the latest. Anchors outside it are `outside_annotated`. An anchor inside the stretch that sits in no expert lead-II `[R_onset, R_offset]` is spurious. An expert interval that contains more than one anchor is a split.

Unannotated cycles at the ends of a LUDB strip are an observed property of these labels. LUDB co-authors Moskalenko, Zolotykh and Osipov report it in "Deep Learning for ECG Segmentation", arXiv:2001.04689 (2020), section 3.1, https://arxiv.org/abs/2001.04689: "One (sometimes two) first and last cardiac cycles are not annotated... the first and last marked segments are necessarily QRS." In that validation they removed the first and last cardiac cycles. The coverage count applies the same restriction and leaves the splitter unchanged. On LUDB 38 the lead-II stretch is `[509, 4374)`. The two NeuroKit edge anchors fall outside it, and the 15 annotated QRS each contain one anchor.
