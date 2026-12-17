# 0004. Agent versions are named by judgement; paid-cache keys use the version name

Status: Accepted (2026-11-03, by Stan). Decision 3 is superseded by [STA-382](https://linear.app/stan-ostaszewski/issue/STA-382/cleanup-after-pr-303-remove-legacy-ah1read-current-or-legacy-readers). Decisions 1 and 2 stand. On the es2 experiment path, legacy `ah1:` reads were never used; see [0005](0005-experiment-setup-cache.md).
Date: 2026-11-03
Linear: [STA-307](https://linear.app/stan-ostaszewski/issue/STA-307)

## Context

STA-277 put an `ah1:` content hash of each agent's files into paid-cache `prompt_version` tokens (`V5:ah1:<16hex>`). The registry (`agent_versions.json`) stored per-file sha256 plus `content_hash`, and the evaluation setup 409'd when files changed without a new version (`hash_ok`, `version_guard_error`).

That made every file edit a new identity. Stan's decision (3 Nov): agents do not get hash-based identity. A human decides when a change needs a new version. A version Stan has not run yet keeps its number. Data content hashes (signal, documents, context, patient nodes, KB, Reasoning result for the Judge) stay; they identify data, not agent versions.

Stan may already have paid-cache entries under `ah1:` keys. Those must not become misses when the write key drops the hash.

## Decision

1. **Agent identity in paid-cache keys and evaluation setups is the version name only.** `agent_prompt_version` / `prompt_version_token` return the name (`V5`, `v1`). `setup_id` hashes version plus model, not a content hash.
2. **A human bumps the version.** The registry keeps names, file lists, and the default (last-sorted). A version that is no longer in the registry still 409s. There is no hash guard and no registry refresh of hashes.
3. **Reads try the new key, then the old `ah1:` key.** Superseded by STA-382 (see below). This decision no longer describes the code.

## Superseded

**Decision 3** — titled **"Reads try the new key, then the old `ah1:` key."** — is **superseded by** [STA-382](https://linear.app/stan-ostaszewski/issue/STA-382/cleanup-after-pr-303-remove-legacy-ah1read-current-or-legacy-readers). Old `ah1:` entries are intentionally unread on exact-key paths. Reasoning readability for those pickles points at the [STA-268](https://linear.app/stan-ostaszewski/issue/STA-268) / [STA-366](https://linear.app/stan-ostaszewski/issue/STA-366) content-hash scan and legacy marking (item 10), not at `agent_hash.py`. **Decisions 1 and 2 stand** (version-name identity; a human bumps the version; no hash guard).

Stan, 10 Nov 2026: accept the paid re-buy of orphaned su1 evaluation cells and app `v1` / `ah1:` patient-values content keys. There is no read-only legacy path for those exact keys. Path-keyed `allow_legacy` for older assignment files is unchanged and is not that bridge.

## Consequences

- Editing agent files without a new version keeps hitting the version-name key for new writes. Exact-key reads do not try an old `ah1:` key. An su1 cell or an app patient-values content-hash entry that exists only under that old key misses and is re-bought on next use.
- `ecgpipeline/agent_hash.py` is deleted. It is not a live bridge. New writes never include `ah1:`.
- No write-side migration. Stored `prompt_version` / `judge_prompt_version` on new cells is the version name.
- The reasoning content-hash scan (`_load_content_hash_entry`) and path-keyed assignment `allow_legacy` stay. They are STA-268 / STA-366 readers, not the exact-key `ah1:` probe this decision used to require.
