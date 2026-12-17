# 0002. Keep only the newest agent versions; no backwards compatibility; the final app ships V1

Status: Accepted (2026-11-02, by Stan)
Date: 2026-11-02
Linear: none yet; each deletion gets its own issue when its conditions are met (rule 5)
Related: ADR-0003 (Proposed; if adopted, the harness ships as a new version under these rules)

## Context

Each agent family keeps every version it ever had, runnable side by side:

- KB builder: `data/graph_building/agents/V2` to `V5`. V4 and older are obsolete since 2026-10-26.
- Diagnosis reasoning: `data/reasoning_agents/V8`, `V9`, and `V10`. Every listed package runs through `src/reasoning/`. The overlay job and `rules_only` are retired (amendment 2026-11-17).
- Loaders still accept old stored keys and old run layouts (for example the ontology-to-KB rename in STA-215).

Every shared change has to keep all of them working, which is most of the cost of a refactor, and much of `app`'s domain code exists only for V3/V4.

## Decision

1. **The newest version is the default and is always used.** For reasoning that is V10 today (`CASE_SESSION_REASONING_AGENT_DEFAULT` in `src/app/reasoning_service.py`); for the builder, V5.
2. **No backwards compatibility** for old agent versions, old stored keys or old run layouts. Code that exists only to read or run a deleted version is deleted with it.
3. **Keep only the last few versions per family:** the default, at most one candidate being evaluated, and the previous default as the reference for replay comparison. Anything older is deleted.
4. **A new version does not become the default until Stan has run it himself** and said so.
5. **An old version may be deleted only when both of these hold:**
   - its successor passes the replay comparison against it: the same recorded model responses, fed to the successor, produce byte-identical model requests (see `../design/lead-worker-harness.md`, "Acceptance test"). A difference is allowed only if it is on the successor's list of deliberate changes and Stan accepted that change in writing; and
   - Stan signed off after a run of the successor that he did himself.

   Passing the replay comparison alone is not enough. Until both hold, the old version stays as the reference and stays runnable.
6. **The final project ships one lead-worker implementation per agent family, renamed V1.** At the end, the surviving version's package directory is renamed to `V1`, every other version is deleted, and docs say "V1".

Applied today (each deletion is its own PR, after this ADR merges):

- Builder V2, V3, V4: Stan declared them obsolete on 2026-10-26 and is satisfied with V5's results. No replay recordings of V4 exist, so rule 5 cannot be met for them; deleting them is a one-off exception that Stan made explicitly, recorded here. Rule 5 applies in full from V5 on.
- Reasoning V3, V4: deleted once Stan confirms the same for them (open question in the ADR-0001 issue). Deleting them removes most of `app/reasoning_*.py` and the `reasoning -> app` back-edges that only V3/V4 helpers cause.
- Amendment 2026-11-17 (STA-420): `rules_only` is retired. It only ran through the retired overlay job. The reasoning default is V10, not V5.
- Amendment 2026-11-18 (STA-381): builder roles under rule 3. V5 is the default. V8 is the candidate. V7 is the reference.

## Consequences

- Refactors only need to keep the default, the candidate and the reference working; a new shared piece is tested against those three, not five.
- Stored runs of deleted versions may stop opening in the viewer. That is accepted. Runs needed for the thesis are archived outside the repo first (Stan decides which).
- Every new version needs recorded model responses from the version it replaces before it can replace it, so recording must be on for normal runs (ADR-0003, step 0).
- Version numbers keep going up during the project (V6, V7 …) and collapse to V1 once, at the end.
