# 0003. One shared lead-worker harness for every agent

Status: Proposed. Not decided: Stan will choose between unify (this ADR), inject (share pieces into the existing loops) and keep separate after he has seen a table of the actual differences between the builder and reasoning loops. Until then nothing in this ADR is built.
Date: 2026-11-02
Linear: [STA-258](https://linear.app/stan-ostaszewski/issue/STA-258)
Design doc (draft): `../design/lead-worker-harness.md`

## Context

The KB builder V5 and the reasoning V5 each run a lead agent that dispatches workers, and each wrote its own loop: message assembly, streaming, context editing, thread files, cost rows, stops, retries and worker dispatch (`data/graph_building/agents/V5/run.py` with `graph_building/lead_worker.py` and `graph_building/streaming.py`; `reasoning/turn_loop.py` with `reasoning/lead_worker.py`). Reasoning reuses half of the builder's runtime by importing it, which ADR-0001 forbids between agent families. Cross-cutting work such as the thinking ablation (STA-206) has to be made in every loop. Stan is happy with the builder's results and wants one harness where a new task differs only in prompts, skills, tools and its output contract. Refactors may not be checked with paid model runs, and the repo cannot replay recorded model responses today.

## Decision

If Stan chooses "unify", we will build one lead-worker harness in the kernel layer (`src/agent_harness/`) and move the agents onto it as **new agent versions** (builder V6, reasoning V6), beside builder V5 and reasoning V5, which stay untouched and runnable.

- A task is an `AgentSpec` (prompts, skills, worker kinds, budgets, model and context policies) plus three code plug points: its tools, its first message, and its output contract.
- The harness owns the loop, context editing, cost and run records, threads and resume, stops, worker dispatch, the model client (always `chat_openai`), the thinking setting for STA-206, and record/replay.
- **Fit rule:** if a loop needs a per-loop flag to fit, it is not a fit. Every loop choice that differs between builder and reasoning is listed in the design doc and either becomes a named spec parameter or is a deliberate change that Stan accepts.
- **Step 0 is record and replay**, because the repo can't replay model responses today.
- **Acceptance:** a V5 recording replayed through V6 gives byte-identical model requests and the same artifacts. Then Stan runs V6 himself. Only then does the default switch, and only then may V5 be deleted (ADR-0002).

## Consequences

- New tasks (and STA-206's thinking conditions) are a spec and three functions, written once.
- Until V5 is deleted, the loop code exists twice (V5's and the harness's). That copy is temporary and has an end condition.
- Every normal run records its model calls, which costs disk space and holds patient and source text; recordings stay with the runs, and only trimmed demo cases are committed.
- `reasoning -> graph_building` runtime imports disappear when V5 is deleted, shrinking the ADR-0001 allow-list.
- If a loop doesn't fit without flags (the source extractor may not), it stays outside the harness, and that is recorded.
