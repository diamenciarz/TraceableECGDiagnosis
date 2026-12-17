# Shared lead-worker harness

Status: **Draft, waiting for Stan's decision.** This design is the "unify" option. Stan has not yet chosen between unify, inject (share pieces into the existing loops) and keep separate; he first wants a table of the actual differences between the builder and reasoning loops, which is being prepared separately. Section 6 is this doc's first version of that comparison; the separate table replaces it once it exists. Nothing here is to be built before that decision. Design only, no code. Author: Architect bot (Elephant). Reviews: `lead-worker-harness.reviews.md`.
Base: master `b753619` (2026-11-01); STA-243 (PR #187) and STA-244 (PR #184) merged after that and are noted where they matter. ADRs: `../adr/0003-shared-lead-worker-harness.md` (this design), `../adr/0002-newest-agent-version-only.md` (versions and deletion), `../adr/0001-package-layers.md` (where the harness lives).
Linear: [STA-258](https://linear.app/stan-ostaszewski/issue/STA-258) (Backlog, awaiting the decision; blocks STA-206).

## 1. Problem

The app has several hand-written agent loops (section 3). The KB builder V5 lead and its section workers, and the reasoning V5 lead and its four worker kinds, each assemble messages, edit context, stream, persist threads, record cost, stop, retry and dispatch workers in their own way, often in the same words copied with small changes. A cross-cutting change (the thinking ablation in STA-206, a retry rule, a cost row field) has to be made, and tested, in every loop. Stan is happy with the builder's results and wants **one harness where a new task is only different prompts, skills, tools and an output contract**. The difficulty is doing that without changing what the model sees, because nobody may spend money on model runs to check a refactor.

## 2. Constraints

- Builder V5 and reasoning V5 stay untouched and runnable. The harness ships as a **new version** of each (builder V6, reasoning V6). The default does not switch until Stan has run the new version himself (ADR-0002).
- No paid model runs for verification. Correctness is shown with unit tests on recorded inputs and **replayed model responses**.
- No GitHub Actions; checks run in Tech Guru's `testpr` script. No new packages without a separate decision.
- The harness is kernel code (ADR-0001 layer 0): it imports only `ecgpipeline`, `run_records`, the standard library and LangChain/LangGraph. Task code lives in the agent package that uses it.
- **Fit rule:** if fitting a loop onto the harness needs a per-loop flag (a boolean or mode that only one task sets, to make the harness behave the way that loop happens to), the loop is not a real fit. Either the choice becomes a named, documented spec parameter that describes a real property of the task (section 6), or the difference is accepted as a deliberate change with Stan, or that loop stays outside the harness.

## 3. What exists today

| Loop | Where | Model client | Runner |
|---|---|---|---|
| Builder lead | `data/graph_building/agents/V5/run.py` | `chat_openai("kb_building", extra_headers={"X-Title": "KGBuilder"})` in `graph_building/load_agents.py:44` | `create_agent` + `ContextEditingMiddleware` (about 30 constructor options; V5 sets about 20) + `graph_building/streaming.run_agent_streaming` |
| Builder section workers | `graph_building/lead_worker.py` (`ask_sections` 2607, `_run_worker` 1710, `_default_runner` 1447) | the lead's model | `create_agent` + an inline `ParallelToolCalls` middleware; `ThreadPoolExecutor` with `max_parallel_workers` (4) |
| Builder subagents | `graph_building/subagents.py` (`make_spawn_tools`) | lead's model | own `create_agent` calls; **no callers on master** (left from older builders), so it is deleted, not migrated |
| Reasoning V5 lead | `reasoning/turn_loop.run_turn_loop` | plain `ChatOpenAI` built in `app/reasoning_service.py:167` (at `b753619`; STA-243, merged in PR #187 on 2026-11-02, moved it to `chat_openai`) | `create_agent` + `ReasoningContextEditingMiddleware` (a subclass of the builder's) + the builder's `run_agent_streaming` |
| Reasoning V5 workers | `reasoning/lead_worker.LeadWorker` with `WorkerKind`s `QUALIFIER_KIND`, `TREE_KIND`, `SIGNAL_CHECK_KIND`, `CONTEXT_TABS_KIND` | lead's model (or one per item) | `create_agent` with **no** middleware + its own `_stream_messages`; `asyncio.gather` over threads, no concurrency cap |
| Reasoning V3/V4 | `app/reasoning_agent.run_tool_loop` | own `ResilientChatOpenAI` | own loop (to be deleted, ADR-0002) |
| Source extractor | `literature/extractor/agent.py` | `chat_openai(use_case)` | own loop |

`reasoning/lead_worker.py` is already a generic loop: a `WorkerKind` dataclass (prompt file, skills, tools, outcome parser) and a `LeadWorker` that owns streaming, thread files, events, usage rows, resume and waves. It is the starting point. Two warnings from it: `WorkerKind` has grown to 20 fields, 12 of them callables, and the four kinds use different subsets (`restore_wave` and `bind_result_tools` only in `TREE_KIND`; `normalize_resume_message` only in `SIGNAL_CHECK_KIND`). `ContextEditingMiddleware` is the same story: builder and reasoning set `inject_playbook`, `playbook_after_task`, `stub_stored`, `graph`, `documents` differently. Both are the per-caller-option pattern the fit rule forbids, so the harness does not copy them as they are (section 5.3).

### 3.1 Can the repo replay recorded model responses today?

**No.** What exists:

- Hand-written scripted fakes: `ScriptedChatModel` in `src/reasoning/harness.py` (returns a fixed list of `AIMessage`s; used by about 20 test files), several `_Scripted`/`FakeLLM` classes in `tests/viewer/` and `tests/graph_building/`, LangChain's `FakeListChatModel` in `tests/graph_building/test_finding_check.py`, and injectable `worker_runner=` / `finding_judge=` callables in `graph_building/lead_worker.py`.
- Saved threads: the builder lead writes `messages.json` (`graph_building/thread_state.py`), workers write thread files (`ecgpipeline/worker_threads.py`), both with LangChain `dumpd`. These are for resume. They hold the thread **after** context editing, not each request the model got, and nothing records request bodies, so they cannot drive a replay or a request comparison.
- `graph_building/turn_context.py` "replays" `run.jsonl` to show what the model saw at a turn. It is a viewer, not a model client.
- The one committed run (`data/graph_building/runs/run_20261028_175641`) has no per-call record.

So step 0 of the migration is building record and replay (section 7).

## 4. Technical plan

One package, `src/agent_harness/` (kernel layer), with four parts:

1. **`AgentSpec`**: a frozen description of one agent role (a lead or one worker kind), loaded from the agent package directory (`config.yaml`, `prompts/`, `skills/`) plus a small Python task module.
2. **`Harness.run(spec, task_input, run_context)`**: the one loop. It builds messages, binds tools, calls the model through `chat_openai`, streams, edits context, records cost and run rows, persists the thread, resumes, stops, and returns the output contract's value.
3. **Worker dispatch**: a lead's spec lists worker kinds; the harness generates the dispatch tools for them and runs waves with a cap and a fixed merge order.
4. **Record and replay**: a recording wrapper around the model client, always on for normal runs, and a replay client for tests (section 7).

A task supplies exactly three things in code, besides its prompt and skill files:

| Plug point | Signature (sketch) | Example (builder section worker) |
|---|---|---|
| `tools(ctx) -> list[BaseTool]` | build the task's tools for this run, in a fixed order | `make_worker_tools` |
| `first_message(ctx, item) -> HumanMessage` | the task's opening message from its input | `_worker_task` + `build_briefing` |
| `contract` | output schema (pydantic model), the result tool name that submits it, `validate(payload) -> errors`, `store(ctx, value)` | `submit_finding`/`finalize`, `validate_finding`, `_apply_finished_worker` |

Anything a task needs beyond these three and the spec parameters below is a fit failure (section 2).

### 4.1 AgentSpec

```python
@dataclass(frozen=True)
class AgentSpec:
    family: str                 # "kb_builder" | "reasoning" | ...
    version: str                # "V6"
    role: str                   # "lead" or the worker kind name, e.g. "section", "qualifier"
    use_case: str               # chat_openai use case: "kb_building", "diagnosis_reasoning"
    system_prompt: str          # file under prompts/
    prefix_skills: tuple[str, ...]
    on_demand_skills: tuple[str, ...]
    task: str                   # dotted path of the task module (tools, first_message, contract)
    worker_kinds: tuple[str, ...] = ()   # roles this lead may dispatch
    context: ContextPolicy      # section 5.3
    stop: StopPolicy            # section 5.4
    model: ModelPolicy          # section 5.5, includes thinking
    dispatch: DispatchPolicy | None = None  # section 5.6, leads only
```

`config.yaml` gains one block per role; the loader validates it and fails on unknown keys, so a typo can't silently fall back to a default.

### 4.2 Shared pieces (owned by the harness)

- Loop and streaming: one accumulator (today's two, `run_agent_streaming` and `LeadWorker._stream_messages`, differ; see section 6).
- Context editing and compaction as separate middlewares chosen by `ContextPolicy`, not one class with about 30 options.
- Run identity (`run_records.context.bound_agent`), events, cost and usage rows (`ecgpipeline.llm_cost`, `run_records`), the provider-reported cost callback.
- Thread persistence and resume (`ecgpipeline/worker_threads.py`).
- Cooperative stop and checkpoint stop (`raise_if_stopped`, `raise_if_checkpoint_stop`, moved from `graph_building/control.py` to the kernel).
- The model client: always `ecgpipeline.llm_settings.chat_openai(spec.use_case, ...)`, so `ModelUnreachable` and retries behave the same everywhere (STA-243 does this for the current reasoning path first).
- The thinking setting for STA-206 (section 5.5).
- Record and replay (section 7).

### 4.3 Not shared (stays in the task)

The KB graph and its write tools, findings, the section ledger, the reasoning case/ledger/report stores, preclose, report rendering. The harness never imports them.

## 5. Spec parameters

These are the choices the two V5 loops make differently today (section 6). Each is a named parameter with a documented meaning, so a task states a property of itself, not a harness mode.

### 5.1 Messages and tool results

- `MessagePolicy.system_id` / `task_id`: stable message ids (reasoning sets `REASONING_SYSTEM_ID`, `REASONING_TASK_ID`; the builder sets none).
- `MessagePolicy.prefix`: which parts form the cached shared prefix (system prompt + prefix skills + optional shared case message) and in what order.
- `ToolResultPolicy.max_chars` and the truncation marker text, per role. Truncation and formatting of tool results happen in one place in the harness, in the tool wrapper, not inside each tool.

### 5.2 Tool order

`tools(ctx)` returns a list; the harness never re-sorts it, then appends harness tools (dispatch, `read_skill`, `think` when enabled) in a fixed documented order. The bound schema list is written to the run (`tool_catalog`), so a replay compares it.

### 5.3 Context editing and compaction (`ContextPolicy`)

`clear_high_tokens`, `clear_low_tokens`, `keep_pairs`, `exclude_tools`, `stub_cleared` (what a cleared result is replaced by), `state_message` (which task stores render into the trailing state message, supplied by the task as a render function), `on_reset` (`compact_with_handoff` for the builder, `warn` for reasoning: today's `_edit` difference), and `memory_file` (on/off and path). Workers default to no context editing (as reasoning workers do today); builder workers also have none today.

### 5.4 Stops and limits (`StopPolicy`)

`max_model_calls` (reasoning `max_iterations: 40` today, counted after the fact; the builder has none), `recursion_limit` (neither sets it today, so LangGraph's default applies; the harness sets it explicitly to the current effective value), `stop_on_no_tool_calls`, and which tool names trigger a checkpoint stop (`create_checkpoint` today, in both).

### 5.5 Model settings (`ModelPolicy`)

`timeout`, `max_retries`, `extra_headers` (`X-Title: KGBuilder` for the builder; `ECGPipeline` default elsewhere), `parallel_tool_calls` (builder workers set it to true through middleware; nobody else sets it), `prompt_cache` mode, and `thinking`:

| `thinking` | STA-206 condition | What the harness does |
|---|---|---|
| `off` | T0 | passes the provider's reasoning-effort-off setting through `chat_openai` |
| `visible` | T1 | today's behaviour: visible text before tool calls, nothing extra |
| `think_tool` | T2 | appends a harness `think` tool (records the thought, returns "ok") |
| `native` | T3 | keeps the provider's reasoning content in the thread across tool calls |

The exact provider fields for `off` and `native` are checked against the provider docs in the implementation PR and covered by a unit test on the request body; they are not guessed here.

### 5.6 Dispatch and merge (`DispatchPolicy`, leads only)

`max_parallel` (builder 4; reasoning unbounded today), `merge_order` (`request` or `completion`), `on_worker_error` (`error_result`, today's behaviour in both), `resume` (whether a worker thread can be resumed with a follow-up, reasoning `ask_worker`/`reopen`). The dispatch tool names stay those the prompts already use (`ask_sections` for the builder; `worker_status`, `ask_worker`, `wait_for`, `reopen` for reasoning), declared in the spec, so V6 prompts are copies of V5 prompts.

## 6. Loop choices that differ today

Every row is either a spec parameter (P) or a deliberate change (D, needs Stan's written acceptance before the deletion rule of ADR-0002 counts it). Rows marked "confirm" are to be checked against the code in step 1 and the table updated before any harness code is written; this table is the step-1 deliverable.

| # | Area | Builder V5 | Reasoning V5 | Decision |
|---|---|---|---|---|
| 1 | Streaming accumulator | `run_agent_streaming`: skips `remove` messages, dedupes by id, then **replaces** the thread with the last update's messages unless `keep_accumulated` (lead: replace; workers: keep) | lead uses the same function with `persist_messages=False`; workers use `_stream_messages`, which also skips `system` messages and always keeps the accumulated thread | P: `keep_accumulated` becomes a property of the role (`thread=accumulated|final_state`). Confirm whether "replace" ever changes the next request; if not, D: always accumulate |
| 2 | Thread persistence | lead writes `messages.json` after every update; workers don't persist | lead doesn't persist; workers write per-worker thread files | P: `persist_thread` per role |
| 3 | Progress events | `progress_logger.on_thought/on_tool_start/on_tool_end` from the stream | lead: same logger interface (`ReasoningProgressLogger`); workers: `record_worker_event` only | P: one event sink interface; the task chooses its sink |
| 4 | Message ids | none | fixed system and task ids | P (5.1) |
| 5 | Context editing | about-30-option `ContextEditingMiddleware` with playbook, graph and documents injection | subclass with reasoning stores; different `_edit` reset branch | P (5.3); the stores render via task functions |
| 6 | Worker context editing | none | none | same; default |
| 7 | Tool wrapper | `track_tool_call` (execution stamps) in the worker middleware and the lead's context middleware (`wrap_tool_call`) | `ReasoningContextEditingMiddleware.wrap_tool_call` | P: one tool wrapper; confirm the two do the same stamping |
| 8 | Tool-result formatting and truncation | inside tools and context editing (stubs) | inside tools and context editing | confirm per tool; P (5.1) for what the harness does, task tools keep their own text |
| 9 | Stop conditions | cooperative stop file, checkpoint stop on `create_checkpoint`, no call cap | same stop file and checkpoint stop; `max_iterations` 40 reported after the stream, not enforced during it (confirm) | P (5.4). Enforcing the cap during the stream would be D |
| 10 | Step limit | no `recursion_limit` | no `recursion_limit` | P, set explicitly to today's effective value |
| 11 | Retries and errors | `chat_openai` → `ResilientChatOpenAI` (6 retries, 180 s); worker crash → error result to the lead | lead: plain `ChatOpenAI` at `b753619`, `chat_openai` since STA-243 (PR #187); workers: `_reraise_unreachable` then error outcome | P (5.5); STA-243 removes the plain client before V6 |
| 12 | Model settings | `X-Title: KGBuilder`, `parallel_tool_calls=true` on workers, prompt cache options | defaults; context tabs use `timeout=120, max_retries=2` | P (5.5) |
| 13 | Dispatch | `ThreadPoolExecutor(max_workers=4)`; results are **applied to the graph in completion order**, returned to the lead in request order | `asyncio.gather` over threads, no cap; results applied and returned in request order | P (5.6). Builder completion-order application is a source of nondeterminism; replay pins it (section 7.3) |
| 14 | Tool schema order | `V5_LEAD_TOOLS` + `apply_v5_tool_contracts`; worker tools from `make_worker_tools` | read tools + shared + extra, then worker lead tools appended; persisted by `persist_bound_tools` | P (5.2): the V6 task returns the same list in the same order |
| 15 | Cost rows | callbacks on the builder model | `RunCostCallback` added to `llm.callbacks`; workers `_record_usage_from_messages` | P: one cost callback in the harness; confirm the rows are field-identical, else D |
| 16 | Shared prefix | system + skills in one system message | workers: cached prefix (system + optional shared case), copied per worker | P (5.1) |

## 7. Record and replay (step 0)

### 7.1 Recording

A `RecordingChatModel` wrapper is applied inside `chat_openai`, so every caller gets it without changing agent code (builder V5 and reasoning V5 included, after STA-243). For each model call it appends one row to `<run_dir>/llm_calls/<agent_id>.jsonl` (run dir and agent id from `run_records.context.current_agent()`; calls outside a bound agent go to an `unbound` file next to the app's data):

- `seq` (per agent) and a global `order` number,
- `request`: the JSON body the client sends (`_get_request_payload`), in a canonical byte form: object keys sorted, list order kept, no extra spaces, UTF-8. "Byte-identical" in this doc means identical in this canonical form. Headers are recorded but not compared (`X-Title` is metadata),
- `response`: the returned message with `dumpd`, plus `llm_output`/usage.

The wrapper covers `_generate`, `_agenerate`, `_stream` and `_astream`, so streamed calls are recorded too. Only the final successful attempt is recorded; retries inside `ResilientChatOpenAI` are invisible to replay. One-shot calls made inside tools (for example the builder's finding check, `graph_building/finding_check.py`) are recorded under the agent that ran the tool, so they replay too.

Recording is on by default (only file writes; no extra calls), so every normal run Stan does produces a recording. A setting turns it off. Request bodies can be large; the file is gzip-compressed when the run closes (confirm size on one run).

### 7.2 Replay

A `ReplayChatModel` with the same interface reads a recording. On each call it serializes the request the same way, looks up the row by `(agent_id, seq)`, and returns the recorded response. If the request bytes differ, it records a mismatch with a unified diff of the two JSON bodies and, by default, still returns the recorded response so the run reaches the end and all differences are listed in one go. No network.

### 7.3 Making replay deterministic

- **Normalization:** before comparing, the run directory path, the run name, and the agent version label and package path (`V5` vs `V6`, `data/reasoning_agents/V5` vs `.../V6`; for example the reasoning human task falls back to the package path as its graph label, and the reasoning lead uses the version as its agent id) are replaced with placeholders. Agent ids in the lookup key are normalized the same way. Any other field that differs is a finding, not something to normalize away.
- **Calibration (step 0 acceptance):** replaying a V5 recording through V5 itself must give zero mismatches. Fields that still vary (time stamps in prompts, random ids, set ordering) are fixed in the kernel or task, or added to the normalization list with Stan's approval, until self-replay is clean.
- **Parallel workers:** the replay client releases calls in the recorded global `order` (a turnstile), so workers finish in the recorded order. A call that is not in the recording, or waits longer than a timeout for its turn, ends the replay with a mismatch instead of hanging. If tool side effects after a worker's last call still race (builder row 13), step 0 adds a test-only scheduler hook in the harness dispatch; V5 is not changed for this, and if V5 self-replay can't be made clean, the comparison for parallel runs falls back to per-agent request streams plus the final artifacts, and this is reported to Stan.

### 7.4 First recordings

No recordings exist. The first ones come from Stan's next normal runs of builder V5 and reasoning V5 after step 0 merges. Until then step 0 is tested with recordings made from scripted fakes (`ScriptedChatModel`) run through the real loops.

## 8. Acceptance test

For each family: take a recording of a V5 run, replay it through V6 with the same inputs (same KB, sources, recording, config values), and require **byte-identical model requests** for every call (after the section 7.3 normalization), the same bound tool schemas in the same order, and identical final artifacts (builder: `Graph.graphml`, findings and ledger; reasoning: report JSON and ledger). A difference passes only if it is a listed deliberate change in section 6 accepted by Stan. This test runs in `testpr` on committed recordings of a small demo case (recorded whole, not trimmed afterwards: a trimmed recording no longer matches its own requests). It is necessary for the default switch and for deleting V5, not sufficient: ADR-0002 also requires Stan's sign-off on a run he did himself.

## 9. Migration path

| Step | What | Verified by | Paid runs |
|---|---|---|---|
| 0 | Record and replay in the kernel; recording on in `chat_openai`. Needed STA-243 (the reasoning lead must get its client from `chat_openai` to be recorded); merged in PR #187. | unit tests with scripted fakes; V5 self-replay clean on a scripted recording | none |
| 1 | Complete section 6 (confirm rows) and freeze the spec parameter list | review by Tech Guru and Mike; Stan accepts any D rows | none |
| 2 | `src/agent_harness/` (spec loader, loop, context policies, dispatch, cost, threads, stops, thinking) | unit tests per piece; a fake two-worker task end to end with scripted responses | none |
| 3 | Builder V6: `data/graph_building/agents/V6/` with copies of V5 prompts and skills, task module with tools, first message, contract | acceptance test (section 8) on a V5 builder recording | Stan runs V6 himself before the default switches |
| 4 | Reasoning V6 with its lead and four worker kinds | acceptance test on a V5 reasoning recording | Stan runs V6 himself |
| 5 | Source extractor: check fit; move only if no per-loop flag is needed. Delete `graph_building/subagents.py` (no callers) | the same test, or a written "not a fit" note | none |
| 6 | Delete builder V5 and reasoning V5 when ADR-0002's two conditions hold; delete the now unused `graph_building/streaming.py`, `reasoning/lead_worker.py` and the two context editing classes | `testpr`, layer check allow-list shrinks | none |
| 7 | End of project: rename the surviving versions to V1 | `testpr` | none |

STA-206 can start after step 2 for any agent on V6; its paid runs are Stan's.

## 10. Alternatives considered

- **Extend `reasoning/lead_worker.LeadWorker` in place and make the builder use it.** Least new code, but V5 would change, it would need the builder's options as more callables on `WorkerKind`, and the harness would stay in an agent package (ADR-0001 forbids agent-to-agent imports). Rejected.
- **Adopt a framework (LangGraph supervisor, Deep Agents).** A new dependency that hides exactly the loop choices section 6 lists, so the byte-identical comparison would fail for reasons outside our code. Rejected for now.
- **Refactor V5 in place with only unit tests.** Breaks "V5 untouched", and without replay there is no evidence the model sees the same thing. Rejected.
- **Compare artifacts only, not requests.** Cheaper, but an artifact match can hide prompt drift that only shows on another case. Requests first, artifacts as a second check.

## 11. Detailed implementation (files)

| File | New/changed | Why | Verified by |
|---|---|---|---|
| `src/ecgpipeline/llm_record.py` | new | `RecordingChatModel`, `ReplayChatModel`, request serialization, normalization, diff | `tests/test_llm_record.py` |
| `src/ecgpipeline/llm_settings.py` | changed | `chat_openai` wraps the client in the recorder; settings for record on/off and replay path; `thinking` option | `tests/test_llm_settings.py` additions |
| `src/agent_harness/__init__.py`, `spec.py` | new | `AgentSpec` and policies, config loader with unknown-key errors | `tests/agent_harness/test_spec.py` |
| `src/agent_harness/loop.py` | new | `Harness.run`: build messages, bind tools, stream, persist, stop | `tests/agent_harness/test_loop.py` with scripted model |
| `src/agent_harness/context.py` | new | context editing middlewares (clear-to-low-mark, state message, memory, reset policies) | `tests/agent_harness/test_context.py`, ported from `tests/graph_building/` context editing tests |
| `src/agent_harness/dispatch.py` | new | worker kinds, waves, cap, merge order, dispatch tools, resume | `tests/agent_harness/test_dispatch.py` |
| `src/agent_harness/records.py` | new | cost callback, usage rows, events, thread files (uses `ecgpipeline.worker_threads`, `run_records`) | unit tests |
| `src/agent_harness/control.py` | new | stop and checkpoint stop moved down from `graph_building/control.py` (V5 keeps importing the old module) | unit tests |
| `data/graph_building/agents/V6/` | new | config, copied prompts and skills, `task.py` | acceptance test |
| `data/reasoning_agents/V6/` | new | same | acceptance test |
| `tests/replay/` | new | trimmed V5 recordings and the acceptance tests | `testpr` |

V5 package directories and V5-only modules are not changed. Kernel changes that V5 picks up (the recorder in `chat_openai`) must be behaviour-neutral, shown by V5 self-replay and the existing tests. The builder and reasoning runners learn to load a V6 package through the existing package loader; that loader change is the only edit outside new files, and it is covered by a test that V5 still loads. It lands after the backend dedupe issue has merged the two reasoning package loaders into one.

## 12. Risks

- **Copy-paste during the transition.** V6 copies V5's prompts, and the harness re-implements loop code that V5 still uses, until V5 is deleted. Accepted; the copy has an end date (step 6).
- **Self-replay may not be clean** because of hidden nondeterminism (time stamps, dict order, parallel completion). Step 0 finds this before any harness code exists.
- **Recording size and privacy.** Requests contain patient context and source text. Recordings stay in run directories under `DATA_ROOT` like the runs; only trimmed synthetic or demo cases are committed.
- **Per-task spec growth.** If `AgentSpec` or a policy gains a field only one task uses, that is the fit-rule warning; the reviewer of each PR checks section 5 against it.
- **Naming.** `docs/v6/` is an older builder concurrency design, unrelated to the V6 versions here.

## 13. Open questions for Stan

1. OK to call the harness versions builder V6 and reasoning V6?
2. Section 6 rows 1 and 9: accept "always accumulate the thread" and "enforce the call cap during the stream" as deliberate changes, or keep today's behaviour as parameters?
3. Which demo case may be committed as a recording for the acceptance test (it contains the prompts and the case text)?
4. Section 5.3 `on_reset`: builder and reasoning do different things when context is cleared (hand-off and compact vs a warning). Keep both as a named strategy, or pick one for both as a deliberate change? (A contrarian reading of the fit rule says a strategy that only one task uses is a per-loop flag.)
