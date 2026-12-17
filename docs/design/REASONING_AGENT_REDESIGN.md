# Reasoning Agent V5: Design (approved)

Status: **approved** by Stan on 2026-10-29, after Mike's review in the Thesis room. Package: `data/reasoning_agents/V5` (Q1 resolved: V5, because a `V4` package already exists and stays runnable). V5 is merged on **master**; new work lands on master like other packages. This document supersedes the 2026-10-28 draft. Repo read at master `a9e7fd7`.

Decisions in one place (details in §6):
- ~~One lead agent, no workers (Q2).~~ **Superseded on master:** V5 uses one lead plus short-lived diagnosis workers — see `docs/reasoning_agent/REASONING_AGENT.md` §11 and `src/reasoning/lead_worker.py`.
- Checks are done by code only. There is no AI claim checker in any phase. The system is designed so the agent gets the evidence right the first time (Q3).
- The report follows the SBC 2022 ECG reporting guideline, §1.2, with code owning structure and folds (Q4, §2.8).
- Code infers the overlay (Q5). Memory lasts for one run only (Q6).
- Live mode is phase 2 and out of the demo: one run per slot, and only the newest queued slot runs next (Q7).
- Validation: a fake-model harness, then two runs by Stan, on 039c and on a window with real beats that Stan picks (Q8).
- Pre-close thresholds: at least 3 analysable beats, and a margin of more than 10% of the cut-off (Q10).
## 1. The current agent in brief (before V5)

Repo: `ECGPipelineMerged` at master `a9e7fd7`. Reference doc: `docs/reasoning_agent/REASONING_AGENT.md`.

**Where it sits.** After a graph exists, a recording goes through (1) the math engine (delineation, features, Rule formulas, `resulting_diagnoses`), (2) the deterministic Qualifier walk (`collect_active_qualifiers`), then (3) this agent, which reviews a prepared case file and writes an *overlay* (keep / enable / disable / restrict per diagnosis, optional per-beat rule overrides and ordering) plus a report. Triggered from the Diagnosis Reasoning window via `POST /api/signals/reason`.

**Files (backend, `src/app/`, ~10.7k lines):**

| File | Lines | Role |
|---|---|---|
| `reasoning_agent.py` | 975 | Package loader, prompt filling, `run_tool_loop` (stage loop), overlay apply |
| `reasoning_stages.py` | 928 | Stage config, candidate list, code gates per stage, contradiction / cited-feature checks, context reset |
| `reasoning_tools.py` | 1840 | `ReasoningSession`, `build_v2/v3/v4_tools`, `apply_review` validator (~270 lines) |
| `reasoning_pack.py` | 1116 | Builds the case file (diagnoses, metrics, qualifiers, excerpts, allowed links) as one text blob |
| `reasoning_report.py` | 1473 | 15 pydantic widget block types (text, figure, quote, table, evidence, trend, impression, strip, leads, gauge, changed, confidence, missing, fold, choice) |
| `reasoning_verify.py` | 345 | Claim check (STA-48): code checks structured claims, regex fired/not-fired, LLM for free-text claim/quote pairs |
| `reasoning_judge.py` | 1414 | Offline LLM judge over saved traces |
| `reasoning_cache.py`, `reasoning_log.py`, `reasoning_trace.py`, `reasoning_runs.py` | ~750 | Pickle+JSON cache per recording, JSONL event log, in-memory job threads |
| `diagnosis_*.py`, `qualifier_context.py`, `rule_cache.py` | ~1.8k | Walk, ranking, timeline, rule cache that the pack reads |

**Packages** (`data/reasoning_agents/`): `rules_only`, `V3` (single review stage), `V4` (current default). Note: **a package named `V4` already exists** (STA-47, "staged reasoning harness with code gates"). This design is a from-scratch redesign, packaged as `V5` (Q1).

**Current V4 flow** (`data/reasoning_agents/V4/config.yaml`): six fixed stages on one message list, each with its own tool subset, a hard tool-round cap of 10 and a code *gate*: `orient` (no tools, write a plan) → `hypothesise` (`record_hypotheses` for every code-supplied candidate) → `investigate` (13 inspect tools) → `draft` (`submit_draft`) → `verify` (re-open citations, "challenger") → `submit` (`submit_review` + `feedback`). `step_checks` run contradiction and cited-feature checks between steps; an LLM claim check runs at the end.

**Tools (V4):** `list_beats`, `inspect_feature`, `inspect_qualifier`, `inspect_quote`, `inspect_document`, `inspect_rule`, `inspect_trend`, `inspect_missing`, `list_earlier_sessions`, `describe_figure`, `case_overview`, `explain_path`, `record_hypotheses`, `submit_draft`, `submit_review`, `feedback`.

**Prompts and skills:** `prompts/system_prompt.txt` (59 lines), `prompts/human_prompt.txt` (7 lines but one ~4k-character paragraph), `prompts/stages/*.txt` (one per stage), skills `grounding.md`, `review.md`, `report.md` (110 lines), `widgets.md` (248 lines), `stages.md`.

**Outputs:** `data/generated/reasoning_cache/<run>_<graphstem>/<kind>/<dataset>/<name>_reasoning.{pkl,json,jsonl}`; the JSONL holds model calls, thoughts, tool calls with full results, validator rejections, final submission. The viewer renders the report blocks via `apps/viewer/src/components/report/*` (AnnotatedStrip, EvidenceCard, ThresholdGauge, FeatureTrend, ImpressionBanner, ...).

**UI today** (`apps/viewer/src/components/DiagnosisReasoningWindow.tsx`, 318 lines): two columns: a controls aside (agent select, `ContextTokensField`, Start / Restart, status line) and an `AgentHistory` event log. No coverage, cost, turn-context or memory panels.

**Run outputs available to me:** Stan's run 039c (`039c_reasoning.json` and `.jsonl`, current V4 package, model `openai/gpt-6-luna`, committed 28.10 21:23 Warsaw time). §1.1 gives what it shows and §1.2 checks the weaknesses below against it. Before that run arrived, the weaknesses were read from the package and code only.

**Weaknesses (structural):**
1. **Report is a widget grammar, not a report.** 15 block types, each with its own "do not write X" rules; the model spends its effort satisfying a schema and the output reads as a stack of small cards. Stan's verdict: "bad and uses little widgets".
2. **Fixed stages with code gates.** The harness, not the model, decides when to investigate or draft; caps of 10 rounds per stage force "unresolved items" through. Contradicts `AGENT_DESIGN_APPROACH.md` ("guide, not gates").
3. **Patch accumulation.** The human prompt is one paragraph of ~30 "do not" / "never" instructions repeated from skills and system prompt (exactly the anti-pattern the design doc names). The same rule (e.g. `{brace}` citation format, cannot_determine) appears in 3 places.
4. **Decision vocabulary is overlay-centric.** keep/enable/disable/restrict per packed diagnosis is a reviewer-of-math task, not a diagnostic report; ruled-out diagnoses must be listed one by one as impression blocks.
5. **The case file is one large text blob** rebuilt per run, with no turn structure, no persistent ledger and no cache-friendly ordering; context resets (`reset_reasoning_messages`) drop history.
6. **Fragile citations.** `{brace}` tokens plus `[label](scheme:id)` links validated by regex; many submit rejections are format, not reasoning.
7. **Two verification layers bolted on** (step checks plus a fresh-context LLM claim check) instead of tools that make wrong claims hard to state.
8. **No observability parity with the builder:** no per-turn cost, no request-size log in the UI, no coverage of which inputs were looked at.
9. **Three package generations in one tool builder** (`build_v2_tools`, `build_v3_tools`, `build_v4_tools`) and `if agent_name == "V4"` branches in `run_tool_loop`.

### 1.1 Observed in run 039c

Read with small python summaries of the two files. No report text or source quotes are copied here.

**Shape of the run.**
- It took 4 min 16 s (21:19:06 to 21:23:22 Warsaw time).
- There were 19 model calls, 74 tool calls, 14 rejections and 1 submission, across the six stages.
- All six stages ran, and five of them ended with `committed: false`. The verify stage ended "unresolved".

| Stage | Model calls | Tool calls | Prompt tokens | Completion tokens | Model time | Cost |
|---|---|---|---|---|---|---|
| orient | 1 | 0 | 31.5k | 0.2k | 4 s | $0.004 |
| hypothesise | 1 | 1 (`record_hypotheses`) | 49.1k | 2.7k | 25 s | $0.008 |
| investigate | 1 | 3 (2 `inspect_document`, 1 `inspect_missing`) | 53.1k | 0.1k | 4 s | $0.007 |
| draft | 3 | 3 (`submit_draft`, 2 rejected) | 192.0k | 10.5k | 80 s | $0.015 |
| verify | 10 | 64 (47 `inspect_rule`, 9 `inspect_qualifier`, 3 `inspect_quote`, 3 `inspect_feature`, 1 `inspect_document`, 1 `record_hypotheses`) | 747.4k | 4.5k | 57 s | $0.019 |
| submit | 3 | 3 (2 `submit_review`, 1 rejected; 1 `feedback`) | 259.9k | 7.7k | 69 s | $0.027 |
| **Total** | **19** | **74** | **1,333k** (876k cached, 66%) | **25.7k** | **238 s** | **$0.079** |

**Tokens and money.**
- Cost is not the problem. Provider prompt caching hit almost the whole previous prompt on 12 of 19 calls.
- The prompt grew from 31.5k to 90.2k tokens per call. The prompt-to-completion ratio was 52 to 1.
- The verify stage alone used 56% of all prompt tokens and 10 of the 19 calls.

**The input was empty, and nothing stopped the run.**
- The reasoning window (0 to 10 s) has no beats: `window_ordinals` is empty.
- All 46 `inspect_rule` results that succeeded returned one window with 0 beats, unsatisfied.
- All 3 `inspect_feature` calls returned `n = 0`.
- The math engine had 0 of 43 diagnoses active, with no R-peaks.
- The graph had no stored source quotes for the pack: `node_quotes` was empty, and all 3 `inspect_quote` calls failed with "valid sources: none".
- Only the patient fields and two context documents carried information.
- Nothing in code flagged "nothing to evaluate". The model saw it only at the end: its `feedback` asks for a "zero-beat summary tool", because it could not tell "rule inactive" apart from "rule not evaluable".

**How the 43 candidates were decided.**
- In `hypothesise`, the model called `record_hypotheses` once and decided all 43 before reading anything: 27 `ruled_out` and 16 `cannot_determine`.
- `investigate` therefore passed its gate at once (`hypotheses_are_terminal`) after 3 tool calls.
- In `verify`, 8 decisions moved from `ruled_out` to `cannot_determine`. The final ledger was 19 ruled out, 24 cannot determine and 0 confirmed.
- The overlay is `keep` on all 43, with 0 changes, 0 beat changes and no reordering. The whole run had no effect on the diagnosis view.
- Each of the 86 stored motivations has an action of `keep`, 0 citations, 0 R-peaks and empty grounds.

**Errors and retries.**
- `step_check` rejected 11 times: once in investigate and 10 times in verify, on every verify call. The message was the same each time: a cited "age" value of 2.0 and an ST-pattern value of 2.0 are "not consistent with the cache". This is a **false positive in code**. `_cited_feature_claims` (`reasoning_stages.py` l.534-566) takes the first number anywhere in a text that mentions a feature name, and its window test `feature not in window and feature not in text` is always false once the name appears in the text. The model could not fix a number it never claimed. Verify hit its 10-round cap and closed "unresolved".
- The brace-token validator rejected the same error twice (`submit_draft`, then `submit_review`): unknown `{...}` tokens for fields that `inspect_missing` had itself returned. The two tools disagree on valid ids.
- One `submit_draft` was rejected because one cannot-determine diagnosis was not named in the "missing" block.
- One `inspect_rule` call used an id that does not exist.

**Repeated or wasted work.**
- 47 `inspect_rule` calls, all distinct and one per rule, about 8 per turn in parallel. All returned empty windows. The model asked for a bulk tool in `feedback`.
- 9 `inspect_qualifier` reads came after the decisions were already made.
- `inspect_missing` returned the largest result (29 kB, truncated) for 44 missing fields.
- 18 of 19 `thought` events are empty, so the reasoning between tool calls cannot be inspected.
- No LLM claim-check events appear in the log.

**The committed report.**
- It has 4 `text` blocks and no other widget type, in the draft or in the final version.
- Block 0 is a 2-line "Reasoning" paragraph.
- Block 1 is a "not established" list of 20 bullets.
- Block 2 is a "cannot determine (missing evidence)" list of 24 diagnoses in 11 bullets.
- Block 3 is a one-line closing.
- The report's 44 `node:` links render as chips, which is the "little widgets" look.
- The report has no measurements, beats, figures or evidence references.
- One diagnosis appears in both lists, and the "not established" list contains a diagnosis the ledger marks `cannot_determine`.

**Wrong or unsupported conclusions.**
- 19 diagnoses were ruled out on a window with no beats and no features. Those are claims of absence with no evidence behind them. They should be undetermined because there are no analysable beats.
- The report never says that the recording window had no beats, which is the single most important fact about this case.
- The 24 undetermined calls are defensible on what the model was shown.

**Mike's question: bad reasoning, or only a bad format?** Mainly bad reasoning over what it was shown, made worse by the harness. The format is a secondary problem.
- The model decided before it looked.
- It treated "not evaluable" as "absent" for 19 diagnoses.
- It never surfaced the empty window.
- The harness gave it no evaluability fact.
- The harness spent half the run on a checker bug.
- The harness forced 47 single-rule reads.

The chip-list report is a real but secondary problem. With a perfect report format, this run would still have shipped 19 unsupported exclusions.

### 1.2 Weaknesses checked against the run

| # | Weakness (code reading) | Verdict in 039c |
|---|---|---|
| 1 | Widget grammar | **Partly.** No widget block types were used: 4 `text` blocks only. The widget look comes from 44 inline diagnosis-link chips in two bullet lists. The grammar still cost two rejections on brace tokens. |
| 2 | Fixed stages and gates | **Confirmed.** Hypothesise decided everything with no evidence. The investigate gate passed after 3 calls. Verify used 10 of 19 calls and hit its cap. |
| 3 | Patch accumulation in prompts | **Not testable** from a run log. |
| 4 | Overlay-centric decisions | **Confirmed.** `keep` was applied to all 43 and the run had no effect. |
| 5 | Text-blob case file, no cache-friendly ordering | **Partly contradicted.** Caching worked: 66% of prompt tokens were cached. Context growth (31k to 90k) and the absence of a ledger are confirmed. |
| 6 | Fragile citations | **Confirmed.** Brace-token rejections repeated across two stages. `inspect_missing` and the validator disagree on ids. |
| 7 | Bolted-on verification | **Confirmed and worse.** The code step-check is itself wrong (the number-matching bug above). No LLM claim check ran or was logged. |
| 8 | No cost or coverage observability | **Partly contradicted.** The log has per-call tokens, cached tokens and cost. Coverage, the request-size split and the UI are still missing. |
| 9 | Three tool-builder generations | **Not testable** from a run log. |
| N1 | **New:** no evaluability check. A window with no beats goes to the model as 43 ordinary candidates. | Root cause of the unsupported exclusions. |
| N2 | **New:** decisions are made before evidence, because `record_hypotheses` wants every candidate up front. | 43 decisions in call 2, before any read. |
| N3 | **New:** one-rule-per-call reads, with no bulk view per diagnosis. | 47 `inspect_rule` calls. |
| N4 | **New:** thoughts are not logged after the first call. | 18 of 19 are empty. |
| N5 | **New:** missing knowledge-base inputs (no stored quotes) are not surfaced as a case fact. | 3 failed `inspect_quote` calls. |
| N6 | **New:** the report can contradict the ledger, because it is written separately from the decisions. | One diagnosis appears in both lists, and one is in the wrong list. |
## 2. The V5 design

The old packages (`rules_only`, `V3`, `V4`) stay runnable, as the builder keeps V2-V4.

**Two phases.**
- **Phase 1** builds the loop, the stores, the tools, the report and the UI. Stan then runs it twice: on recording 039c (the zero-beat case) and on a window with real beats that he picks.
- **Phase 2** holds live mode, the re-ask cache, a wider evaluation and the full docs rewrite. Each is opened only when phase 1 gives a reason for it.

**Changes driven by run 039c and Mike's review:**
- an evaluability check runs first, and code pre-closes uncontested candidates (2.5);
- one `decide` tool replaces record/close/reopen (2.6);
- every report section has one owner, and code owns the structure and the folds (2.8);
- checks are done by code only, never by parsing numbers out of prose (2.11).

### 2.1 Goal (the job, stated once)

> Read one recording's evidence (ECG features and rule results from the math engine, the KB graph's diagnoses, rules, qualifiers and stored source quotes, the patient fields and uploaded documents, and earlier sessions on this recording) and write a diagnostic ECG report a clinician can read top to bottom. Every candidate diagnosis ends as present, absent, or undetermined, each backed by evidence items that point at a rule, a feature, a quote or a patient field. "Absent" needs evidence that the criterion was evaluated and not met; a criterion that could not be evaluated (no analysable beats, missing input) makes the diagnosis undetermined, never absent.

The overlay (keep / enable / disable / restrict) is no longer something the model writes. Code derives it from the diagnosis ledger (2.12).

### 2.2 Single agent

**Superseded (Q2):** The approved text below assumed no workers. Master V5 uses a lead plus diagnosis workers; see `docs/reasoning_agent/REASONING_AGENT.md` §11 and `src/reasoning/lead_worker.py`. Kept for historical context.

**Choice (2026-10-29): one lead agent does the whole job, with no workers in any phase (Q2).**

Reasons:
- The task is sequential and tool-heavy over one shared case: decisions interact through the same beats and the same features (a wide QRS bears on several diagnoses at once). Multi-agent splits pay off on decomposable, breadth-first work and cost the most on sequential tool work (kim2025scaling; zhu2025medagentboard; MAST failure modes, cemri2025mast; all via STA-28 §2.1).
- The context is small. A recording's case fits easily in one window, so there is no context boundary to split along, which is the condition under which the builder needed workers (it cannot hold whole books).
- Per-diagnosis workers were considered and rejected: they break cross-diagnosis consistency and duplicate reads of the same features.
- A fresh-context claim checker was considered and rejected by Stan (29.10). The agent aligns evidence with claims while it writes, and the tools make a mismatch visible at that moment (2.6, `write_report` preview). Code checks the structure at submit (2.11).

### 2.3 Turn loop (model-directed, no stage gates)

One run = one recording on one graph. A **turn** is one model call plus the tool calls it makes, exactly as in the builder, so Turn Context, Run Costs and the history views line up.

Default rhythm (an optional workflow in the `default_review` skill, not enforced):
1. Read the case facts and the ledger in the state message. The case facts come first: analysable beats in the window, unavailable inputs (for example "no stored quotes for this graph"), and patient fields present or missing. The ledger lists every candidate from the deterministic walk, with its math status. Rows that code already decided are shown as pre-closed, with their evidence (2.5).
2. Work the **open** rows: values near a threshold, qualifiers, patient context, documents, noisy beats. Use `inspect_diagnosis`, which accepts several diagnoses in one call, then the narrower reads.
3. Decide a row with `decide(diagnosis, status, evidence_items)` once its evidence is read. This is never done before reading. Deciding again replaces the row, and that includes a row code pre-closed, so the agent keeps the power to disable a fired rule.
4. Write Findings and Conclusion as the decisions settle (`write_report`). Code renders every other section.
5. `submit_report`: code checks completeness and commits.
6. `feedback` once.

The rhythm has no "hypothesise everything first" step. In 039c that step decided all 43 candidates before any read (N2).

There are no stage caps and no gates. What used to be gates becomes either code inference (the overlay), a recoverable tool error (`decide` with status `absent` on a diagnosis whose rules have no analysable beats returns `Error: status: Long_QT cannot be absent, its rules were not evaluated (0 analysable beats). Allowed: undetermined with reason "no analysable beats", or cite evidence that evaluates the criterion.`), or a fact in the state message ("4 of 11 diagnoses open, 30 pre-closed by code"). The stop condition is stated once in the job: the run ends when the report is submitted. A global turn cap (config, default 40) only protects cost; reaching it triggers the fallback in 2.11.

**Live mode (phase 2, out of the demo build).** Run 039c took 4 min 16 s, but live playback produces a slot every 10 s. Decision (Q7, option a): one run per slot. A slot that arrives while a run is going is queued. When the run ends, only the newest queued slot runs and the slots in between are dropped. Within that rule, code fingerprints each diagnosis's inputs (rule outputs on the slot's beats, feature summaries, patient fields; same idea as the V5 re-ask cache key in `ask_sections_cache.py`), so a later slot can seed unchanged rows from the previous slot and reopen only the changed ones, with a one-line reason in the state message. Slot-to-slot changes appear in the run's Progress panel. Phase 1 computes and stores the fingerprints only.

### 2.4 State and persistence

Reuse `RunState` (versioned stores, transactions, atomic manifests, Stop/Continue, crash-safe reload) through its store registry (`register_store` / `StoreSpec`). Stores for a reasoning run:

| Store | Content |
|---|---|
| `case` | Frozen inputs for this slot: candidate list with math status, beat index, evaluability facts, available patient fields and documents, graph path + mtime, fingerprints |
| `ledger` | One row per candidate: status (open / present / absent / undetermined), decided by (`code` or `agent`), evidence ids, missing fields, note, previous row when a decision is replaced |
| `evidence` | Evidence items with resolved refs and code-filled values, created by `decide` or by code pre-closing (2.5) |
| `report` | Model-owned sections (Findings, Conclusion) as Markdown with refs and embeds, last edited turn, and the list of rows whose decision differs from the math or from code's pre-close (shown in the Progress panel) |
| `checks` | Code check results per evidence item and per embed (ref resolved, value filled, data present) |
| `memory`, `tasks` | As in V5 (`write_memory`/`delete_memory`, `add_task`/`list_tasks`/`update_task`). Memory lasts for this run only (Q6). |
| `unlocked_tools` | As in V5 `skill_index.py` |

Two changes are needed in `run_state.py` to share it cleanly: the PID lock and blank-store set are builder-specific (`_acquire_builder_pid`, global `STORES`). A small `AgentRunState(run_dir, stores=...)` base that `RunState` and a new `ReasoningRunState` subclass, without changing builder behaviour (issue R2).

Run directory: `data/generated/reasoning_runs/<graph_run_key>/<kind>/<dataset>/<name>/` with `state/` manifests, `execution_log.jsonl` (same row format as the builder so `turn_context.py` can rebuild any turn), `cost.jsonl`, `report.md`, `report.json`. The existing `reasoning_cache/*.json` sidecar is still written on commit so the overlay toggle (`/api/signals/reason/applied`) keeps working.

### 2.5 Inputs, and what code puts where

The case file stops being one large text blob in the prompt. The candidate table goes into the ledger view (state message); everything else is behind tools. This keeps the prompt prefix fixed and the window small (hong2025contextrot, via STA-28 §2.5).

**Evaluability first (from 039c).** The case builder counts the analysable beats in the window. It also counts, per rule, the beats on which every input feature exists, and it lists inputs that are missing for the whole case (no stored quotes, no documents, missing patient fields). These facts open the state message and the report's Technical quality section. When a window has 0 analysable beats, it is reported as such. Every rule that depends on that ECG input becomes "not evaluable", not "not fired". "Not evaluable" is its own status, separate from absent. In 039c, this alone would have prevented the 19 unsupported exclusions.

**Code pre-closes the uncontested rows (Mike).** Before the first model call, code decides the rows that the math already settles, and writes evidence items for them:
- **Present**: every rule on the path fired on every analysable beat, no qualifier with a caveat is active, and no needed patient field is missing.
- **Absent**: the rule was evaluated on **at least 3 analysable beats**, did not fire on any of them, and every deciding value sits **more than 10% of the cut-off away from the cut-off** (|value - cut-off| > 0.10 x |cut-off|). The beat minimum is the config setting `preclose.min_beats` (default 3). The margin is one config setting, `preclose.margin_fraction` (default 0.10), which can be overridden per feature in `preclose.margin_by_feature` (Q10).
- **Undetermined, "not evaluable"**: the rule had 0 analysable beats or a missing input. Code writes this as a pre-closed row. The agent can still turn it into a decision from documents or patient context.
- **Open**: everything else, such as near-threshold values, fewer than 3 beats, partial beats, qualifiers with caveats, patient context or documents that bear on the row, and noisy beats.

The agent spends its turns on the open rows, and it can re-decide any pre-closed row with `decide`. A pre-closed "present" remains challengeable, which is how a fired rule gets disabled.

Pre-closing is only safe together with the evaluability check. In 039c a naive rule of "not fired, therefore absent" would have pre-closed all 43 rows as absent, which is exactly the model's error done by code. With the check, 039c opens with most rows pre-closed as "not evaluable", and only the rows that patient context or documents could change stay open.

### 2.6 Tools

All tools are defined from the first call; on-demand skills only change which are offered ("mask, don't remove"; lumer2026dontbreak, ji2025manus). Every tool returns `Error: <field>: <why>. Allowed: <valid values>.` on bad input (V5 `_error`). Docstrings name the product and carry one valid example (`input_examples`, wu2025advancedtooluse). Example labels below are illustrative.

**Read the case**

| Tool | Product | Valid example |
|---|---|---|
| `inspect_diagnosis(diagnoses)` | For one or more candidates, everything that decides each one: its rules with per-beat results and analysable-beat counts, the Rule > Qualifier > Diagnosis chain, active qualifiers, stored quote ids (or "none stored"), missing patient inputs, math status and pre-close reason. Merges today's `case_overview` and `explain_path`. It replaces the 47 one-rule reads seen in 039c. | `{"diagnoses": ["Right_Bundle_Branch_Block", "Long_QT"]}` |
| `inspect_rule(rule, beats)` | Formula, inputs and output per beat, as runs ("beats 0-7 true, 8 false"). | `{"rule": "Wide_QRS_Rule", "beats": "all"}` |
| `inspect_feature(feature, range, leads)` | Summary per lead over a beat range, plus the trend across cached slots when `range` spans slots. Merges `inspect_feature` + `inspect_trend`. | `{"feature": "qrs_duration", "range": "2-8", "leads": ["V1", "V2"]}` |
| `read_quote(quote_id)` | The stored source excerpt on a KB node, its source title and section. Merges `inspect_quote` + `inspect_qualifier`. | `{"quote_id": "q_17"}` |
| `read_patient(fields)` | Values for named patient fields, or the list of available and missing fields when empty. | `{"fields": ["age", "sex"]}` |
| `read_document(name)` | One uploaded patient-context document. | `{"name": "referral_note"}` |
| `missing_info(diagnosis)` | The smallest sets of missing patient values that would change this diagnosis, and how. Today's `inspect_missing`. | `{"diagnosis": "Left_Ventricular_Hypertrophy"}` |

**Record and decide**

| Tool | Product | Valid example |
|---|---|---|
| `decide(diagnosis, status, evidence_items, beats?, missing?)` | One tool replaces `record_evidence`, `close_diagnoses` and `reopen_diagnosis` (Mike). It writes one ledger row: present, absent or undetermined, or `open` to reopen. Each evidence item has a direction (supports / against / caveat), a one-line claim and refs. Code resolves the refs, fills the measured values and cut-points, and rejects refs that do not exist. It also rejects `absent` when the cited rules were not evaluable. Deciding again replaces the row: the old row is kept as history and its evidence ids are retired. The tool returns the evidence ids (E1, E2...) together with their resolved values, so the claims the agent writes later cite the same items it decided on. | `{"diagnosis": "Right_Bundle_Branch_Block", "status": "present", "beats": "all", "evidence_items": [{"direction": "supports", "claim": "QRS is wide in V1-V2 on every beat", "refs": ["rule:Wide_QRS_Rule@all", "feature:qrs_duration@2-8:V1,V2", "quote:q_17"]}]}` |

**Write the report**

| Tool | Product | Valid example |
|---|---|---|
| `write_report(section, markdown)` | Replaces one model-owned section (`findings`, `conclusion`). Other ids return `Error: section: measurements is rendered by code. Allowed: findings, conclusion.` Markdown with evidence refs `[E3]`, diagnosis links `[[Right_Bundle_Branch_Block]]` and widget embeds such as `{{gauge feature=qrs_duration lead=V1}}` (2.8). Code checks every ref and embed and returns a **preview** of the section as it will render, with the resolved values printed next to each `[E#]` ref and each embed (for example "[E3: qrs_duration V1 = 132 ms, cut-off 120 ms]"), so a mismatch between a claim and its evidence is visible while writing. | `{"section": "conclusion", "markdown": "Sinus rhythm. Right bundle branch block [E1][E2]."}` |
| `view_report()` | The rendered draft of the whole report, including the code-owned sections, with per-section word counts and any unresolved refs or embeds, using the same resolved-value preview. | `{}` |
| `submit_report()` | Final code checks (2.11), then commit. Returns the committed version or the list of fixable problems. | `{}` |

**Shared (V5, unchanged):** `read_skill`, `write_memory`, `delete_memory`, `add_task`, `list_tasks`, `update_task`, `feedback(capabilities, repeatability, context)`.

**On-demand (behind skills):** `compare_sessions(range)` (earlier sessions on this recording; `comparison` skill), `describe_figure(lead, beats)` (validated strip or figure embed with the lead and beat preview; `figures` skill).

Dropped: `list_beats` (beat index is in the case store and shown in tool results), `record_hypotheses` (the ledger plus `decide` replace it; in 039c it caused decide-before-reading), `submit_draft` (`view_report` shows the render any time), the JSON widget-block format and the `{brace}` tokens (2 repeated rejections in 039c). The 15 widget types themselves stay, as inline embeds in a closed grammar (2.8).

**One id vocabulary.** Every tool that names an id (`missing_info`, `inspect_diagnosis`, `read_patient`) returns ids in the exact ref form that `decide`, `write_report` and the embeds accept. In 039c, `inspect_missing` returned field ids that the brace validator then rejected.

### 2.7 Skills

| Skill | Kind | `when:` line | Content |
|---|---|---|---|
| `case_inputs` | prefix | When reading what the math engine, the walk and the KB already decided. | What features, rules, qualifiers, quotes and patient fields are; beats and slots; that the walk's candidate list is complete for this graph; that qualifiers are read here, never fired by math. |
| `ecg_report` | prefix | When writing or revising report sections. | The report outline (2.8), its voice, the SBC order for Findings, how refs, diagnosis links and embeds render, the two sections the model writes, and the widget rules: one sentence per widget on when to use it plus one valid example. |
| `default_review` | on-demand | When reviewing a recording with no more specific operator goal. | Suggested order of 2.3, with three short canonical trajectories: a pre-closed "present" that is kept, with a qualifier caveat; an open row decided undetermined for a missing field; and a window with no analysable beats, where the trajectory reads documents, keeps the not-evaluable rows and lets the code-owned sections carry the report. |
| `comparison` | on-demand, unlocks `compare_sessions` | When the recording has earlier sessions or a live slot changed. | How to read and report changes. |
| `figures` | on-demand, unlocks `describe_figure` | When a waveform picture would make a finding clearer. | Which leads and beats illustrate which findings. |

Each rule lives in exactly one place: a docstring, one skill, or code.

### 2.8 Report format

**Basis.** The outline follows the ECG report structure in the SBC 2022 guideline on ECG analysis and reporting, §1.2 (Samesima et al. 2022): technical quality first, then a description in a fixed order, then a conclusion in standard terms. Measurement and terminology conventions follow the AHA/ACCF/HRS recommendations (Mason et al. 2007; Kligfield et al. 2007). The layering of detail follows work on how clinicians use model explanations (Tonekaboni et al. 2019; Cai et al. 2019) and on presenting risk information so it is understood (Garcia-Retamero and Cokely 2013): the decision-relevant facts are visible, and the proof sits one or two clicks below the line that needs it. Full references are in §7. This document cites them only and copies no guideline text.

**Owners.** C = code renders it from the stores. M = the model writes it with `write_report`. Sections that only restate the stores are rendered by code, so the report cannot contradict the ledger. In 039c the hand-written lists put one diagnosis in both lists and one in the wrong list (N6).

| # | Section | Owner | Visible at first glance | Folded |
|---|---|---|---|---|
| 0 | **Header note** | C | One line: automated interpretation that requires physician review. | What the system does and its known pitfalls. |
| 1 | **Technical quality** | C | One line: analysable beats, noisy or missing leads (for example "12 analysable beats, lead V2 noisy"). With 0 beats it states that the window cannot be interpreted, and the report goes straight to Not assessed. | Per-lead quality detail. |
| 2 | **Findings** | M | Walks the SBC order (rhythm and rate, P and PR, axis, QRS, ST-T, QT and U) but writes only abnormal, borderline or morphology items. Each claim cites `[E#]`, with its decisive widget inline. Normal items collapse into one code-rendered line, "Within normal limits: rate, PR, axis, QT", which opens the full Measurements table. | Nothing else. The within-normal-limits line is the only door to the normal values, and there is no separate "show all" fold. |
| 3 | **Conclusion** | M | Primary statements in standard terms first, then secondary ones worded "suggests..." or "consider...". `submit_report` checks that every present diagnosis appears here. | Each diagnosis expands (a code-built fold) to its evidence: the values against their cut-offs, its widget and the rule that fired. A second fold inside holds the source excerpt and the raw rule trace. There is no separate evidence appendix. |
| 4 | **Measurements** | C | Reached through the within-normal-limits line. | One table: rate, PR, QRS, QT/QTc, axis, per lead where relevant, with analysable-beat counts. This is the only place numbers for normal values appear. |
| 5 | **Not assessed** | C | Every item named in the visible line, for example "QT not assessed: no beats". Serious diagnoses are flagged. | The reasons and the data that would settle each item (from `missing_info`). |
| 6 | **Considered and excluded** | C | One collapsed line, "N ruled out". | The ruled-out diagnoses grouped by category, one line each: the criterion, the evaluated beats and the value against its cut-off. |

Summary and Interpretation as separate sections are gone; the Conclusion replaces them. The old "Changes" section leaves the report: rows whose decision differs from the math or from code's pre-close, and in phase 2 slot-to-slot changes, appear in the run's Progress panel, because they describe how the agent worked, not the ECG.

**Serious flag.** Code decides which not-assessed diagnoses are serious, never the model. It reads a `severity` flag on KB diagnosis nodes. If the graph has no such flag, it reads the config list `serious_diagnoses`.

**Fold rule.**
- A fold may hide detail, but never something that changes what the doctor does.
- Nothing sits more than two clicks below the line it explains.
- Code owns the fold state, using the same abnormal-or-borderline test as the widgets. The model writes content and never decides what is folded.
- Export and print expand every fold.

**Widgets.** All 15 existing widget types stay (`apps/viewer/src/components/report/*`, V4 `widgets.md`): text, figure, quote, table, evidence, trend, impression, strip, leads, gauge, changed, confidence, missing, fold, choice. They become inline embeds in the Markdown, and code fills every value from the stores; the model chooses placement only.
- `text` is the Markdown itself.
- `fold` and `choice` are the components code uses to build the folds above (for example the evidence fold under each conclusion and the by-category list under "N ruled out"). The model does not place them.
- The other twelve are placeable embeds, for example `{{gauge feature=qrs_duration lead=V1}}`, `{{strip lead=V1 beats=2-4}}`, `{{trend feature=qt_interval range=0-8}}`, `{{quote id=q_17}}`, `{{missing diagnosis=Long_QT}}`.

Rules, kept in the `ecg_report` skill:
- Use a widget only next to the claim it supports, and only when the value is decisive or borderline.
- Use a gauge for a value against its cut-off, and a strip for morphology the text describes.
- A normal value far from any cut-off gets no widget; it lives in the Measurements table only.
- The skill gives one sentence per widget on when to use it, plus one valid example, with no "do not" lists.

**Embed behaviour.**
- A widget that names a valid feature and lead with no data renders "not measured" in the report and in the preview, and the item belongs in Not assessed.
- A widget that names an unknown feature or lead returns a recoverable `Error: feature: qrs_widht is not a feature. Allowed: qrs_duration, pr_interval, ... Example: {{gauge feature=qrs_duration lead=V1}}`.
- Diagnosis links `[[Id]]` render as plain text links, not chips.

**Closed embed grammar.** The old `{brace}` parser bug class is removed by a closed grammar: an embed is `{{name key=value ...}}`, where `name` is one of the twelve placeable widget names, each name has a fixed set of keys, and each value is an id, a lead, a beat range (`2-4`, `all`) or a comma list of those. Nothing else between `{{` and `}}` parses. Single braces are plain text and are never interpreted. Evidence refs are `[E#]` and diagnosis links are `[[Id]]`, both resolved against the stores.

Source-stated certainty only appears when the stored quote states it (Stan's 18.10 decision 7), through the `confidence` widget.

### 2.9 Prompt structure and caching

Frozen prefix (cache markers as in V5 `ContextEditingMiddleware`):
1. System: the job (2.1), about 15 lines, positive, no persona, no version history.
2. Prefix skills `case_inputs`, `ecg_report`, the skill index from `when:` lines.
3. Tool schemas (all defined).
4. Human task: recording id, graph, slot range, optional operator goal. Stable for the run.

Then the transcript, then **one trailing state message** each turn (never a cache-marker host): case facts first (analysable beats, inputs unavailable for the case), then the ledger view (diagnosis, math status, current status, decided by code or agent, evidence count, pre-close reason). The open rows are listed first, and the pre-closed rows are summarised by group, then the report outline with word counts and unresolved refs, open tasks, memory notes, turn number and token use. Clearing uses V5's high/low marks with one-line stubs; a successful `decide` or `write_report` result becomes a stub once its content is in the stores, because the state message and `view_report` carry it.

### 2.10 Cost and size logging

Reuse `graph_building/cost.py` unchanged (`append_cost_row` per model call with `agent: lead`, turn, tokens, cached tokens, usd), `_record_request_size` estimates (system / tools / messages / state), and the `RunLogs` streams. Add per-run totals (and per-slot totals in phase 2). That makes `RunCostPanel`, `CostTurnChart` and `ContextFillBar` work without changes.

Log every thought. In 039c, 18 of 19 thought events were empty. Log reasoning text, or the provider's reasoning summary when that is all it returns, into `execution_log.jsonl`, so that a bad decision can be traced to the turn that made it.

### 2.11 Checks and failure recovery

**Checks are done by code only (Stan, 29.10).** There is no AI claim checker. The agent is set up to be right the first time: `decide` stores the evidence behind each diagnosis, the claims cite those same items, and the `write_report` preview shows the resolved values next to each ref. Code checks:
- after each `write_report`: every `[E#]` exists, every embed parses and names a valid feature, lead or id, every `[[Id]]` is a candidate, and every diagnosis named as present in the text is present in the ledger;
- at `submit_report`: no row is still `open` (an open row can be left as undetermined, with a reason); every present diagnosis appears in the Conclusion; every present or absent row has evidence; every ref and embed resolves.

The checks work on structure, never on numbers parsed out of prose. The model never types a measured value: code fills values from refs and embeds. This removes the 039c failure, where the step-check misread a number and rejected 11 times with nothing the model could fix (`reasoning_stages.py` l.534-566). Every check error names the exact field and the allowed values. When the model repeats the same failing call 3 times, the error is downgraded to a warning shown in the Progress panel, so a check bug cannot consume the run.

**Failure recovery.**
- Bad tool input: recoverable error with allowed values; the model retries.
- Model/API error: retry with backoff (builder runner policy); the turn is persisted before each call, so a crash resumes from the last manifest via Continue.
- Turn cap reached or no submit: code assembles a ledger-only report (all code-owned sections, with the Conclusion listing the ledger's present rows and math status for still-open rows) flagged as incomplete. The viewer never shows an empty report.
- Graph or delineation changed since the run: existing invalidation rule (GraphML mtime + R-peaks) marks the run stale.

### 2.12 What code infers (so the model does not have to)

- The candidate list and math status (deterministic walk, as today).
- The overlay (Q5): present + math fired = keep; present + not fired = enable; absent + fired = disable; present on a beat subset = restrict. Order: present by evidence weight, then math order.
- Case evaluability: analysable beats per window and per rule, and inputs missing for the whole case. "Not evaluable" is a distinct status from "not fired".
- Pre-closed ledger rows for uncontested candidates, with evidence (2.5). The agent can re-decide them.
- Measured values, cut-points, units, quote text and sources behind every ref and embed.
- The Header note, Technical quality, the within-normal-limits line, Measurements, Not assessed (with the serious flag) and Considered and excluded sections, all folds and their state (2.8).
- The list of rows that differ from the math or from code's pre-close, for the Progress panel.
- (Phase 2) Which rows to seed or reopen on a new slot (fingerprints).
- Citation and embed validity (closed grammar instead of `{brace}` tokens and allowed-link regexes).
## 3. Lessons from V5 (with code locations)

All paths are under `ECGPipelineMerged/`. Each lesson says what the V5 reasoning agent takes from it.

1. **The whole agent is the unit of design.** Goal, tools, skills and prompts are written together; a misbehaving run is fixed by changing a tool, a skill or the job statement, never by adding a "never do Y" line. `docs/design_principles/AGENT_DESIGN_APPROACH.md`. *Take:* the reasoning prompt is short and positive; every rule lives once, in a tool docstring or one skill.
2. **Lead plus short-lived workers with typed results.** The lead plans and decides; workers get one section in their first message, return findings with `submit_finding`, then `finalize`; workers are not kept. `data/graph_building/agents/V5/README.md`, `src/graph_building/lead_worker.py` (`ask_sections` l.2218, `make_ask_sections_tool` l.3901), `src/graph_building/workers.py`. *Take:* one lead writes the report. The reasoning agent has no workers; only the idea of typed tool results carries over.
3. **Versioned RunState, one source of truth.** In-memory stores frozen per version, `write()` transactions, atomic manifest persistence, crash-safe reload, a store registry (`register_store`, `StoreSpec`). `src/graph_building/run_state.py` (`RunState` l.1048, `Transaction` l.450, `Persister` l.654, `register_store` l.114). *Take:* reasoning stores (case, ledger, evidence, report, checks, memory, tasks) registered as StoreSpecs; Stop/Continue for free.
4. **Partial merge of worker results.** Identical items merge quietly, a real conflict keeps the item applied first and drops its dependents, nothing raises, the accepted part is one transaction. `run_state.py` `apply_worker_result` l.1948, `_attach_dependent` l.1939, `_lead_note` l.1870. *Take:* not used, because there are no workers. Re-deciding a ledger row keeps the old row as history instead.
5. **Ledger with an explicit close.** Sections have status and open questions; `finish_sections` waits until every finding is decided, `fail_sections` reports what was rejected. `src/graph_building/section_ledger.py` (`finish_section` l.1353, `finish_sections` l.1555, `render_ledger_view` l.847, `ready_to_finish_section_ids` l.776). *Take:* a **diagnosis ledger**: one row per candidate with status open / present / absent / undetermined, written by one `decide` call with its evidence. Re-deciding replaces the row. Code pre-closes the uncontested rows. The report's code-owned sections render from the ledger, so they cannot drift from it.
6. **Re-ask cache keyed on question + node fingerprint.** Same question on unchanged nodes returns the stored result without a worker. `src/graph_building/ask_sections_cache.py`, `run_state.py` `_cache_entry_key` l.1925. *Take (phase 2):* evidence lookups keyed on (diagnosis, question, fingerprint of the recording slot and the graph mtime), so reruns on the same recording are nearly free. Phase 1 only computes and stores the fingerprints.
7. **Frozen prefix plus one trailing state message (prompt caching).** System prompt, prefix skills and tool schemas never change; the ledger view, memory, open tasks and counts are injected as one trailing HumanMessage each turn; at most four cache markers; batched clearing between a high and low token mark with one-line stubs, no summary model call. `src/graph_building/context_editing.py` (module docstring, `ContextEditingMiddleware` l.1109, trailing state l.1246-1311, `_place_playbook` l.1209). Config: `agents/V5/config.yaml` `context_editing`. *Take:* identical structure; the case file moves out of the prompt into tools and the ledger view.
8. **Request-size logging.** Each model call records an estimate of system / tools / messages tokens next to billed tokens. `context_editing.py` `_record_request_size` l.1650, `estimate_lead_request_size` l.451. *Take:* same, so the Turn Context panel can show what filled the window.
9. **Cost logging per turn and per agent.** One row per model call to `cost.jsonl` via the RunState log streams; cumulative series and per-tool token shares. `src/graph_building/cost.py` (`append_cost_row` l.77, `cost_breakdowns` l.170, `align_cost_turns` l.249), `run_state.py` `LOG_STREAM_COST` l.887, `workers.py` `attach_worker_costs` l.475. *Take:* reuse unchanged; the Run Costs panel then works as is.
10. **Recoverable tool errors.** A bad argument returns `Error: <field>: <why>. Allowed: <valid values>.` instead of raising, so the model fixes and retries. `lead_worker.py` `_error` l.142. *Take:* every reasoning tool returns this shape; no separate "if a tool errors, retry" prompt text.
11. **Playbook and memory as durable notes.** `playbook.py` (`update_playbook_ops` l.286, `render_playbook` l.381), `write_memory` / `delete_memory`; injected each turn. *Take:* memory for this run only (Q6); no cross-run playbook.
12. **Skills by `when:` line, tools unlocked by `read_skill`.** Prefix skills sit in the system prompt; on-demand skills unlock their tools. `src/graph_building/skill_index.py`, `tools.py` `read_skill_tool` l.959, `agents/V5/config.yaml` `prefix_skills` / `on_demand_skills`. *Take:* same mechanism; rare tools (trend, earlier sessions, figure) behind skills.
13. **Tool descriptions name the product of the call and show valid input.** `src/graph_building/tool_descriptions.py`, `tool_catalog.py` (what the model sees is rendered for the Agent Instructions tree). *Take:* each reasoning tool has a one-line product plus a valid example (Section 2.6).
14. **Code fills what it can infer.** Writes cite finding ids; code expands quotes, derives sources, marks findings created/merged. `README.md` §3, `src/graph_building/tree_write.py`, `quote_spans.py`. *Take:* the agent cites evidence ids and places widget embeds; code renders values, quotes, widgets, folds and links into the report.
15. **Task list owned by the agent** (`tasks.py` `get_task_tools` l.45) and **one `feedback` call** at the end (`tools.py` `feedback_tool` l.1639). *Take:* both, unchanged.
16. **Turn reconstruction for the UI.** `src/graph_building/turn_context.py` rebuilds the indexed context at any turn from `execution_log.jsonl`. *Take:* write the reasoning run log in the same format so Turn Context works without a fork.
## 4. UI: three panels mirroring Build Knowledge Base

Build Knowledge Base today (`apps/viewer/src/components/kb/BuildKbWindow.tsx`): **left** pane (sources / graph, `SourceSelectionPanel`), **center** pane with a Description / Progress toggle (`AgentDocsTree` for the package docs; `ContextTokensField` + run controls + `ToolHistoryFilter` + `FoldAllButtons` + `BuilderHistory`), **right** pane with tabs Source Coverage (`SourceCoveragePanel` in `VisitHeatmap.tsx`), Run Costs (`RunCostPanel`), Subagents (`SubagentsPanel`), Turn Context (`TurnContextPanel`), Memory & Rules (`RunMemoryPanel`); panes resize with `PaneSplit`.

Diagnosis Reasoning today (`DiagnosisReasoningWindow.tsx`): one controls column and one `AgentHistory` log.

New Diagnosis Reasoning window, same shell, same CSS classes (`kb-builder-*` renamed to a shared `agent-window-*` or reused as is), same `PaneSplit` geometry:

```
+------------------+-------------------------------------------+-------------------------------+
| LEFT: Case       | CENTER: Report | Progress | Agent         | RIGHT tabs:                   |
|                  |                                           | Evidence Coverage | Run Costs |
| case facts banner| Report: SBC-ordered report with folds,    | Turn Context | Memory & Tasks |
| recording + slot | [E3] refs open the evidence drawer,       |                               |
| graph (read-only)| widget embeds inline                      |                               |
| patient fields   | Progress: run controls, context limit,    |                               |
|  (available /    | tool filter, fold all, history by turn,   |                               |
|   missing)       | decision changes vs math / pre-close      |                               |
| documents        | Agent: package docs tree + operator goal  |                               |
| candidate list   |                                           |                               |
|  w/ math + ledger|                                           |                               |
|  status          |                                           |                               |
+------------------+-------------------------------------------+-------------------------------+
```

**Left: Case** (role of Select Sources). What the agent works from: recording and slot range, graph path, patient fields (available vs missing), uploaded documents, and the candidate list with math status and live ledger status (each row marked "code" or "agent", and pre-closed rows folded by group). At the top is a **case facts banner**: analysable beats in the window, and inputs that are missing for the whole case. In 039c it would have read "0 analysable beats, no stored quotes" before anything else. Clicking a candidate scrolls the report and filters the history to that diagnosis's tool calls. Reuse: `PaneSplit`, list styles from `SourceSelectionPanel`; `OperatorNoteField` for an optional operator goal.

**Center** (same toggle pattern as Description / Progress):
- **Report**: the rendered report (2.8). New `ReasoningReportView`: a Markdown renderer with handlers for `[E#]` refs (open the evidence drawer, which also shows the code check results), `[[Id]]` text links and `{{...}}` widget embeds. Embeds reuse the existing report widget components in `apps/viewer/src/components/report/*` (`AnnotatedStrip`, `ThresholdGauge`, `FeatureTrend`, `EvidenceCard`, `ContiguousLeadMap`, `ImpressionBanner`, `ChangedSinceLastRun`, `ConfidenceLabel`, `MissingPatientInfo`, `ConflictDecision`, with data from `widgetData.tsx`). Folds follow the state code sends; export and print open all of them. A widget with no data shows "not measured".
- **Progress**: `ContextTokensField`, Start / Stop / Continue, `ToolHistoryFilter`, `FoldAllButtons`, and `BuilderHistory` fed from the reasoning `execution_log.jsonl`, so turns, checkpoints and thoughts look exactly like the builder's. It also shows the decision changes (rows that differ from the math or from code's pre-close) and any check warnings.
- **Agent**: `AgentDocsTree` showing the package's prompt, skills and tool descriptions as the model sees them (needs a `tool_catalog` for reasoning packages).

**Right tabs** (mapping per builder panel):

| Builder tab | Reasoning tab | What it shows | Reuse |
|---|---|---|---|
| Source Coverage | **Evidence Coverage** | Heatmap: rows are candidate diagnoses, grouped by ledger status and by who decided them (code or agent). Cells are input kinds (rules, features, qualifiers, quotes, patient fields, documents), and the colour means not evaluable, inspected, or cited in evidence. Shows at a glance which diagnoses were decided on thin evidence. | `VisitHeatmap` is already parametric (`countOf`, `formatCount`, `tone`, `activeClass`); map diagnosis to `VisitFile`, input kind to `VisitSection`. |
| Run Costs | **Run Costs** | Cost per turn, cumulative, per tool token share (and per slot in phase 2). | `RunCostPanel`, `CostTurnChart`, `ContextFillBar` unchanged once the API returns a `BuilderRunStatus`-shaped `cost` block. |
| Turn Context | **Turn Context** | What filled the window at the selected turn: prefix, state message, stubs, request-size estimate vs billed tokens. | `TurnContextPanel`, with the fetcher passed as a prop instead of the hard-wired `fetchBuilderTurnContext`. |
| Memory & Rules | **Memory & Tasks** | Memory notes (this run only) and the task list. | `RunMemoryPanel` with an injected fetcher. |

The builder's Subagents tab has no reasoning twin, because the reasoning agent has no workers.

Refactor needed for reuse: `TurnContextPanel` and `RunMemoryPanel` call builder fetchers directly (`fetchBuilderTurnContext`, `fetchBuilderMemory`); add a `fetcher` prop (default = builder) so both windows share them. The backend side is a reasoning twin of each builder route reading the reasoning run dir.

## 5. Implementation plan (Linear-sized issues, two phases)

Implementation PRs target **master** (V5 merged).

Tags:
- **grok-4.6** for work that decides the agent design itself: prompts, skills, tool semantics and evaluation.
- **composer-2.5** for mechanical backend and UI work against a fixed spec.

### Phase 1: the loop, stores, tools, report and UI, then two runs by Stan

| # | Issue | Tag | Depends on |
|---|---|---|---|
| R1 | Package skeleton `data/reasoning_agents/V5`: config (including `preclose.min_beats`, `preclose.margin_fraction`, `preclose.margin_by_feature`, `serious_diagnoses`), system prompt, human task, skill files with `when:` lines (including the three trajectories in `default_review` and the widget rules in `ecg_report`), README. No references to old versions. | grok-4.6 | none |
| R2 | Extract an `AgentRunState` base from `RunState` (pluggable stores and lock name). Builder behaviour stays the same and the builder tests stay green. | composer-2.5 | none |
| R3 | `ReasoningRunState`: stores `case`, `ledger` (with decided-by and replaced-row history), `evidence`, `report`, `checks`, `memory` (per run), `tasks`, `unlocked_tools`; run dir layout; manifests; Stop / Continue. | composer-2.5 | R2 |
| R4 | Case builder: candidate list, math status, beat index, **evaluability** (analysable beats per window and per rule; inputs missing for the whole case, such as stored quotes, documents and patient fields), and per-diagnosis fingerprints (stored only). It reuses pieces of `reasoning_pack.py` and writes the `case` store instead of a text blob. | composer-2.5 | R3 |
| R4b | **Code pre-closing**: present, absent and not-evaluable rows with evidence items (2.5). Absent needs at least 3 analysable beats and every deciding value more than 10% of the cut-off away from it; both are config settings, the margin overridable per feature. Unit tests: a zero-beat window in which no row ends absent, and near-threshold and 2-beat cases that stay open. | grok-4.6 (rules) + composer-2.5 | R4 |
| R5 | Read tools: `inspect_diagnosis` (batched), `inspect_rule`, `inspect_feature`, `read_quote`, `read_patient`, `read_document`, `missing_info`, ported from the `reasoning_tools.py` payload functions. One id vocabulary across all tools, the V5 error shape, and docstrings with examples. | grok-4.6 (docstrings) + composer-2.5 (port) | R4 |
| R6 | Evidence ref grammar and resolver (`rule:`, `feature:`, `quote:`, `patient:`, `doc:`) and the single `decide` tool. Re-deciding replaces the row, evidence ids are returned with their resolved values, and `absent` is rejected on rules that were not evaluated. | grok-4.6 | R3, R4b |
| R7 | Report store with the new sections (2.8): `write_report` for `findings` and `conclusion` only; the closed embed grammar (`{{name key=value}}`, `[E#]`, `[[Id]]`) and its validation, with "not measured" for valid embeds without data and a recoverable error with a valid example for unknown features or leads; the preview with resolved values next to each ref and embed; `view_report`; code rendering of Header note, Technical quality, the within-normal-limits line, Measurements, Not assessed (serious flag from the KB `severity` flag or the config list), Considered and excluded, and the fold tree with its state (abnormal-or-borderline test). Decision changes go to the run record for the Progress panel, not the report. Output to `report.md` and `report.json`. | composer-2.5 | R6 |
| R8 | Code checks: after each `write_report` (refs, embeds, links, present diagnoses named in text match the ledger) and at `submit_report` (no open rows; every present diagnosis is in the Conclusion; evidence on present and absent rows; every ref and embed resolves). Results go to the `checks` store. Repeated identical failures are downgraded to warnings. Overlay inference. The legacy cache sidecar is still written. No AI checker, no workers. | grok-4.6 | R6, R7 |
| R9 | Turn loop on `ContextEditingMiddleware`: frozen prefix, trailing state message (case facts, ledger view, report outline, tasks, memory), stubbing of committed writes, request-size and cost logging, **thought logging**, `execution_log.jsonl` in builder format. | composer-2.5 | R3, R5 |
| R11 | Fallback ledger-only report and turn-cap handling. | composer-2.5 | R7, R9 |
| R12 | API: start / stop / continue, run status with a `cost` block, history outline, turn context, memory, coverage, decision changes and report routes for reasoning runs. | composer-2.5 | R3, R9 |
| U1 | Panel refactor: fetcher props for `TurnContextPanel` and `RunMemoryPanel`; a window shell shared with `BuildKbWindow` (panes, toolbar, `PaneSplit`). The builder looks unchanged. | composer-2.5 | none |
| U2 | New Diagnosis Reasoning window: Case pane with the case facts banner, a center toggle for Report / Progress / Agent (Progress shows decision changes and check warnings), and right tabs Evidence Coverage, Run Costs, Turn Context and Memory & Tasks. | composer-2.5 | U1, R12 |
| U3 | `ReasoningReportView`: report view with code-owned folds (two clicks maximum, export and print expand all), `[E#]` refs that open the evidence drawer with code check results, `[[Id]]` as text links, and `{{...}}` widget embeds that reuse the existing `report/*` widget components, including "not measured". | composer-2.5 | R7, U2 |
| U4 | Evidence Coverage tab on `VisitHeatmap`, with code and agent rows shown separately. | composer-2.5 | R8, U2 |
| E1 | Dry-run harness with a fake model (no LLM calls in tests), including a 039c-shaped fixture with zero beats and no stored quotes. Then **Stan runs the agent twice**: on 039c and on a window with real beats that he picks. Compare with the old run on turns, wall time, unsupported exclusions, report-ledger mismatches and check rejections. | grok-4.6 | R8, R9, R11, U3 |
| D1 | Short docs: `docs/reasoning_agent/REASONING_AGENT.md` section for the new package. | composer-2.5 | R8, U2 |

**Parallel tracks in phase 1:**
- R1, R2 and U1 start at once.
- After R4, R4b and R5 run in parallel, and R9 runs alongside R6 and R7.
- The UI work (U2 to U4) proceeds against stubs of R12's API.
- E1 closes phase 1.

### Phase 2: decided from the phase-1 runs

Each item is opened only if the phase-1 runs, and any follow-up runs Stan approves, give a reason for it.

| # | Issue | Tag | Opened if |
|---|---|---|---|
| R10 | Live slots (out of the demo): one run per slot, a slot arriving mid-run is queued, and only the newest queued slot runs when the current run ends (Q7 a). Fingerprint seeding and reopening of rows, slot changes in the Progress panel, per-slot cost totals, hook into `live_session.py`. | grok-4.6 (policy) + composer-2.5 | Phase-1 wall time and turn counts are known. |
| R14 | Re-ask cache on (diagnosis, question, fingerprint). | composer-2.5 | Reruns on unchanged input show repeated reads. |
| E2 | Evaluation on a fixed set of recordings, judged with `reasoning_judge.py` against the old V4. | grok-4.6 | Phase 1 is accepted. |
| D2 | Full docs rewrite and an `AGENT_DESIGN_APPROACH.md` line. | composer-2.5 | Phase 2 items have landed. |

## 6. Questions, resolved

1. **Name.** Resolved: `data/reasoning_agents/V5`. The existing `V4` (STA-47 staged harness) stays as it is.
2. **Multi-agent scope.** Resolved in this doc (2026-10-29): one lead agent, no workers. **Superseded on master:** V5 lead + diagnosis workers (`docs/reasoning_agent/REASONING_AGENT.md` §11, `src/reasoning/lead_worker.py`).
3. **Claim checker.** Resolved: code checks only, in every phase (Stan, 29.10). The agent aligns claims with evidence while writing, helped by the resolved-value preview. R13 and the Checks tab are removed from the plan.
4. **Report outline and owners.** Resolved: the SBC 2022 §1.2-based outline in 2.8, with the model writing Findings and Conclusion and code owning everything else, including the folds.
5. **Overlay.** Resolved: code infers keep / enable / disable / restrict from the ledger.
6. **Memory across recordings.** Resolved: memory lasts for one run only. No cross-run playbook.
7. **Live mode.** Resolved (phase 2, out of the demo): option (a). One run per slot; a slot arriving mid-run is queued, and only the newest queued slot runs when the current run ends.
8. **Why 039c has no beats.** Resolved for validation: the fake-model harness has a 039c-shaped zero-beat, no-quote fixture, and Stan runs the agent on 039c and on a window with real beats that he picks.
9. **Mike: primitives.** Resolved by Mike's review: the ledger, the single `decide` call and code pre-closing are enough. Evidence that bears on several diagnoses is cited by the same refs in each `decide`.
10. **Pre-close thresholds.** Resolved: absent only when evaluated on at least 3 analysable beats and every deciding value is more than 10% of the cut-off away from it. The margin is one config setting, overridable per feature.

## 7. Sources

**Report format**
- Samesima N, et al. Brazilian Society of Cardiology Guidelines on the Analysis and Issuance of Electrocardiographic Reports, 2022. Arq Bras Cardiol 2022;119(4):638-680. doi:10.36660/abc.20220623 (§1.2, report structure).
- Mason JW, et al. Recommendations for the standardization and interpretation of the electrocardiogram, Part II: electrocardiography diagnostic statement list (AHA/ACCF/HRS). J Am Coll Cardiol 2007. doi:10.1016/j.jacc.2007.01.025
- Kligfield P, et al. Recommendations for the standardization and interpretation of the electrocardiogram, Part I (AHA/ACCF/HRS). Circulation 2007. doi:10.1161/CIRCULATIONAHA.106.180200
- Tonekaboni S, et al. What clinicians want: contextualizing explainable machine learning for clinical end use. Machine Learning for Healthcare (MLHC) 2019.
- Cai CJ, et al. "Hello AI": uncovering the onboarding needs of medical practitioners for human-AI collaborative decision-making. Proc ACM Hum-Comput Interact (CSCW) 2019. doi:10.1145/3359206
- Garcia-Retamero R, Cokely ET. Communicating health risks with visual aids. Curr Dir Psychol Sci 2013. doi:10.1177/0963721413491570

**Run 039c (Stan, 28.10):** `039c_reasoning.json` (overlay, per-diagnosis motivations, report blocks, cost) and `039c_reasoning.jsonl` (213 events: model calls, thoughts, tool calls and results, rejections, submission). Both were read with structural summaries only. No report text or quotes were copied.

**Repo (ECGPipelineMerged, master `a9e7fd7`)**
- `docs/design_principles/AGENT_DESIGN_APPROACH.md` (mandatory design rules)
- `docs/reasoning_agent/REASONING_AGENT.md` (current agent reference)
- `data/reasoning_agents/V4/` (config, prompts, stages, skills including `widgets.md`), `data/reasoning_agents/V3/`, `rules_only/`
- `src/app/reasoning_*.py`, `src/app/diagnosis_*.py`
- `data/graph_building/agents/V5/` (README, config, prompts, skills)
- `src/graph_building/` `run_state.py`, `lead_worker.py`, `section_ledger.py`, `context_editing.py`, `cost.py`, `workers.py`, `playbook.py`, `skill_index.py`, `tool_descriptions.py`, `tool_catalog.py`, `ask_sections_cache.py`, `turn_context.py`, `tasks.py`, `tools.py`
- `apps/viewer/src/components/kb/*` (BuildKbWindow, VisitHeatmap/SourceCoveragePanel, RunCostPanel, CostTurnChart, TurnContextPanel, RunMemoryPanel, AgentDocsTree, ContextFillBar, OperatorNoteField), `DiagnosisReasoningWindow.tsx`, `AgentHistory`, `report/*`

**Google Drive (7 documents read, partially where long)**
1. Reasoning agent architecture options (STA-28), Agents > Thesis > Knowledge > 1 Literature > Reasoning agents. https://docs.google.com/document/d/1KYo2yd-PO5hZFVJ0mFHxpn4heiCEs71qsX9KE-PGnr4/edit. Used for: single vs multi-agent evidence (kim2025scaling, zhu2025medagentboard, nori2025sequential MAI-DxO, cemri2025mast), verification (huang2024cannotselfcorrect, gou2024critic, dhuliawala2024cove, wallat2024correctness), grounding (lan2025gem), context (hong2025contextrot, schmidgall2024agentclinic). Note: it recommended the staged-with-gates design that the current V4 implements; this proposal keeps its evidence but replaces the gates.
2. Literature for prompt caching and run save/resume (28.10), Related work per component. https://docs.google.com/document/d/1eeTjyn2RcAj632XAxxmWQaYsmL8znI9IoFZz2ZHkkq4/edit. Used for: fixed prefix + trailing state (lumer2026dontbreak, anthropic2026promptcaching), keep all tools defined and filter ("mask, don't remove", ji2025manus), batched clearing (anthropic2025contextediting), transactions/snapshots (haerder1983recovery, driscoll1989persistent).
3. Negative vs positive instructions for LLM agents (27.10), Researched Skills > AgentDesign > 01 Research. https://docs.google.com/document/d/1DhenygxgbQV4A4kE2KPN87VffQ7C7YAYRcgGqluaL-Q/edit. Used for: positive job statements, enforce hard boundaries in schema/code (OpenAI function-calling guide), instruction-count decay (IFScale, Jaroslawicz et al. 2025).
4. Builder memory and multi-agent design, literature analysis (17.10), Related work per component. https://docs.google.com/document/d/1rDMAiEVKSYgxiPU-xaoJmnA6E_T9yNtsVTHUVNu3kWM/edit. Used for: Stan's decisions: live reasoning reruns about every 10 s; code-only verifier preference for the builder; confidence only when a source states it ("Source-stated certainty").
5. Agents that do their default task well and still adapt (27.10), Related work per component. https://docs.google.com/document/d/1PjR6nfPY0EkQBR3qMddNYlxxkrvmjvzk0SxLppU7Uzw/edit. Used for: one agent, short job prompt, default procedure as an optional skill, durable progress files (anthropic2024effective, shihipar2025agentsdk, rajasekaran2025context, openai2025practicalguide).
6. Guiding the KB builder lead agent: tool workflow and context (26.10), Related work per component. https://docs.google.com/document/d/1Gqb0YacvgPdYyYNfKVNEAW13V17hOEP5SoUfCC-MOmM/edit. Used for: input examples in tool definitions (wu2025advancedtooluse), few canonical trajectories over rule lists, clear stop conditions (kotha2025gpt5).
7. Automating scientific report writing, X research (11.10), Researched Skills > ReportWriting > 01 Research. https://docs.google.com/document/d/11jSm80nkroIjllUW6zoDzLPo_zSMJIZBcGrz9kT1-7w/edit. Used for: only marginally relevant (thesis writing, not clinical reports); used only for "agent writes from supplied evidence, never invents content".

Not read (cap): "V6: tool descriptions, workflows and thinking between tool calls (26.10)", "Related work map - prior approaches per system component", "Design decisions and their sources", "Open-weight vs proprietary LLMs". No Drive document covers clinical ECG report structure; the report outline in 2.8 is based on the report-format sources above.
