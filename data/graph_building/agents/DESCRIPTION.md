# Agent versions at a glance

The graph builder lives here (`AGENTS_DIR/V8`). It reads `LITERATURE_ROOT` and writes `RUNS_DIR/run_<timestamp>/Graph.graphml`. Those constants are defined in `src/ecgpipeline/paths.py`. V8 is the current builder: V7 (full related-node briefings) plus the audit step. V7, V5, V4, V3, and V2 are older packages. They stay selectable and runnable, for example `python -m ecgpipeline agents run V5`, and they are not the current builder.

Diagnosis reasoning lives under `REASONING_AGENTS_DIR/V3`. That package does not build the graph. It reviews diagnoses in the viewer after the math engine has already fired. It is not a builder package.

Current schema is in `docs/graph_building/SCHEMA.md`. CLI: `python -m ecgpipeline agents run V8`. The agent argument is required; every package named here is selectable.

| Version | Shape | Schema | What it does |
|---|---|---|---|
| **builder V8** | One lead, section workers, and an audit worker | ECG / Patient / Rule / Diagnosis / Qualifier | The graph builder's audit step. Same job as V7, plus formula grouping, number provenance, inferred branches, and an independent audit worker. Diagnosis reasoning also has a package named V8; that package does not build the graph. The current builder. CLI: `python -m ecgpipeline agents run V8`. |
| **V7** | One lead, short-lived section workers | ECG / Patient / Rule / Diagnosis / Qualifier | Previous builder (V8 builds on it). Same job as V5. Related-node briefings send name, type, value, formula, and description in full, plus sorted neighbour names. Headings still omit text longer than 400 characters. Older package, still selectable. CLI: `python -m ecgpipeline agents run V7`. |
| **V5** | One lead, short-lived section workers | ECG / Patient / Rule / Diagnosis / Qualifier | An older builder, still selectable. The lead plans, dispatches, integrates, and decides. Workers get the dispatched section up front, submit findings, and finalize. The lead does not read section text. |
| **V4** | One agent with every book, graph, ledger, and offload tool | ECG / Patient / Rule / Diagnosis / Qualifier | The previous one-agent builder. Each turn shows coverage, open tasks, and graph size. The harness drops a stored write and an older inspect result. Sections stay until the agent offloads them. Writes in one turn run in order. |
| **V3** | One agent with every book, graph, ledger, and offload tool | ECG / Patient / Rule / Diagnosis / Qualifier | Previous builder. Memory is injected. The agent offloads by index itself. The same lookup tools are mounted from two lists. |
| **V2** | One agent with every book, graph, ledger, and offload tool | ECG / Patient / Rule / Diagnosis / Qualifier | Earlier builder. Same graph tools. It still mounts `read_memory` and does not inject `memory.json`. |

---

## builder V8 — audit step

The builder's audit step checks formula grouping, where a number came from, and inferred branches. An independent audit worker reviews each inferred branch. Open flags are recorded on the run. Diagnosis reasoning also has a package named V8; that package does not build the graph.

## V7 — one lead, short-lived workers (previous builder)

Same shape as V5. Section workers receive related nodes in full (name, type, value, formula, description) with sorted neighbour names and no 400-character clip on those lines. A heading longer than 400 characters is still omitted. CLI: `python -m ecgpipeline agents run V7`.

---

## V5 — one lead, short-lived workers

One lead has the graph write and analysis tools, ledger read / fail / record_conflict / finish, global rules, memory, tasks, skills, `save_graph`, checkpoints, and `feedback`. It lists and searches sections to plan. It dispatches with `ask_sections` and records each finding with `decide_finding`. Workers read section text.

A worker is a fresh agent for one dispatched section. The section text is in its first message. Its tools are `submit_finding` and `finalize`. There is no `read_section`. Call `submit_finding` once per finding with a claim and quotes; code assigns the id (`worker-001/f1`) and returns it. Code checks each quote in the section (whitespace-tolerant) and a judge checks that the quotes support the claim. A reject is not stored; the worker may retry. Omit `relation` for a new node. `adds_to`, `conflicts_with`, and `related_to` need a `target` that is one of the node ids the lead named on that worker's questions. `finalize` maps every question to finding ids or `not_found_here`. Workers may call several tools in one turn. There is no quote length cap. The digest is at most two lines.

The first visit sends one broad question. Each question may carry `node_ids` and free-text `context`; code expands those ids into name, value/formula, and description. Re-asking the same question with the same unchanged named nodes returns the stored result without starting a worker. If a named node changed, a worker runs. Ask a new question to get new work. A done section needs a reason and new questions, and that revisit is logged. Code writes the ledger, including `not_found_here` and each `conflicts_with` finding. `finish_sections` waits until every finding from each section is decided, and keeps the worker digest per section. One `ask_sections` call may start at most `max_ask_sections` workers in `config.yaml` (10); above that the call is refused. Several of those workers run at once up to `max_parallel_workers` (4). Parallelism changes speed only. Worker ids are zero-padded (`worker-001`). The finding-check judge is the Select LLM use case `kb_finding_check`.

Findings for the run live in `findings.json`. Successful `ask_sections` answers also live in `ask_sections_cache.json`, keyed by section, normalized question, named node ids, and a fingerprint of those nodes. Both files are working memory for one run. A fork does not copy them. The lead’s context is the same clearing and compaction as V4, with the ledger view and memory injected.

A **default_build** skill is an optional workflow: orient, find, ask, write, close, then audit, save, and `feedback` once. It is loaded with `read_skill` when that is the goal. Prefix skills: `application`, `node_types`, `qualifiers`. On demand: `default_build`, `audit_quality`, `revise_graph`, and `ecg_scripts` (`write_ecg_script`). Formula policy is the typed ECG/Patient/Rule check (`set_formula_policy("v11")`). The prefix list is `prefix_skills` in `config.yaml`.

The CLI has no default package: `python -m ecgpipeline agents run V5` selects this older package.

---

## V4 — one agent

One agent has the literature tools, the graph write tools (`define_*`, `define_ecg_script` / `revise_ecg_script`, `propose_tree` / `view_draft` / `remove_from_draft` / `discard_draft`), the concept ledger, memory (`write_memory`, `delete_memory`), tasks, skills, checkpoints, `save_graph`, `list_context`, and `offload_context`. `memory.json` is already in the prompt. It may read a section, write nodes, read more, and write again in any order.

A **pipeline** skill proposes an order: account for the selected editions on the concept list, encode trees, then `read_skill("audit_quality")` before `save_graph`. Near the end it calls `feedback` once: tools or capabilities that would have made the run easier, how the same sources could produce a more similar graph, and gaps that came from information the run should have been given. All three texts live in the tool history. `audit_quality` and `ecg_scripts` are loaded on demand. `read_skill` on a prefix skill says it is already in the system prompt.

`write_memory(category="review")` is optional. That note is stored on the graph and shown to the reasoning agent with the case. Qualifiers remain the per-node prose.

Context is not auto-summarized. Every tool result and assistant thought gets a stable `[#n]`. Each turn shows `Context: N of M tokens.`, coverage as uncovered/content per edition, the open task titles, and the node and edge counts. A successful write from an earlier turn is replaced by a stub, including that call’s arguments. An older inspect result is replaced once a newer one of that tool exists. `get_sections` and `list_sections` stay until the agent offloads them. Re-open literature with `get_sections`. Re-open a node with `get_node_details`.

Writes in one turn run one after another. Reads in that turn still run together. `get_node_details`, `get_edge_details`, and `query_node_names` are mounted once, and `show_subtree` is mounted once.

An unclean exit copies a checkpoint file only when the live file is missing or older. `src/graph_building/abandon.py` compares modification times (`target.st_mtime >= source.st_mtime`); it does not compare contents. A newer `Graph.graphml`, `node_history.json`, `diagnosis_concepts.json`, `tasks.json`, or `memory.json` stays.

Progress is a heatmap of how many graph writes cite each section. There is no `report_progress` ping.

Optional operator instructions live in `operator_prompt.md` (CLI `--prompt`, overlay User Instructions) and optional per-file `note` fields on the source-selection sidecar. They are job context for this start. Overlay Start Run replaces the inherited prompt and notes with the current fields. The agent decides what is true. On a fork it deletes inherited nodes the current editions contradict and keeps the ones that still hold.

Skills in the system prefix: `application` (how the finished graph is used), `pipeline`, `grounding`, `node_types`, `diagnosis_trees`, `tree` (a connected subtree is one `propose_tree`; each call patches this run's one draft and tries to commit it; `view_draft` shows the draft), `diagnosis_names`, `qualifiers` (when a Qualifier is `always` and when it is `triggered`). On demand: `audit_quality`, and `ecg_scripts` when a value needs the waveform (`define_ecg_script` / `revise_ecg_script`). Formula policy is the typed ECG/Patient/Rule check (`set_formula_policy("v11")`). The prefix list is `prefix_skills` in `config.yaml`.

CLI: `python -m ecgpipeline agents run V4`

---

## V3 — one agent

One agent has the literature tools, the graph write tools, the concept ledger, memory (`write_memory`, `delete_memory`), tasks, skills, checkpoints, `save_graph`, `list_context`, and `offload_context`. `memory.json` is already in the prompt. It may read a section, write nodes, read more, and write again in any order.

A **pipeline** skill proposes an order: account for the selected editions on the concept list, encode trees, write a short memory note and offload spent excerpts and write-call arguments by index, then `read_skill("audit_quality")` before `save_graph`. Near the end it calls `feedback` once: tools or capabilities that would have made the run easier, how the same sources could produce a more similar graph, and gaps that came from information the run should have been given. All three texts live in the tool history. `audit_quality` is loaded on demand; it is not in the system prefix.

`write_memory(category="review")` is optional. That note is stored on the graph and shown to the reasoning agent with the case. Qualifiers remain the per-node prose.

Context is not auto-summarized. Every tool result and assistant thought gets a stable `[#n]`. `list_context` shows content size and, for an assistant call, argument size, plus the last billed prompt size and the context window. Each turn also shows `Context: N of M tokens.` `offload_context` stubs those bodies and the arguments of the calls it drops. Re-open literature with `get_sections`. Re-open a node with `get_node_details`. An early `list_files` can stay for the whole run if its index is excluded.

Progress is a heatmap of how many graph writes cite each section. There is no `report_progress` ping.

Optional operator instructions live in `operator_prompt.md` (CLI `--prompt`, overlay User Instructions) and optional per-file `note` fields on the source-selection sidecar. They are job context for this start. Overlay Start Run replaces the inherited prompt and notes with the current fields. The agent decides what is true. On a fork it deletes inherited nodes the current editions contradict and keeps the ones that still hold.

Skills in the system prefix: `application` (how the finished graph is used), `pipeline`, `grounding`, `node_types`, `diagnosis_trees`, `tree` (a connected subtree is one `propose_tree`; each call patches this run's one draft and tries to commit it; `view_draft` shows the draft), `diagnosis_names`, `qualifiers` (when a Qualifier is `always` and when it is `triggered`). On demand: `audit_quality`, and `ecg_scripts` when a value needs the waveform. Formula policy is the typed ECG/Patient/Rule check (`set_formula_policy("v11")`).

CLI: `python -m ecgpipeline agents run V3`

---

## V2 — one agent

One agent has the literature tools, the graph write tools, the concept ledger, memory, tasks, skills, checkpoints, `save_graph`, `list_context`, and `offload_context`. It may read a section, write nodes, read more, and write again in any order.

A **pipeline** skill proposes an order: account for the selected editions on the concept list, encode trees, offload spent excerpts and thoughts by index, then `read_skill("audit_quality")` before `save_graph`. Near the end it calls `feedback` once: tools or capabilities that would have made the run easier, how the same sources could produce a more similar graph, and gaps that came from information the run should have been given. All three texts live in the tool history. `audit_quality` is loaded on demand; it is not in the system prefix.

Context is not auto-summarized. Every tool result and assistant thought gets a stable `[#n]`. After the graph, ledger, memory, and tasks already hold a stretch of work, `offload_context` stubs those bodies and, when a call is selected, its arguments. Re-open literature with `get_sections`. An early `list_files` can stay for the whole run if its index is excluded.

Progress is a heatmap of how many graph writes cite each section. There is no `report_progress` ping.

Optional operator instructions live in `operator_prompt.md` (CLI `--prompt`, overlay User Instructions) and optional per-file `note` fields on the source-selection sidecar. They are job context for this start. Overlay Start Run replaces the inherited prompt and notes with the current fields. The agent decides what is true. On a fork it deletes inherited nodes the current editions contradict and keeps the ones that still hold.

Skills in the system prefix: `application` (how the finished graph is used), `pipeline`, `grounding`, `node_types`, `diagnosis_trees`, `tree` (a connected subtree is one `propose_tree`; each call patches this run's one draft and tries to commit it; `view_draft` shows the draft), `diagnosis_names`, `qualifiers` (when a Qualifier is `always` and when it is `triggered`). On demand: `audit_quality`, and `ecg_scripts` when a value needs the waveform. Formula policy is the typed ECG/Patient/Rule check (`set_formula_policy("v11")`).

CLI: `python -m ecgpipeline agents run V2`

---

## Reasoning agent V3 (`data/reasoning_agents/V3`)

Not a graph builder. After `AnomalyDetector.evaluate_rules`, it may:

- mark a diagnosis present/absent **per heartbeat**
- reorder the diagnosis list
- override Rule true/false per beat
- write a markdown report with `{curly braces}` and allowed-link citations

No book-search tools — Qualifier text already on the graph is the literature. Skills: `grounding`, `report`, `review`, `widgets`. Write path: `submit_review`.
