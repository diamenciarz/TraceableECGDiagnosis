# Knowledge graph schema

Builder: the LangChain agent in `AGENTS_DIR/V4`. `AGENTS_DIR` is in `src/ecgpipeline/paths.py`. `AGENTS_DIR/V3` and `AGENTS_DIR/V2` remain runnable. The graph shape is the five node types below. ECG formulas combine ECG nodes; Patient formulas combine Patient nodes; a Rule mixes those parents and may use a Diagnosis as a boolean input. A formula that would make a diagnosis depend on itself is rejected. The package calls `set_formula_policy("v11")` for that typed write check.

The graph does not store checkpoint ids, agent thoughts, or the concept list. Thoughts and quotes live in `node_history.json`. The concept list lives in `diagnosis_concepts.json`. GraphML is the current graph only.

## Node types

| type | Role | Math engine? |
|---|---|---|
| ECG | Tracing feature, a closed-grammar formula over ECG names, or a script file (`feature_script`, `feature_scope` `beat` or `recording`). Under policy `v11`, Patient names are rejected inside formulas | yes |
| Patient | A `labels.subject` leaf (`age`, `sex`, …) or a closed-grammar formula over other Patient names. `datatype` bool\|number\|string | yes (leaf cast, or parent formula) |
| Diagnosis | Condition / occlusion site. Display name is stored as written (book-title capitals). A later Rule may name it as a boolean input | yes, as a boolean input of a later Rule; presence still comes from a Rule. An unknown engine value is never absent |
| Rule | Closed-grammar formula over ECG, Patient, other Rules, and Diagnosis booleans. This is where types mix | yes (a true formula fires `results_in`; unknown stays unknown) |
| Qualifier | Cited prose for the **reasoning agent** | no (condition only) |

### Shared node attributes

- `label` — unique snake_case id (same as the GraphML node id). Used in formulas and edges (`rca_occlusion`, `ST_deviation_J_point_lead_I`).
- `Name` — unique canvas title with capitals and spaces (`"RCA Occlusion"`, `"ST-deviation J-point lead-I"`, `"Rule V2-V3 ST-Elevation Ischemia"`). Required on every literature node. Builtin ECG features ship with Names.
- `sources` — citation ids `file_name/version/section_index` (e.g. `ECG_Emergency_Decision_Making/V1/12`). Builtin ECG nodes use `-1`. New writes should cite the operator-selected edition (`current_version` in `list_files`); `list_versions` / `get_sections` can open any stored edition (fork vs a later book). The version in the id keeps older graphs valid when a new edition appears.
- `description` — short comment so a human can see what the node means. Not the literature excerpt and not the canvas title.
- `quote` — quotes live in `node_history.json`, not GraphML.

### ECG script attributes (in addition)

Absent on builtin leaves and on formula leaves.

- `feature_script` — path relative to the run folder, `ecg_features/<label>.py`.
- `feature_scope` — `beat` (one value per heartbeat, aligned by beat id) or `recording` (one value for the window).
- No `formula` and no `ecg_feature`. `lead_scope` is `derived`.

`define_ecg_script` writes one script leaf (one node per call). `code` must define `compute(ecg)`. Unique `Name`, thoughts, and exact quotes are required. The tool AST-checks the source, then runs the script on the first 10 seconds of the default patient recording in an isolated worker before saving. A failed define leaves no file and no node. `revise_ecg_script` replaces the code of an existing script leaf; a failed check keeps the previous file and node. Use `define_ecg_node` when the value is a formula over ECG labels that already exist.

Allowed imports: `import numpy`, `import numpy as np`, `from numpy import …`, `import numpy.submodule`, `import math`, `from math import …`. Everything else is rejected. See **ECG script sandbox** below.

### Patient attributes (in addition)

- `datatype` — `bool` | `number` | `string`
- `subject_key` — leaf only. `labels.subject` key (default = node id)
- `formula` — parent only. Closed-grammar expression over Patient names (no Python `eval`). No `subject_key`. `derived_from` edges come from the formula variables. A missing or uncastable leaf is unknown, not false; Kleene `and`/`or`/`not` apply

A parent such as `older_female = age >= 65 and sex == "F"` is the preferred way to hand several subject facts to a Rule. A Rule that still names several ECG nodes is a legal write.

### Rule attributes (in addition)

- `formula` — required closed-grammar expression over ECG, Patient, other Rule names, and Diagnosis names (no Python `eval`). A Diagnosis name is true on a heartbeat when that diagnosis is true there; otherwise it is unknown, not false. May be boolean or numeric; numeric values may `results_in` a Diagnosis. Kleene logic applies to missing inputs and failed scripts. The preferred shape names an ECG parent and a Patient parent. A formula that makes a diagnosis depend on itself, directly or through a chain of formula inputs and `results_in`, is rejected and the graph is left unchanged. `subtype_of` is not part of that chain.

### Qualifier attributes (in addition)

- `text` — what a later **reasoning agent** reads. Write it to help make or modify a diagnosis (caveat, exclusion, patient context, ranking hint). Not a numeric score.
- `description` — usually **simpler wording than `text`**. Human label only.
- `targets` — node ids this Qualifier affects (ECG feature, Rule, or Diagnosis). Filled from `qualifies` edges when omitted; those edges are written from `targets` when given, so the two stay in sync.
- `effect` — `{kind, how}`. `kind` is `adjust_input`, `override_result`, `enable_dx`, `disable_dx`, or `interpret`. `how` is one prose line for the reasoning worker. Code does not apply it.
- `condition` — `{type: "boolean", trigger: [node ids]}` when graph state switches it on, or `{type: "text", text: prose}` when the condition needs judgement or patient-context documents that are not a Patient node.
- `activation` — inferred from `condition` (`triggered` for boolean, `text` for text). Graphs that still store `always` or `triggered` without a condition keep working: `always` reads as a text condition whose text is the Qualifier text; `triggered` reads as boolean.

A boolean condition is triggered by `triggers` edges that read graph state: an ECG feature, a Patient node, a Rule result, or a Diagnosis status. A child Qualifier may trigger on a parent whose condition is text, when the child matters only after that parent applies.

Do not invent confidence factors. Ranking is the reasoning agent's job.

## Edges

Math (`AnomalyDetector.evaluate_rules`):

- ECG `-derived_from->` ECG
- Patient `-derived_from->` Patient
- ECG \| Patient \| Rule \| Diagnosis `-triggers->` Rule
- Rule `-results_in->` Diagnosis

Diagnoses are evaluated in dependency order. A diagnosis depends on another when a rule that `results_in` the first names the second, directly or through a formula. `subtype_of` does not create that dependence, and a subtype does not make its parent fire.

Qualifier:

- Qualifier `-qualifies->` any node type
- ECG \| Patient \| Rule \| Diagnosis \| a text-condition Qualifier `-triggers->` Qualifier (target has a boolean condition)

Structural. The math engine does not treat this edge as `results_in`:

- Diagnosis `-subtype_of->` Diagnosis. The source is the more specific diagnosis. The target is the broader one. No self-loop. No cycle along `subtype_of`.

Every edge stores `relationship` (inference) and `relation` (canvas), same string, plus `sources`. Edges have **no** `description`.

## Two-stage evaluation

```
1. AnomalyDetector.evaluate_rules(subject=labels.subject)
   ECG formulas, ECG scripts, Patient leaves and Patient-parent formulas, Rule formulas.
   Diagnosis booleans are decided in dependency order and may be named by a later Rule.
   A Patient parent is scalar and dependency-ordered. A missing child, a bad cast, a rejected formula, or a cycle makes that node unknown.
   Formulas pass one closed-grammar gate and an in-process interpreter. There is no Python eval. Kleene logic: false and unknown is false, true or unknown is true, not unknown is unknown. 0 and false are values.
   A diagnosis the engine cannot decide is unknown, never absent. A patient-only gap stays pending.
   An ECG formula that names a Patient node still evaluates; a missing field is unknown and can short-circuit.
2. collect_active_qualifiers(...)  # seeds: diagnoses, fired rules, true ECG, available Patient
   # available Patient: subject-key leaves, plus traces with source patient or patient_formula and available true
3. Reasoning agent reads Qualifier text + target payloads + effect + condition.
   boolean: seeded by a true ECG/Patient fact, a fired Rule, a present Diagnosis, or a judged text-condition Qualifier.
   text: marked `needs_judgement` for the reasoning agent; a legacy `always` Qualifier still activates when its host is in play.
   The agent may overwrite or disable qualified nodes, citing the Qualifier.
   It must not re-derive tracing features the engine already computed.
```

Use `build_reasoning_context_pack` / `format_qualifier_graph` as the pack builder.

Patient **nodes** are math inputs. Free-form notes still travel as `patient_context` text for the reasoning agent.

## ECG script sandbox

Agent-written `compute(ecg)` files are untrusted Python. Source documents can carry indirect prompt injection, and a script that `import`s an arbitrary installed package is a PyPI supply-chain path into the evaluator process. The engine therefore **enforces** two layers on every define, every revise, every example check, and every recording evaluation. A thread-pool timeout cannot stop a hung script; layer 2 kills a child process.

### Layer 1 — static AST check

Run in the parent before the file is kept (`define_ecg_script` / `revise_ecg_script`) and again before the worker executes (load / eval). The same checker is used in both places.

Allowed imports:

- `import numpy`, `import numpy as np`, `from numpy import …`
- `import numpy.<submodule>` and `from numpy.<submodule> import …`
- `import math`, `import math as …`, `from math import …`

Rejected:

- Any other module, including `os`, `sys`, `socket`, `subprocess`, `importlib`, relative imports.
- Names and calls: `__import__`, `eval`, `exec`, `open`, `compile`, `globals`, `locals`, `vars`, `getattr`, `setattr`, `delattr`, `input`, `breakpoint`, `help`.
- Any name or attribute in dunder form `__x__` (for example `__class__`, `__subclasses__`, `__globals__`, `__builtins__`).

The builder tool returns a failed call so the agent can revise. Typical messages:

```
Error: Line 2: import of 'os' is not allowed. Only numpy and math may be imported.
Error: Line 4: use of 'eval' is not allowed.
Error: Line 6: attribute '__class__' is not allowed (dunder names are blocked).
Error: Line 3: use of '__import__' is not allowed.
```

Each line is `Line <n>: <reason>`. Several findings are joined with newlines. A failed define writes no file and no node. A failed revise keeps the previous file and node.

Layer 1 is a filter. Encoding tricks, numpy C-extension paths, and other Python object-model escapes can bypass an AST gate. That is why layer 2 exists.

### Layer 2 — process isolation

`compute(ecg)` runs in a **spawn** worker process, not in the evaluator. One `compute` call receives the whole recording (every beat already in `ecg.beats`); the engine does not spawn per beat. A persistent worker is reused across scripts and recordings. After a timeout, crash, or limit kill the worker is replaced.

Hard limits:

| Limit | Default | Where |
|---|---|---|
| Wall-clock timeout | 10 s example check, 30 s evaluation (`EXAMPLE_TIMEOUT_S`, `EVAL_TIMEOUT_S`) | Parent kills the worker (SIGKILL) and restarts it |
| Address space `RLIMIT_AS` | 1 GiB (`ECG_SCRIPT_MEMORY_LIMIT_BYTES`) | Linux child |
| CPU seconds `RLIMIT_CPU` | 120 s worker lifetime (`ECG_SCRIPT_CPU_LIMIT_S`) | Linux child; wall-clock is the per-call cap |

On Windows and macOS the worker is still killed at the wall-clock timeout. `RLIMIT_AS` and `RLIMIT_CPU` apply on Linux only; the parent logs that the platform is timeout-kill only.

Best-effort isolation in the child, after limits and before user code:

- `socket.socket`, `socket.create_connection`, and related constructors raise `OSError` (network disabled).
- `cwd` is a fresh temporary directory.
- `exec` uses a restricted `__builtins__` (no `open` / `eval` / `exec`; `__import__` only for `numpy` and `math`).

Inputs and results are picklable (numpy arrays, dicts of scalars). Numeric results for a valid script match the previous in-process `compute`.

A timeout, worker death (memory or CPU), sandbox rejection, or exception makes that ECG leaf **unavailable**. Other nodes still evaluate.

### What this is not

True network and filesystem isolation needs a container (seccomp, namespaces, a read-only root). This sandbox is a process with rlimits, a socket monkeypatch, and an AST gate. numpy is allowed, so C-level paths inside numpy remain in the residual risk. Do not treat layer 1 alone as a security boundary.

### Platform and knobs

- Linux: wall-clock kill + `RLIMIT_AS` + `RLIMIT_CPU`.
- Windows / macOS: wall-clock kill only.
- `ECG_SCRIPT_MEMORY_LIMIT_BYTES` (default `1073741824`), `ECG_SCRIPT_CPU_LIMIT_S` (default `120`).
- `ECG_SCRIPTS_ENABLED` turns numeric programs on or off. Unset, empty, `1`, `true`, `yes`, and `on` leave them on. `0`, `false`, `no`, and `off` turn them off. Any other value is off and logs one warning. When they are off the builder writes no numeric programs, no worker process is started, and an existing script leaf is unknown with the error `numeric programs disabled (ECG_SCRIPTS_ENABLED)`.

## Section reasoning / node history

`node_history.json` (schema_version 2 only) keeps low-level operations in `events` (`created`, `edited`, `deleted` for a node or an edge) and typed content changes in `entries`. An entry has a stable `entry_id` (`h1`, `h2`, …), the operation ids it caused, `run_id`, `builder_version`, and `source_versions`. Quotes are span references (`text`, `source_id`, `source_version`, `section_id`, `section`, `start`, `end`, `span_kind`), not `{source_id: substring}` maps. `span_kind` is `verbatim`, `page_transcription`, `table_transcription`, or `figure_description`. A table or figure span may include `table_number` or `figure_number` from section metadata. `source_version` is the literature source record's version. A stored span whose version differs from that record is rejected. `page_transcription` is not verbatim. It does not name an agent or a role. The viewer shows an entry in place of the operations it lists. Book section history and source coverage still count the low-level events. Checkpoints copy the file next to that checkpoint's GraphML. The viewer:

1. Loads sibling `node_history.json` (quotes/writes).
2. Node Details shows that node's event history; quote chips expand the full section, then Open in Book.
3. Book "section use history" is those events grouped by `source_id` (op, node, time, quote chips).
4. Source Coverage counts graph writes per section and unfolds `{node_name, formula or text, thoughts, description}`.

## Continuation (stop / resume)

A live Knowledge Base Builder run can be stopped at a checkpoint or immediately. Immediate stop waits for the current model or tool step, then saves the live graph and the LangChain thread (`messages.json`). It does not rewind to the last checkpoint. API shutdown and Abandon restore checkpoint files onto the live run only when the live file is missing or older: `src/graph_building/abandon.py` keeps the live file when `target.st_mtime >= source.st_mtime`. It does not compare file contents.

`continuation.json` (`schema_version` 1) plus these artifacts when present:

| file | Role |
|---|---|
| `Graph.graphml` | Current graph (replaced as a whole file on each save) |
| `node_history.json` | Quotes and thoughts (replaced as a whole file) |
| `memory.json` | Agent notes (replaced as a whole file) |
| `tasks.json` | Shared task list (replaced as a whole file) |
| `diagnosis_concepts.json` | Concept list (`concepts`, `reviewed`). Schema version 1. Names stored as written. Replaced as a whole file |
| `progress.json` | Last progress ping when the package writes one (replaced as a whole file) |
| `work/steps/<step_id>/record.jsonl` | The run's step records, the one writer of its calls and turns (`ecgpipeline.step_records`). Each LLM call is a `model_call` event with its tokens, USD and the full ledger-shaped row (`checkpoint_index`, `turn`, `context_length`, ...) in `ledger_row`. The lead's step (`lead`) also holds its turn rows: thoughts, tool calls, tool results, checkpoints (`kind`, `checkpoint_index`, `turn`). Thought bodies are assistant prose; index-only `[#n]` stubs are not written. There is no `cost.jsonl` and no `execution_log.jsonl` in a run folder; a run written before this has no history and no cost in the viewer |
| `work/steps/<step_id>/messages.jsonl` | The lead's transcript (`lead` step) |
| `source_catalog.json` | Literature snapshot |
| `operator_prompt.md` | Optional operator instructions for this run |
| `context_offload.jsonl` | Index-offload log |
| `messages.json` | LangChain thread for Continue (same folder). Forks omit this file. Replaced as a whole file |

`continuation.json` and `run_manifest.json` are replaced as a whole file too. Skills are not snapshotted; they come from the agent package.

**Continue** is only for an unfinished (`stopped` or `failed`) run that has `messages.json`. It restarts the agent in the **same** run folder and streams the saved thread.

**Fork** copies any run or checkpoint into a new folder (no thread) and does not start the agent. Overlay **Start Run** on that forked folder begins a new conversation and writes this session's `operator_prompt.md` and `source_selection.json`; an empty User Instructions field removes the inherited prompt. CLI `--continue-from` copies into a new run (new conversation) and without `--prompt` keeps the parent's `operator_prompt.md`. The builder is told to finish remaining trees, delete inherited nodes the current editions contradict, and keep the ones that still hold.

## Concept list

`diagnosis_concepts.json` is the agent's picture of the books, not a save gate.

- `concepts[]`: `label`, `name`, `source_ids`, `claim`. Recording an existing label unions sources and keeps the stored name. `revise_concept` changes the title.
- `reviewed[]`: `source_id`, `note`. A span that teaches no condition.
- A content section of an operator-selected edition is accounted for when a concept cites it or it is marked reviewed. `literature_coverage` lists every uncovered section.
- The agent writes the list while accounting for the selected editions, and may add or rephrase while encoding. `define_diagnosis_node` does not look the name up. `save_graph` does not read the file.
- Diagnosis names use book-title capitals. The file stores the string the agent wrote.

## Repeatability

Pairwise comparison of two GraphML files from the same literature: `graph_building.repeatability.compare_repeatability`. No single overall score. Notebook: `Repeatability.ipynb`. CLI: `python -m graph_building.repeatability a.graphml b.graphml`.
