# One lead, short-lived section workers

This package builds the graph with one lead. The lead plans, dispatches sections, integrates findings, and decides each finding. A worker gets its section in the first message, calls `submit_finding` per finding, and ends with `finalize`. The lead does not read section text.

Start it from **Knowledge Base Builder**. Select this package. Watch **Run Progress** for the write heatmap, the event list, and cost. **Stop** saves the current graph and notes so you can **Continue** later. Closing the window does not stop a run; only Stop does.

---

## How a run unfolds

1. **Plan.** The lead lists files, sections, and search hits (ids and titles).
2. **Dispatch.** `ask_sections` sends one broad question on a first visit. A question may name `node_ids`. Phrase the question as a question; pass extra context as `context_sections` / `context_findings` ids (code expands those as a read-only block). The worker briefing lists related nodes in full: name, type, value, formula, description, and each node's graph neighbours as sorted names. Asking again about a covered section starts a fresh worker that also receives that section's earlier findings, labelled as answers by an earlier worker to a different, earlier question. A done section needs a reason and new questions. One call starts at most ten workers by default; plan which sections to read in which turn. Several of those workers can run at once on the shared V7 worker pool. That changes speed only. The reply includes `open_section_results_tokens` so you can finish open sections before context fills.
3. **Integrate and decide.** The lead writes the graph with `propose_tree`, citing finding ids in `findings`. Each call patches one draft and tries to commit it; `view_draft`, `remove_from_draft`, and `discard_draft` inspect or edit that draft. Code expands quotes, derives sources, and marks findings `created` or `merged_into` when the draft commits. Findings still in the draft stay pending. A write that cites a closed section's findings marks them accepted and updates that section's ledger nodes. Use `decide_finding` for `rejected` and `related`. If findings left context, call `read_findings` instead of failing the section. `finish_sections` waits until every finding from each section is decided or pending in the draft. `fail_sections` reports how many undecided findings it rejected and their ids.
4. **Audit, then save.** Before the final save, the lead loads the audit skill, proof-reads, fixes, and saves. It calls `feedback` once.

With no operator prompt, the default goal is that full build; `read_skill("default_build")` loads a suggested order. An operator prompt replaces the default. `revise_graph` and `ecg_scripts` are also on demand. `ECG_SCRIPTS_ENABLED=0` (also `false`, `no`, or `off`; unset, empty, `1`, `true`, `yes`, and `on` leave them on) disables numeric programs. The `ecg_scripts` skill and `write_ecg_script` are not offered, the builder writes no script files, and no script worker is started. An existing script leaf stays unknown with the error `numeric programs disabled (ECG_SCRIPTS_ENABLED)`.

Workers save their thread under `workers/<id>/thread.json` for the Subagents panel. The builder lead has no `ask_worker`; a re-ask starts a fresh worker.

---

## What the graph is made of

Two evaluators will later use this graph. Put every **computable** fact on ECG, Patient, or Rule so the math engine can fire it without another model. Qualifiers are for a **reasoning pass** after the engine.

Formulas group one kind of fact, then mix the groups:

- Several tracing comparisons become one **ECG** parent.
- Several subject facts become one **Patient** parent.
- A **Rule** names those parents and points at the diagnosis.

**ECG (green).** Built-in tracing features plus derived formulas over those features. An ECG formula names ECG features only. Unused built-in features stay on the graph.

**Patient (yellow).** A structured field from the recording's subject information. The leaf's id **is** the subject key. A parent Patient node can combine those fields.

**Rule (blue).** A formula that mixes an ECG parent, a Patient parent, and other rules. A rule may point at a diagnosis.

**Diagnosis (red).** A named condition. The canvas title uses book-title capitals.

**Qualifier (cyan).** Cited prose the later reasoning agent reads. Qualifiers are **not** scored by the math engine.

If a finding states both a formula and a caveat, encode **both**.

---

## Names you will see on the canvas

Every node has two identities, both unique:

- A machine **label** used in formulas and edges (underscore names).
- A display **Name** with capitals and spaces.

The canvas shows the Name. Node Details also shows the label.

---

## Literature

The edition you picked in **Select Sources** is the current edition for new writes. The lead sees ids, titles, and worker finding ids. It does not open section bodies.

Nothing is written without a literature citation. Writes cite finding ids; code stores the expanded quote spans and the writer's thoughts in the run's node history (not in the GraphML file itself). Writes without findings are rejected (except builtin-only sources).

---

## Fork, continue, and operator notes

- **Start** builds a new graph from the editions selected in Select Sources.
- **Fork** copies an existing graph, rules, and `findings.json`. It does not copy this run's section ledger. The lead treats files as new / updated / already encoded. It deletes inherited nodes the current editions contradict and keeps the ones that still hold.
- **Continue** resumes a stopped or finished run.
- An optional operator prompt and optional per-file notes are extra job context for this start. The lead decides what is true.

While a run is live, the agent version dropdown is locked so the agent on screen stays the one that is actually working.
