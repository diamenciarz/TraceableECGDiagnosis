# One agent, full tools

This package builds the graph with a single agent that both reads the literature and writes nodes. It can encode a tree, open another section, and encode again, in any order.

Start it from **Knowledge Base Builder**. Watch **Run Progress** for the write heatmap, the event list, and cost. **Stop** saves the current graph and notes so you can **Continue** later. Closing the window does not stop a run; only Stop does.

---

## How a run unfolds

1. **Account for the books.** The agent opens sections of the editions you selected, writes every condition they teach onto a concept list, and marks spans that teach none. One section may contribute several diagnoses. A diagnosis does not have to be the section title.
2. **Encode.** Tracing facts become ECG parents, subject fields become Patient leaves or parents, a Rule mixes those parents and points at a Diagnosis, leftover prose becomes Qualifiers. A later section may update an earlier tree.
3. **Offload.** Memory is already in the prompt. Each turn shows how full the window is, coverage counts, open tasks, and the graph size. A result stays until the agent offloads it. It drops a large spent section once it no longer needs the wording for a quote. It can keep an early file list and re-open a section or a node when a task needs the passage. A review note, when written, is shown to the reasoning agent with the case.
4. **Audit, then save.** Before the final save, the agent loads the audit skill, proof-reads, fixes, and saves.

Progress is a heatmap of how many graph writes cite each section. The agent does not estimate a percent.

---

## What the graph is made of

Two evaluators will later use this graph. Put every **computable** fact on ECG, Patient, or Rule so the math engine can fire it without another model. Qualifiers are for a **reasoning pass** after the engine.

Formulas group one kind of fact, then mix the groups:

- Several tracing comparisons become one **ECG** parent.
- Several subject facts become one **Patient** parent.
- A **Rule** names those parents (`inferior ST pattern and older female`) and points at the diagnosis.

**ECG (green).** Built-in tracing features (ST-deviation in each lead, heart rate, intervals, …) plus derived formulas over those features. ST-deviation is signed (positive above the PQ baseline, negative below) and is not age- or sex-adjusted ST elevation. An ECG formula names ECG features only. Unused built-in leads stay on the graph.

**Patient (yellow).** A structured field from the recording’s subject information. The leaf’s id **is** the subject key (`age`). A parent Patient node can combine those fields. Missing or unusable values fail the related rule closed.

**Rule (blue).** A formula that mixes an ECG parent, a Patient parent, and other rules. A rule may point at a diagnosis whether the formula is a yes/no test or a numeric index.

**Diagnosis (red).** A named condition or occlusion site. The canvas title uses book-title capitals: principal words capitalized, short words such as “for” and “in” lowercase, acronyms kept as the book writes them.

**Qualifier (cyan).** Cited prose the later reasoning agent reads. Qualifiers are **not** scored by the math engine.

If the book states both a formula and a caveat, encode **both**.

---

## Names you will see on the canvas

Every node has two identities, both unique:

- A machine **label** used in formulas and edges (underscore names).
- A display **Name** with capitals and spaces.

The canvas shows the Name. Node Details also shows the label.

---

## Literature editions

The edition you picked in **Select Sources** is the current edition for new writes. Stored older or newer editions stay openable (`list_versions`, `get_sections`) for comparison or when an operator prompt asks.

Nothing is written without a literature citation. Quotes must be the span reference returned by `quote(section_id, start, end)`. Those quotes and the writer’s thoughts live in the run’s node history (not in the GraphML file itself). Writes without a quote are rejected.

---

## Fork, continue, and operator notes

- **Start** builds a new graph from the editions selected in Select Sources.
- **Fork** copies an existing graph. The agent treats files as new / updated / already encoded. It deletes inherited nodes the current editions contradict and keeps the ones that still hold.
- **Continue** resumes a stopped or finished run.
- An optional operator prompt (`operator_prompt.md` in the run folder, overlay User Instructions, or the agents CLI `--prompt`) and optional per-file `note` fields on the source-selection sidecar are extra job context for this start. Overlay Start Run uses the current fields even when continuing a parent graph. The agent decides what is true.

While a run is live, the agent version dropdown is locked so the agent on screen stays the one that is actually working.
