# Data Contract

## Graph Response

```json
{
  "meta": {
    "path": "graph.graphml",
    "node_count": 10,
    "edge_count": 12
  },
  "nodes": [
    {
      "id": "Rule_1",
      "label": "Rule V2-V3 ST-Elevation Ischemia",
      "type": "Rule",
      "sources": ["ECG_Emergency_Decision_Making/V1/1", "ECG_Emergency_Decision_Making/V1/2"],
      "attrs": {
        "description": "..."
      }
    }
  ],
  "edges": [
    {
      "id": "Rule_1->Diag_2#0",
      "from": "Rule_1",
      "to": "Diag_2",
      "relation": "SUGGESTS",
      "sources": ["2"],
      "operator": ">=",
      "number": 4,
      "compare_to": null,
      "qualifier": null,
      "attrs": {}
    }
  ],
  "source_to_nodes": {
    "2": ["Rule_1", "Diag_2"]
  },
  "source_to_edges": {
    "2": ["Rule_1->Diag_2#0"]
  },
  "node_history": [
    {
      "event_id": "e1",
      "op": "created",
      "node": "Rule_1",
      "tool": "define_rule_node",
      "at": "2026-09-13T00:00:00+00:00",
      "agent": "",
      "thoughts": "Encoded the criterion from this paragraph.",
      "quotes": [
        {
          "text": "synthetic criterion sentence",
          "source_id": "Book",
          "source_version": "1",
          "section_id": "Book/V1/1",
          "section": "Criteria",
          "start": 0,
          "end": 28,
          "span_kind": "verbatim"
        }
      ],
      "sources": ["Book/V1/1"],
      "details": {}
    }
  ]
}
```

A scanned page with no text layer uses `page_transcription`. The viewer renders it as `transcribed from p. N` and does not treat it as verbatim. A table transcription carries `table_number` only when section metadata has one:

```json
{
  "text": "synthetic page line",
  "source_id": "Book",
  "source_version": "1",
  "section_id": "Book/V1/2",
  "section": "Page 4",
  "start": 0,
  "end": 19,
  "span_kind": "page_transcription",
  "page": 4
}
```

```json
{
  "text": "row label: cut-off: 1 mm",
  "source_id": "Book",
  "source_version": "1",
  "section_id": "Book/V1/3",
  "section": "Tables",
  "start": 40,
  "end": 66,
  "span_kind": "table_transcription",
  "page": 7,
  "table_number": "2"
}
```

Normalization rules:
- `id` is the unique snake_case GraphML node id (`label` attribute)
- API `label` is the canvas title: GraphML `Name` when present, else `name`, else `label`, else the id
- Left-panel diagnosis and rule card titles use that API `label` (the `Name`), not the snake_case id
- ids and source ids are strings
- literature citations are `file_name/version/section_index` (tools always serve the latest version; the version is stored so older graphs stay valid)
- builtin ECG feature nodes use `-1`
- unknown attributes are preserved in attrs
- relation/operator/number/compare_to/qualifier are first-class edge fields
- source_to_nodes and source_to_edges are always present
- `node_history` is loaded from sibling `node_history.json` only (V7). Empty when missing. Quotes and thoughts are not graph node attributes.

## ECG recordings

Graph Viewer reads analyzable signals from `data/uploaded/<patient>/<name>/`.
A recording is selectable only when both `signal.npy` and `label.json` exist
in that folder. Optional `context.txt` is UTF-8 text for that recording.
Built recordings contain only age, sex, height, and weight. An uploaded
context file is stored as written and passed to the reasoning agent unchanged.
The person uploading it must keep diagnoses and labels out of that file.
The server does not filter the text. Every other field that comes with the
recording, including diagnoses and recording metadata, belongs in `label.json`.

Signal ids are `uploaded:<patient>/<name>`. Incomplete pairs are listed in
the open-signal tree as `corrupted: npy missing` or `corrupted: json missing`
and cannot be opened. The picker shows `uploaded/<patient>/<name>`.

The JSON schema is documented in
`data/evaluation/processed/JSON_Interface.md`. There is no companion `.pkl`.
Old `signals/` + `labels/` split folders and `builtin:` ids are not scanned.

Generated caches (never source recordings):

- Delineation: `backend/data/generated/delineation_cache/<strategy>/<kind>/<dataset>/<name>.pkl` (signal and delineation strategy only)
- ECG-rule snapshots: `backend/data/generated/rule_cache/<run>[_<checkpoint>]_<graphstem>/<patient>/<kind>/<dataset>/<name>.pkl` (one file per patient, knowledge base, and signal)

Rule pickles store the delineation pickle path and the heartbeat R-peaks they
refer to. They are used only when that delineation file still exists and
contains every referenced peak; otherwise delineation and rules are
recomputed and the rule cache is overwritten.

The signal payload includes a `labels` object: `subject` (the subject id only),
`documents` (optional `{name, link}` rows), `ground_truth` (report, heart axis,
infarct stage, duration, phase, ecg id, and other cardiologist or dataset
annotations), `diagnoses`, and `delineation`. Replay markers (`regions`,
`events`, `territories`) live under `ground_truth`. Reasoning reads
`context.txt` as stored. From `label.json` it receives only `fs`, `n_samples`,
and `channels`. It does not read `subject` or `documents`.
