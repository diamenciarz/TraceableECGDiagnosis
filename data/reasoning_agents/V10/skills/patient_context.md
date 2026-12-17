---
when: When building patient-context tabs from the typed record store.
tools: [list_records, ranked_metrics, propose_tab, finish_tabs]
---

# Patient context

The product is a small set of tabs the doctor opens on request. Each tab is a list of blocks. Code fills every number and span from the record store after you propose the spec.

`ranked_metrics` with `{}` lists lab metrics. Linked metrics — those whose Patient node feeds an in-scope candidate tree — come first, ordered by how many of those trees use them. Build from that list. Add a metric only when `list_records` shows it has a date range the trees still need. Drop a linked metric when a single value would not change the view.

Prefer `table` and `trend` for a metric that has more than one date. A medication tab is `med_timeline`. `quotes` names `record_ids` from `list_records` when a source line is the point of the tab. `text` is a short cited note; every number in it must match a cited id in the store.

Example trajectory: `ranked_metrics` with `{}` puts potassium first. `list_records` with `{"kind": "labs", "metric": "potassium"}` returns a count and a date range. `propose_tab` with `{"title": "Potassium history", "blocks": [{"kind": "table", "metric": "potassium"}, {"kind": "trend", "metric": "potassium"}]}` stores that tab. `finish_tabs` with `{}` ends the job.
