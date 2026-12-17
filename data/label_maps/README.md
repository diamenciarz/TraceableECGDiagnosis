# Dataset label maps

A label map says which KB diagnosis a dataset ischaemia/MI label stands for, and
how. It lives here, apart from the KB. It never edits a graph and adds no
`subtype_of` edge. Code: `src/evaluation/label_map.py`.

## Why one file per KB build

Diagnosis ids are chosen by each graph-building run (slugs the agent wrote, for
example `anterior_stemi_localization`). No vocabulary is shared between builds:
`diagnosis_concepts.json` is a per-run ledger whose labels and names are "stored
as written" (`src/graph_building/diagnosis_concepts.py:1-5`,
`docs/graph_building/SCHEMA.md:196`), and `kb_hash` is a hash of one graph
(`src/app/kb_identity.py:200`). So the dataset side cannot be keyed to a
canonical vocabulary. Each map file names the `kb_hash` it was built for, and
the scorer reads only the file whose `kb_hash` equals the run's. A KB with no
file is refused: the scorer reports `unavailable: no label map for this KB`
and scores no dataset label. It does not reuse another KB's map and does not
fall back to exact-name matching.

A map is also tied to the graph itself. `graph_sha256` is the system's
canonical graph digest (`graph_sha256()` in `src/app/kb_identity.py`, the value
`kb_stamp.json` stores). `subtype_index_from_graph` computes it from the graph it
was given and refuses the map, with `unavailable: label map is not for this graph
(graph_sha256 differs)`, when it differs from the stored one. The same `kb_hash`
with a different graph therefore never reuses a map.

A setup captures the digest of the map it was confirmed with
(`label_map_digest` in the manifest). A score is computed only with a map of that
digest. If the map on disk has changed since, the scorer refuses with
`unavailable: label map changed since setup`, and that status is shown in the
score row, the run totals and the KB-quality section. The score key and the
re-score key contain the digest of the map that was found.

## File format (`schema_version` 1)

- `kb_hash`: the KB build the map was written for.
- `graph_sha256`: the canonical `graph_sha256` of that KB's graph.
- `digest`: sha256 of `schema_version`, `kb_hash`, `graph_sha256`, `entries` and
  `reviewed_without_match`. The loader refuses a file whose digest differs.
  Refresh it with `python -m evaluation.label_map stamp <file>`.
- `entries[]`: `dataset`, `group`, `label` (the dataset side, exactly as it is
  in `label.json`), `diagnosis` (KB node id), `description_sha256` (see below),
  `relation` (`exact` or `broader`), `source` (file and row or code, or URL) and `rationale`.
  One label may have several entries.
- `reviewed_without_match[]`: in-scope labels that were read and have no KB
  diagnosis. They are kept so a missing entry is visibly a decision.

The scorer's key is the exact triple `(dataset, group, label)`. There is no case
folding, substring, fuzzy or embedding match anywhere.

## Nodes and their descriptions

Every entry names its KB node by id and by `description_sha256`: the sha256 (hex,
utf-8) of the node's `description` attribute exactly as `networkx.read_graphml`
returns it. There is no normalisation: no trimming, case folding or unicode
normalisation. A node without a description hashes the empty string. All entries
of one node carry the same hash, and the hash is part of the map `digest`.

`subtype_index_from_graph` checks every mapped node against the graph before it
uses the map. A mapped node that is missing from the graph, or whose description
hash differs, refuses the whole map: the score, the totals and the KB-quality
section say `unavailable: label map names KB nodes that are missing or whose
description changed (missing: <ids>; description changed: <ids>)`. Nothing is
scored with a partly valid map.

The map is written from KB nodes and dataset labels only and frozen before a
build is scored. After each fork, new nodes are mapped, nodes whose description
changed are re-reviewed, and entries of removed nodes are dropped; untouched
entries never change.

## Relations

- `exact`: the label and the KB diagnosis are the same concept.
- `broader`: the KB diagnosis is wider than the label (the label's cases are a
  subset of the KB diagnosis's cases).

Strict counts credit `exact` only. Lenient counts credit `exact` and `broader`.
A `broader` hit is a true positive when lenient, a false negative when strict,
and is never a false positive for the broader KB diagnosis. If the KB diagnosis
is narrower than the label, or only overlaps it, there is no entry.

### Negative labels (`must_not_call`)

A label in the group `must_not_call` says a concept is absent. Its relation is
defined the other way round, because the scorer already treats a negative with
a `broader` relation as never a false positive (`diagnosis_metrics._reading`):

- `exact`: the KB diagnosis is the concept the label denies, or narrower than
  it. Calling it contradicts the label, so a call is a false positive (strict
  and lenient alike).
- `broader`: the KB diagnosis is wider than the denied concept. A call does not
  contradict the label and is never a false positive.

A negative entry is keyed `(dataset, "must_not_call", label)`. The positive-side
definition above is unchanged. One negative exists: the STAFF III baseline and
post-occlusion label, "no myocardial ischaemia (balloon baseline or
post-occlusion recording)". It maps, as `exact`, to 13 KB nodes. Membership rule:
every KB node whose definition asserts acute ischaemia, infarction or occlusion:
`anterior_stemi_localization`, `posterolateral_ischemia_suggested`,
`inferobasal_ischemia_suspected`, `st_elevation_myocardial_infarction`,
`acute_myocardial_infarction`, `proximal_lad_occlusion_suggested`,
`intermediate_lad_occlusion_suggested`, `distal_lad_occlusion_suggested`,
`suspected_left_main_coronary_occlusion`,
`suspected_r_c_a_occlusion_in_inferior_mi`,
`suspected_circumflex_occlusion_in_inferior_mi`,
`multivessel_or_left_main_ischemia`, `large_ischemic_area_at_risk`.
Excluded: `prior_or_silent_mi` (35 STAFF patients carry a prior infarction at
baseline, so a call of it, or of any non-ischaemia node, on such a recording is
never a false ischaemia call), `postischemic_t_wave_pattern_diagnosis` (expected
after balloon release), `myocardial_injury`, the biomarker-defined MI types
(type 1, 2, 3, 4a, 5, MINOCA, reinfarction, cardiac procedural myocardial
injury) and the risk-index nodes.

The record verdict reads the same entries. `must_not_call_absent` fails when a
called node is the `exact` target of a blocked dataset label, and lists the called
nodes. A blocked name that is itself a node id forbids that node. With no usable
map the verdict is `unavailable`, never a text comparison. A `broader` negative
entry forbids nothing.

## Rules for writing a map

1. Scope: ischaemia and MI labels only. PTB-XL SCP statements of class MI and
   the STTC ischaemic statements (AMI, ASMI, ALMI, ILMI, IMI, INJ*, ISC*, LMI,
   PMI, IPLMI, IPMI); LUDB `Ischemia` column labels; the STAFF III occlusion
   label (`src/evaluation/staff_labels.py`). AF, sinus rhythm, plain LBBB, axis,
   hypertrophy, conduction and the like are never mapped and stay uncovered. LUDB
   "normal" is the normal-axis label (Electric axis of the heart), not a normal
   ECG; it is out of scope and stays unmapped.
2. Build blind, from names and descriptions only. Read the dataset's own label
   definitions (`data/evaluation/catalogs/scp_statements.csv`,
   `data/evaluation/catalogs/ludb.csv`, the label text itself) and the KB node
   `Name` and `description`. Never the node's rule formulas. Do not run an
   evaluation, open its outputs or tune an entry against a score.
3. One rule for every entry: a KB node matches a dataset label when a clinician
   would read the node, as its description states it, as the same diagnosis
   (`exact`) or as a broader one (`broader`: the node is wider than the label).
   A node whose description does not cover the label means the label goes to
   `reviewed_without_match`, with the reason and the description it rests on.
   - Containment is of the clinical concept, not of words. Ischaemia is not
     infarction: a node whose description says ischaemia only does not cover an
     infarction label. A label spanning two walls is not contained in a one-wall
     node. A label that names the septum is not contained in a node whose
     description says "Anterior-wall".
   - A node description that names no acuity covers old and new events alike
     ("Anterior-wall ischemia/infarction" covers anterior MI, scar and ischaemia).
   - A description that mentions ST elevation as the node's pattern does not make
     ST elevation a condition of the label: ST-T and ST-depression labels are not
     excluded by it.
   - A STEMI label is a STEMI; a scar label is prior infarction. The wall is
     localisation detail, so both map `exact` to the STEMI and prior-MI nodes.
   - Posterior. A posterior label follows the dataset's own definition of it
     (LUDB "posterior wall" is as LUDB defines it); no terminology rule is taken
     from the papers.
   - Ischaemia that is transient (STAFF III balloon occlusion) is not infarction,
     so a STAFF entry that targets an "Ischemia or Infarction" node is `broader`,
     never `exact`.
   - Vessel-territory labels map to the node of their principal territory. LAD
     occlusion principally supplies the anterior wall although its territory
     includes the septum; this is why LAD is exempt from the septum exclusion.
4. Record the source of every entry and the reason for it. Record every in-scope
   label that has no match in `reviewed_without_match`.
5. Same rules for every KB. Re-read the new KB's diagnosis names and descriptions,
   copy no entry from another KB without re-checking it against this one, and
   write a new file named for the new `kb_hash`.

## Entries judged from the node descriptions

The nodes involved, as the KB states them:

- `anterior_stemi_localization`, "Anterior Wall Ischemia or Infarction":
  "Anterior-wall ischemia/infarction is associated with LAD occlusion and
  precordial ST elevation."
- `posterolateral_ischemia_suggested`, "Posterolateral Ischaemia Suggested":
  "An ECG pattern suggestive of posterolateral ischemia."
- `st_elevation_myocardial_infarction`: "ST elevation with chest pain meeting the
  stated ECG pattern."
- `prior_or_silent_mi`: "Prior or silent MI supported by pathological Q waves,
  imaging evidence of ischaemic-pattern myocardial loss, or pathological
  findings."

Positive entries (strict credits `exact` only; lenient credits both):

- `exact`: LUDB "STEMI: <wall>" (5) -> STEMI node; LUDB "Scar formation: <wall>"
  (6) -> prior-MI node.
- `broader` -> anterior node: PTB-XL AMI, ISCAN; LUDB "STEMI: anterior wall",
  "Scar formation: anterior wall", "Undefined ischemia/scar/supp.NSTEMI:
  anterior wall", "Ischemia: anterior wall"; STAFF LAD.
- `broader` -> posterolateral node: PTB-XL ISCLA, INJLA; LUDB "Ischemia: lateral
  wall", "Ischemia: posterior wall"; STAFF LCX.

Labels that stay in `reviewed_without_match` are listed with their reason in the
map. The judgement calls: the septum labels (PTB-XL ASMI, ISCAS, INJAS; LUDB
"Ischemia: septal", "Undefined ...: septal") are out because the anterior node
says "Anterior-wall"; LUDB "Undefined ...: lateral wall / posterior wall" are out
because the posterolateral node says ischaemia and the label includes scar and
suspected NSTEMI.

## Arteries without a KB node

STAFF III inflation recordings of an artery with no KB node (RCA, LM) are
positives whose label is uncovered. They stay in `reviewed_without_match`, are
reported as uncovered like any unmatched label, and are never negatives or false
positives. The "no myocardial ischaemia" negative entries apply only to the
`must_not_call` label, which only baseline and post-occlusion recordings carry.

## Files

- `kb1-e65a9c90ffae8dcd.json`: KB `run_20261201_160701` (V8, 43 Diagnosis nodes),
  committed on branch `runs/v8-full-20261201`. `graph_sha256` is the canonical
  graph digest (`cb4a80bc...b91548c`) that the `kb_stamp.json` committed on that
  branch (`data/graph_building/runs/run_20261201_160701/kb_stamp.json`) stores.
  Entries: PTB-XL 0 exact / 4 broader, LUDB 11 exact / 6 broader, STAFF III 13
  exact (all the negative label) / 2 broader; 27 `reviewed_without_match` rows.
