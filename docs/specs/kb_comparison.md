# Knowledge-base comparison (spec, draft)

Status: comparison page implemented. Diagnosis pairs are confirmed by the Compare diagnoses model (`diagnosis_matching`). Patient agreement stays empty until an evaluation test set is chosen (decision 2).

## Today
- Backend: `compare_builder_graphs` returns `compare_repeatability`. Diagnosis rows are `exact`, `llm`, `candidate`, `only_a`, or `only_b`. Rule-tree similarity and qualifier Jaccard run on matched diagnoses. The report also has:
  - `summary`: five scores, each `{value, explanation}`. Diagnosis overlap is matched diagnoses / union. A matched diagnosis is an exact pair or a model-confirmed pair (`n_exact + n_llm`), and each such pair counts as one. Every diagnosis that is not in a matched pair counts as one, including both sides of a proposed pair, so `n_union` is `n_exact + n_llm + (n_candidate * 2) + n_only_a + n_only_b`. The score is null when the union is empty. Rule agreement is the mean rule-tree similarity over paired rules of matched diagnoses (a diagnosis with more paired rules weighs more), null when there are no paired rules. Threshold agreement is the share of shared numeric cut-offs with equal values. Comparisons in rule expressions are parsed with `ast`. A cut-off is shared when the same feature and operator appear in both matched rules; a numeric constant on the left is flipped so `1 <= ST` is the same cut-off as `ST >= 1`. Counts are pooled across paired rules. The score is null when no cut-off is shared. Citation overlap is the Jaccard of passage clusters (clusters that contain both knowledge bases / all clusters), null when neither knowledge base cites a passage. Patient agreement is `null` with the explanation "Patient agreement stays empty until an evaluation test set is chosen." No reasoning or diagnosis is run for it.
  - Marked differences on each paired rule row, and on unpaired rules: `changed_threshold`, `added_condition`, `removed_condition`, `different_quote`. Quote marks use the rule card (the rule node, its formula children, and its qualifiers).
  - `source_coverage`: cited sections per knowledge base, keyed by `source_id` then `section_id`, with `a` / `b` flags and span counts, plus the passage-match rule.
- Passage match: two quote spans (node attribute `quote`, fields `section_id`, `source_id`, `start`, `end`) are the same passage when `section_id` is the same and the half-open ranges `[start, end)` overlap. Touching at an endpoint does not overlap. Spans missing `section_id` or with `end <= start` are ignored. Within one knowledge base, exact `(section_id, start, end)` duplicates collapse. Overlapping spans in the same section form one cluster across both knowledge bases.
- `list_builder_runs` adds `parent` (a fork's `inherited_from`, otherwise null) and `builder` (the same value as `agent_name`). `/api/builder/runs`, `/api/builder/compare`, `/api/builder/compare/match`, and headless `kb compare` return those payloads. The text form of `kb compare` also prints the five scores.
- UI: `components/compare/ComparePage.tsx` is its own page, opened from Home (`open-compare`, "Compare Knowledge Bases") and from the Build Knowledge Base header. The pair picker lists any two knowledge bases and their checkpoints; each row shows parent and builder. The page shows the summary strip, diagnosis alignment, drill-down through `CompareRuleBoards` with the differences marked, a source coverage map (one bar per knowledge base), and an empty patient-agreement grid. The old in-builder compare panel is that header button. There is no single composite score and no embedding.

## Diagnosis matching
Names are compared after lowercasing and turning `_` and `-` into spaces. An exact pair is a 1:1 match on `label`, then a 1:1 match on `Name`. Each node is used once. Exact pairs never go to the model.

The remaining diagnoses are pre-paired one-to-one, greedily, by RapidFuzz `WRatio` (`closest_match`), best score first. There is no score cutoff. When one side has more diagnoses, the extras are `only_a` or `only_b`. Before the matcher runs, each pre-pair is a `candidate` row. Candidates are shown on the page and their rule boards are visible, but they are not matched: they do not count in the summary scores or in the counted rule comparison.

`POST /api/builder/compare/match`, the "Match diagnoses" button, and `kb compare --match-diagnoses` / `ecgpipeline repeatability --match-diagnoses` / `python -m graph_building.repeatability --match-diagnoses` run the matcher. The model is the Compare diagnoses use case (`diagnosis_matching`) through `chat_openai` / `connection_for`. Select LLM Provider has its own dropdown for this use.

The model sees the pre-pairs best first. Each pre-pair includes both diagnoses' descriptions and the quote text they cite. Leftovers follow the pairs. The prompt says pairs further down the list are weaker and that the model decides what to keep, switch, or cut. The prompt does not name a source or a diagnosis.

The only tool is `record_match`. `action` `pair` takes both diagnosis ids and a reason. `action` `unmatch` takes one id. The tool rejects a pair that reuses a diagnosis already paired, so matching stays one-to-one. Anything the model never addresses stays unmatched.

A model-confirmed pair is an `llm` row and carries the reason. With saved decisions, there are no `candidate` rows. Only `exact` and `llm` pairs are matched.

Decisions are a JSON file under `GENERATED_ROOT/diagnosis_match_cache/`, one file per ordered pair of graph paths. The file name is the two run keys plus a short hash of the two path strings. Compare and the CLIs load that file, so reopening the page does not call the model. Running the matcher again replaces the file. A failed model call leaves the previous file in place. Swapping side A and side B is a different pair.

Before matching, the page shows exact pairs as bands, candidate pairs as proposed pairs with a note that they are not counted yet, and leftovers at the edges. The button reads "Match diagnoses". After a saved run it reads "Match again", `llm` pairs show their reason, and diagnoses the model did not keep move to the edges.

Rule pairs are exact when their formulas are the same canonical AST (or the same stripped text when a formula does not parse). A label match with a different formula is not a pair. Qualifiers with any shared literature source can pair; a qualifier with no source is set aside. The page does not show a cutoff.

## Principle
Lead with what changes for a patient, then drill into graph detail.
No single composite score (it hides why graphs differ). No full node-link overlay (unreadable at 200+ nodes).

## Summary strip (five scores, each with a one-line explanation)
- **Diagnosis overlap**: matched diagnoses / union of diagnoses. Matched means exact or model-confirmed.
- **Rule agreement**: paired rules divided by the rule union, summed only over matched diagnosis pairs. Rules under one-sided diagnoses are excluded. Mean tree similarity, exact share, and mean leaf Jaccard are descriptive sub-fields.
- **Threshold agreement**: share of shared numeric cut-offs with equal values (e.g. ST >=1 mm vs >=2 mm differs).
- **Citation overlap**: share of claims grounded in the same source passages.
- **Patient agreement**: both KBs run in free mode (no tokens) on an evaluation test set; share of patients with the same diagnoses. Shown next to chance-corrected agreement (Cohen's kappa per diagnosis) and agreement counted only where at least one KB fires, since most diagnoses are absent in most patients and raw agreement is inflated.

## Views
- **Diagnosis alignment**: two columns. Exact and model-confirmed diagnoses are linked. Proposed pairs sit with them until matching, and are not counted. Unmatched diagnoses sit at the edges.
- **Diagnosis drill-down**: existing rule boards with differences marked (changed threshold, added/removed condition, different quote). Counted rule comparison uses exact and model-confirmed diagnoses.
- **Source coverage map**: one bar per KB across source sections showing cited sections; gaps (e.g. a dropped table) are visible.
- **Patient agreement grid**: patients x diagnoses, cells A only / B only / both / neither; a click opens the patient in the triple-panel view.

Colours: A and B keep fixed colours everywhere; shared content is neutral (dark theme tokens from DESIGN_SYSTEM.md).

## Design rationale
Covers all three comparison designs of Gleicher et al. 2011 (Visual comparison for information visualization): juxtaposition (alignment columns), explicit encoding of differences (summary strip) and marked differences in the drill-down; cite in the thesis.

## Decisions (2026-10-18)
1. Comparison is its own page.
2. Patient agreement stays empty until an evaluation test set is chosen.
3. Both uses (fork vs parent, and repeatability of two runs) are supported: the user picks any pair of knowledge bases from a list. The pair picker shows each KB's parent and builder so either kind of pair is easy to find.

## Decisions (2026-10-21)
4. Diagnosis matching above an exact name is a model decision, not a score cutoff. The model is Compare diagnoses (`diagnosis_matching`), not Diagnose Patient. Exact pairs stay in code. The page button runs the matcher; saved decisions are reused until the button or the CLI flag runs it again.
