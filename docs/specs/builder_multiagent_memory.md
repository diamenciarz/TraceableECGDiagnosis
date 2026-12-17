# Spec: KB builder — multi-agent design and memory

Status: **Implemented** in KB builder package **V5** (`data/graph_building/agents/V5`, lead + section workers, ledger, memory stores). The builder is any implementation of the `KnowledgeBaseBuilder` interface (`../product/vision.md`); this spec remains the design reference for that package.

Literature behind it: the research note "Builder memory and multi-agent design – research" (Thesis Drive, Knowledge/04), which holds the full references.

## Why: what the evidence says

**Literature.** Multi-agent systems help mainly when work splits into independent parts, each agent gets its own context window, and the hand-offs follow a clear contract. An orchestrator–worker research system outperformed a single agent on its authors' internal research evaluation, but token spend alone explained most of the variance on a browsing benchmark. Across many multi-agent configurations, results ranged from large gains on decomposable tasks to large losses on sequential planning, and a failure taxonomy (MAST) reports high failure rates driven by withheld information, no clarification, repeated steps and no verification. Design consequence: **agents choose their method freely; what they receive and return is fixed.**

**Earlier builder designs in this repo** (from run logs and git history):

| Design | What went wrong | MAST failure type |
|---|---|---|
| Orchestrator + researchers + graph writer | The writer could not open source sections; researchers had no schema, so they proposed formulas outside it. In one run the audit flagged 75 items, 74 of them about quotes, before the run crashed. Child tool calls were not logged. | Information withheld; no clarification; no verification |
| Compact briefs between agents | Quotes and formulas were stripped from briefs by design, so the writer had to re-read everything. | Information withheld; repeated steps |
| Single agent with context offloading | Every write needs the exact text in context and nothing records what was already extracted. In one run it read sections 1,040 times (6.7× the corpus) and wrote to the KB 29 times. | Repeated steps |

Quote validation was an exact-substring check, so fragments that did not support the claim passed.

## Design

### Roles

- **Lead builder.** The only agent that writes to the KB. Plans the run, dispatches sections to workers, merges proposals, investigates disagreements between sources and writes.
- **Section workers.** Short-lived, one per section (or small section group). Workers judge what the text means (criterion, exception, condition for some patients); the lead combines knowledge across sections. Workers choose how to read and reason; only the contract is fixed.

#### Information flow: questions, findings, integration (decided 2026-10-19)

1. **Lead to worker: questions, not tasks.** The lead has not seen the section text, so it sends a list of things to find out, not things to do.
   - **First visit:** one broad question ("what diagnostic knowledge does this section contain?"), because the lead cannot know what to ask yet.
   - **Later visits:** targeted questions from the lead's notes, open conflicts, or pointers other workers reported.
   - **Briefing, picked by code:** the KB nodes related to the section (IDs, names, criteria and formulas; no quotes, no full history), found with the builder search tool and the ledger; the open questions for the section; the KB schema; the relevant global rules; the playbook.
2. **Worker to lead: findings.**
   - **Answers:** for each question, either findings or an explicit `not_found_here`. Both go into the ledger, so the same question is not asked of the same section twice.
   - **Unasked findings:** relevant knowledge the questions did not cover, in a separate list, so nothing is lost because the lead did not think to ask.
   - **Each finding** is a self-contained statement with at least one quote span (section, version, start, end, span kind) and a typed relation to the briefing: `new`, `adds_to <node>`, `conflicts_with <node>` or `related_to <node>`. The relation is a hint the lead may override; code logs both the hint and the lead's decision, so worker matching accuracy can be measured.
   - **Pointers:** references the worker saw but could not follow ("criteria in Table 2", "see the LBBB section").
   - **Digest:** two lines for the ledger.
   - A finding without a quote span is rejected by the schema. The worker guideline says why: every graph node must cite an exact quote, and the lead never reads raw text, so it cannot find the quote later.
3. **Lead: integration.** Only the lead writes to the graph. It creates, merges, splits and links nodes, adds edges across sections, records conflicts in node history, and follows pointers by sending a worker back with a specific question.
4. **Code:** writes the ledger, the run log and the node-history entries.

All guidelines stay general: they describe the kinds of questions and answers, never specific topics or sources.

Implemented 2026-10-20. V5 is a new package beside V4. A worker returns one submit_findings result. Code checks the schema and each quote span, and names the finding, the field, the reason, and what is allowed when a check fails. The worker retries. There is no length limit. The lead calls ask_sections. The first visit sends one broad question. Re-asking the same question with the same unchanged named nodes returns the stored result without starting a worker; a changed named node is a cache miss. Ask a new question for new work. A done section needs a reason and new questions, and that revisit is logged. Code writes the ledger, including not_found_here and each conflicts_with finding. The lead calls decide_finding. Code logs the worker hint and the lead decision. finish_sections waits until every finding from each section is decided, and keeps the worker digest when the lead gives none. The lead does not read section text. Parallel workers change speed only. findings.json and ask_sections_cache.json are one run's working memory and are not copied on fork.

- **Span kind.** Every quote span says whether it is `verbatim` source text, a `page_transcription` of a scanned page with no text layer, a `table_transcription`, or a `figure_description` written by the vision model. Only `verbatim` is shown in quotation marks. A page transcription renders as "transcribed from p. N" and is never shown or counted as verbatim. A table renders as "transcribed from Table N, p. X" and a figure as "described from Figure N, p. X". N is the number slot on the image-table or figure region that contains the quote, not the section's `table_number` or `figure_number`. A region with no number omits N, and so does a quote that spans two tables or two figures. Verbatim and page transcription quotes carry no table or figure number. The page is the section's page metadata.
- **Dispatch.** The lead sends sections to workers in any order and may re-send a section with new questions. Workers do the same work whatever the parallelism, so the number of parallel workers changes speed, not total tokens.
- **Verifier.** Code only, no AI checker (decided 2026-10-18). See below.

### Tools

- `quote(section_id, start, end)` is the **only** way to obtain quote text. A quote is a span reference resolved by code, so an invented quote cannot be produced.
- Write tools validate against the schema and return errors the agent can act on (which field, why, what is allowed). A failed quote does not append the whole section to the context.
- Source text is never held in memory; it is fetched by section ID when needed, so the design scales to any number of sources.

### Verifier (code only)

- **Schema and syntax.** Every node and formula is checked against the KB schema and the formula syntax. A failure returns an actionable message: the node, the field, what is wrong, what is allowed, and an example of a correct form.
- **Quote spans.** Every quote is a `quote(section_id, start, end)` reference; code checks that the span exists in that section and that the stored text equals the span exactly. An invalid span goes back to the worker with an actionable error (which proposal, which span, why) and the worker retries.
- **Quotes pass through the lead unchanged.** The lead accepts, merges or rejects proposals but never edits a quote; it handles span references, not text. A merged node keeps all supporting quotes from every proposal it absorbed.
- There is no model-based check of whether a quote supports a claim. That judgement belongs to the lead builder and is visible in the `source_conflict_resolved` node-history entries and the run log.

Implemented 2026-10-19. `quote(section_id, start, end)` returns the exact section slice and a span reference (`section_id`, `source_version`, `start`, `end`, `span_kind`, `text`). `span_kind` is derived from section metadata; the agent does not choose it. `source_version` is required on both `quote()` and verification of a stored span, and it is taken only from the literature source record. A section whose record has no version fails. A stored span whose version differs from the record is rejected, including a span that omits the version. Graph writes accept that reference and `quote_spans.verify_quote_span` checks the section, the offsets, and exact text equality before anything is written. A failure names the node or proposal, the span, the reason, and what is allowed, and does not append the section text. Only `verbatim` spans are shown in quotation marks. `page_transcription` renders as "transcribed from p. N".

### Section ledger: no budgets, no loops by design

There are no per-section token or tool-call budgets (decided 2026-10-18). Loops are prevented by the memory design instead.

- **The ledger is the agent's view of its own progress.** One entry per section: status (`pending`, `in_progress`, `done`, `failed`), the IDs of the nodes it produced, and a two-line digest of what was concluded. The lead reads the ledger instead of its raw history.
- **Context editing replaces `context_offload.py`.** Old tool results are cleared from the context completely, in the style of Anthropic's context editing. No `[#34] get-sections()` stubs are left behind. Anything needed again is fetched by section ID or read from the ledger.
- **Revisits are deliberate.** Re-sending a `done` section requires a reason and new questions. Both are written to the episodic run log by code, so every revisit is visible and countable.

Implemented 2026-10-20. `section_ledger.json` is one file in the run directory. It is not a continuation artifact, and a fork does not copy it. Each section id that `quote(section_id, ...)` accepts has one entry: status, node ids, a digest of at most two lines, questions and answers (`found` with a short finding, or `not_found_here`), open conflicts, conflict pointers, and a revisit count. A section becomes `done` only in the call that writes the digest. The same question, compared with whitespace and case folded, is a cache hit on `ask_sections` and returns the stored result. Re-opening a done section requires a reason and at least one new question and is written with `log_revisit`. Writes take the run lock and replace the file atomically. When `resolve_conflict` writes a `source_conflict_resolved` entry, each quoted section gains a pointer to that entry id and node id, and an open conflict with the same node id is closed. A no-op writes no pointer. The builder reads a compact view of about two lines per section. V4 mounts tools to read, start, record answers, record an open conflict, finish, fail, and revisit.

### Disagreements between sources

- **No source-priority rule.** There is no fixed order such as "trust source A over source B". The lead builder investigates, compares and decides which source to trust for each disagreement; that is the purpose of the builder.
- **Conflicts live in node history, not in the graph (decided 2026-10-19).** A choice between sources is a record of how the KB was built, not medical knowledge, so the reasoning agent must not see it. The lead builder writes a `source_conflict_resolved` entry into the affected node's history (`node_history.json`) with: both exact quotes with source, version and section; the outcome, either one chosen criterion or both kept as separate criteria with the conditions under which each applies; the reasoning; and the run. Conflicts not yet resolved live in the ledger, not in node history. The node keeps only the resulting criterion or criteria and their quotes.
- **Options, not answers (decided 2026-10-19).** The builder prompt and guidelines stay general: they describe the options the builder has when sources differ (choose one criterion with a reason; keep several criteria only when they share one formula, with the conditions under which each applies; leave the conflict open in the ledger) and leave the call to the builder's own judgement. They never name specific sources, thresholds or conflicts, and never say how a particular disagreement should be resolved, because that would overfit the builder to our test sources. Source-specific examples in this spec (such as the case-study section below) are for humans and test checks only and must not be copied into prompts.
- **The builder reads it; the reasoning agent never does.** Before editing a node the builder reads its history, and the section's ledger digest gets one line pointing to the conflict entry, so a later worker does not re-decide it unless a new source gives a reason. A conflict that cites a section not already on the node is counted in the per-source provenance log. A resolution whose quoted sections were already cited is counted only as `conflicts_resolved_without_new_source` on the run manifest.
- **All knowledge stays on graph nodes.** Criteria and their quotes live in the KB; build decisions live in node history.

### Node history: typed entries (decided 2026-10-19, implemented 2026-10-19)

Node history records only how the graph's contents changed. A failed edit, a rejected proposal or a revisit that changed nothing is not written there (those go to the run log). History is architecture-neutral: it never says which agent or role made a change, because a future builder may use a different design.

Two layers. The low-level operations (`created`, `edited`, `deleted` for nodes and edges) stay as they are; the viewer, forks and checkpoints depend on them. On top, each content change is one typed entry that lists the operations it caused, so a split reads as one change, not five edits.

| Type | Records |
|---|---|
| `source_conflict_resolved` | every quote and every source involved, the outcome (one criterion kept, or several kept when they share one formula and the conditions differ), the reason |
| `citation_added` | a new source supports the node without changing it (the "re-cited" count for the scaling test) |
| `criterion_refined` | old and new value or condition, and the quote that caused it |
| `split` | the original node stays and new nodes are created (for example by age, sex or lead). Each new node links to the original when the relationship rules allow it |
| `merged` | duplicates combined, all quotes kept, the removed node's ID |
| `edition_superseded` | the citation now points at a new source version, unchanged or reworded. No entry when the citation is unchanged |
| `global_rule_applied` | the node changed because of a builder rule, with a link to the rule |
| `edge_from_cross_reference` | an edge was created because one section refers to another, with both sections recorded |

Every entry also records the run ID, the builder version (git commit) and the source version; the run log, not node history, says which component did what. Entries are written by code when the matching graph-changing builder tool runs (`resolve_conflict`, `split_node`, `merge_nodes`, ...), never as free text, so a change cannot be recorded without being made.

- **Not node history:** verifier rejections, rejected proposals, revisits, and conflicts not yet resolved go to the run log and the ledger. Whether a quote came from a table or figure is the span kind, not a history event.
- **Builder access:** a history tool for any node or edge returns the typed entries by default and the low-level operations only on request. The reasoning agent has no history tool.
- **For the paper:** the entries can be described with W3C PROV-O terms (entry = activity, node versions = entities); the KB does not need the PROV format.

Implemented 2026-10-19. `node_history.json` schema version 2 is the only history version. It stores low-level operations (`created`, `edited`, `deleted` for nodes and edges) in `events` and typed entries in `entries`. Older operation names and `{source_id: substring}` quotes are not accepted. Each entry has a stable `entry_id` (`h1`, `h2`, …) that a later ledger digest can point at, plus `run_id`, `builder_version` (git commit and dirty flag from `run_records.gitinfo`), and `source_versions`. Quotes on an entry are span references (`text`, `source_id`, `source_version`, `section_id`, `section`, `start`, `end`, `span_kind`). Entries are written only by the graph tools `resolve_conflict`, `split_node`, `merge_nodes`, `add_citation`, `refine_criterion`, `supersede_edition`, `apply_global_rule`, and `link_cross_reference`, and only when the graph changes. A failed edit, a rejected proposal, or a no-op is appended to `run_log.jsonl` as `history_skipped` and does not touch node history. History has no agent or role fields. The builder tool `read_history` returns typed entries unless `include_operations` is true. The reasoning pack still receives kept quote excerpts from low-level operations; it does not receive typed entries or quotes that a conflict entry did not keep.

A resolved conflict still lists every quote and every source version. `conflicts_resolved` is counted only for the literature source being integrated: a source that has a quote whose section was not already cited on the node. Sources already cited are not counted again. If every quoted section was already on the node, no literature source is credited and the per-source counters stay unchanged. That resolution is counted once, by code, on `run_manifest.json` as `conflicts_resolved_without_new_source`. `several_kept` is allowed only when every kept criterion is the same formula and the conditions differ. Different thresholds or formulas are rejected, and the caller splits them into separate rules. The formula is stored unchanged. Conditions are written on the description as "formula when conditions". They are not folded into the formula.

`edition_superseded` is written only when the citation section changes. The same section id writes nothing. Unchanged wording increments no counter. Reworded wording increments `nodes_content_changed`.

`nodes_created` counts each node written by a `define_*` tool, by `propose_tree`, by `repair_tree`, each child created by `split_node`, and a merge that creates a new surviving node, once for each distinct literature source on that node's quotes (the last listed version of a source). A merge that keeps an existing node as the survivor does not count in `nodes_created`. An extractor apply that is not one of those tools does not count. `citation_added` increments `nodes_recited`. `merged` increments `nodes_merged` for both kinds of merge. A criterion change, split, global rule, or reworded edition increments `nodes_content_changed`.

A split keeps the original node. Each new node links to it when the schema allows that pair: ECG and Patient use `derived_from` (new node to original), Rule uses `triggers` (new node to original), Qualifier uses `qualifies` (new node to original). Diagnosis uses `subtype_of` (new node to original). The new Diagnosis is the more specific one.

## Memory: four kinds, one job each

| Kind | Holds | Written by | Lifetime | On fork |
|---|---|---|---|---|
| Working | The run plan and the section ledger (status, nodes produced, two-line digest per section) | Lead builder | One run; discarded after | Not copied |
| Semantic | The KB plus `global_rules.json` (builder-only sentences, each with its source quote) | The builder itself | Persistent | Copied |
| Procedural | A playbook of lessons learned, updated after each run in the style of ACE (agentic context engineering) | The builder, after each run | Persistent | Copied |
| Episodic | A run log of every tool call by every agent, including workers, and every revisit with its reason and questions. Implemented as `run_log.jsonl` (`src/run_records/`) | Code, not the model | Persistent, append-only | Kept with the parent; the fork starts its own |

Implemented 2026-10-20. The run directory holds `global_rules.json` for semantic memory and `playbook.json` for procedural memory. Both are persistent and are copied when a run is forked. The section ledger is not copied. The playbook is a list of short bullets. `update_playbook` applies deltas and appends a `playbook_updated` event with the operation counts. Duplicate bullet text is rejected. The builder context includes the playbook. A long playbook shows the bullets with the highest helpful-minus-harmful score, up to a fixed cap. Global rules stay out of the reasoning pack.

Decided 2026-10-23. The builder creates the playbook and the global rules by itself and applies them automatically. Nothing is approved during a run or after it. A rule's `status` is `proposed` or `applied` only to record whether a node edit used the rule. It is not a human approval step. The Build Knowledge Base window shows both for any run in the Memory & Rules panel (`GET /api/builder/memory?path=...`). The panel lists each playbook bullet with its helpful and harmful counts, and each rule's statement, scope, status, applies_to, and quote text with its source id. A missing file is an empty list. The reasoning agent still does not receive the rule file or the playbook.

Removed 2026-11-13 (STA-410). The builder playbook is gone: no tools, no injection, no fork copy, and no Memory panel section. Legacy `playbook` rows in old state manifests still load; new runs do not create or persist that store.

### Global rules

A global rule is knowledge defined once and used in many places, written as a short sentence for the builder. Global rules are **builder-only**: they are copied on fork and are never shown to the reasoning agent. What a rule means for diagnosis is encoded on graph nodes (for example a shared criterion node), so the reasoning agent sees it through the KB. Entry shape:

```json
{
  "id": "st_elevation_thresholds",
  "statement": "One sentence for the builder, e.g. which criterion node every diagnosis using ST elevation must link to.",
  "scope": "source | corpus",
  "applies_to": ["diagnosis families", "node types", "feature patterns"],
  "source_ids": ["..."],
  "quote": {"section_id": "...", "start": 0, "end": 0},
  "status": "proposed | applied"
}
```

`status` records whether a node edit has used the rule (`proposed` until then, `applied` after). It is not a human approval step. The builder records and applies rules by itself, with no approval during a run or after it.

Tools: record a rule, list rules, apply a rule to nodes. The code verifier checks the rule's quote span like any other quote.

Implemented 2026-10-20. `global_rules.json` uses schema version 1. Each rule stores an id, a one-sentence statement, a required scope (`source` or `corpus`, with no default), `applies_to`, `source_ids`, a verified quote span, and a status of `proposed` or `applied`. The stored quote is the verified span, including its text, source id, source version, section id, offsets, and span kind. `record_global_rule` adds a rule or updates one that is still proposed. `list_global_rules` returns id, scope, status, statement, and applies_to. `apply_global_rule` rejects an unknown rule id and lists the known ids. It sets the rule to applied only after a `global_rule_applied` history entry is written. A no-op or a failure leaves the status proposed. How the rule is encoded on nodes stays the builder's choice. The reasoning agent does not receive the rule file or its statements. A person reads the playbook and the rules after the run in the Memory & Rules panel (`GET /api/builder/memory?path=...`).

When a source defines a standard list of terms or statements, the builder records one corpus-scoped global rule (`record_global_rule`, scope `corpus`) so node names use those terms, and the rule quotes the list entry. A corpus with no such list is unchanged. The builder does not depend on a particular file; it follows the literature it was given.

### First test case: ST elevation (Fourth Universal Definition of MI, Table 2; AHA/ACCF/HRS Part VI)

- **The rule:** new ST elevation at the J-point in 2 contiguous leads, ≥1 mm in all leads other than V2–V3; in V2–V3 ≥2 mm in men ≥40 years, ≥2.5 mm in men <40 years, ≥1.5 mm in women regardless of age; only in the absence of LVH and bundle branch block. Posterior V7–V9 use ≥0.5 mm (≥1 mm in men <40); right-sided V3R/V4R ≥0.5 mm (≥1 mm in men <30). Companion: new horizontal or downsloping ST depression ≥0.5 mm in 2 contiguous leads.
- **Target encoding:** one criterion node with thresholds by lead group, sex and age; STEMI, the MI types' "new ischaemic ECG changes", reinfarction and the bundle-branch-block rules link to it. Local overrides (e.g. reinfarction's flat 1 mm) are explicit, documented exceptions.
- **Second source:** AHA/ACCF/HRS Part VI (Wagner et al., 2009), "Threshold Values for ST-Segment Changes → Recommendations", states the J-point thresholds by sex, age and lead as text, including V3R/V4R, V7–V9 and J-point depression. It fills the gap left by Table 2. It does not match the Universal Definition everywhere (V7–V9: 0.5 mm for all vs ≥1 mm in men <40; ST depression: −1 mm outside V2–V3 vs ≥0.5 mm), so it is also the first test of `source_conflict_resolved` history entries (the builder decides how to resolve it; the prompt does not tell it).
- **Current state:** no build has stored it as a global rule. The newest build has the right V2–V3 numbers but only for STEMI; reinfarction uses a flat 1 mm and the MI types use a manually entered yes/no input. The ST-depression criterion had no quotable source text.
- **Checks:** exactly one node holds the V2–V3 cut-points; every MI-type rule reaches it; no other formula re-encodes contiguous-lead ST elevation without a documented override; a woman with V2 = V3 = 1.6 mm fires, a 35-year-old man with 2.2 mm does not; each disagreement between the two sources has a `source_conflict_resolved` history entry on the affected node.

## Sources

- **Fourth Universal Definition of MI (2018)** is already a source (`Fourth_Definition_of_MI_2018`).
- **AHA/ACCF/HRS Part II (Mason et al., 2007)**, the diagnostic statement list: statement wording and vocabulary (`AHA_Standard_Statements_2007_PartII`).
- **AHA/ACCF/HRS Part VI (Wagner et al., 2009)**, acute ischaemia/infarction: the ST threshold recommendations that fill the Table 2 gap (`AHA_Ischemia_Infarction_2009_PartVI`).
- Both AHA sources arrive as Markdown and are converted to sections deterministically by `literature.markdown_split`. They are © AHA with no redistribution; while the repo is private they are tracked so both machines share them, and they must be left out of any public release. Adding them creates a new KB fork, as for any added source.

## Prerequisites

1. **PDF table extraction.** Table 2 is an image in the Universal Definition PDF and was dropped by text extraction. The Part VI source now provides the thresholds as quotable text; table extraction is still needed for other image tables.
2. **Logging every worker tool call** in the episodic run log, so failures can be measured per agent. Implemented in `src/run_records/` (`run_log.jsonl`). The current builder writes its tool calls there; a later builder passes each worker's agent id into the same functions.

## Decisions and open questions

- **Decided (2026-10-18, clarified evening; search tools revised 2026-10-20):** no embeddings in the knowledge base, the graph, or the reasoning/prediction agent; they are not explainable. Meaning-based search IS allowed as a builder-only discovery tool, used alongside section IDs, the ledger and global rules. It only changes which sections the builder reads: every node must still cite an exact quote by section and position. Every search is logged (query, tool, method, returned section IDs, scores) in `run_log.jsonl` and `search_log.jsonl`; the index is built from source text with a pinned model so results are reproducible. There is no score threshold.
- **Implemented 2026-10-20:** Literature search is three tools. Each takes optional `file` and `version` filters and optional `top_k` (default 3, maximum 10). There is no score threshold, and a shorter candidate list returns fewer hits. `find_sections_about` is for a topic or idea: BM25 plus embeddings, fused by reciprocal rank fusion (k=60). `find_sections_mentioning` is for a name or term that may be spelled differently (RapidFuzz WRatio at its default settings). `find_exact_text` is for a verbatim phrase (case-insensitive substring). BM25 alone and embeddings alone are not tools. The index is section title plus body (`src/graph_building/section_index.py`). The embedding index is cached per source version by pinned model name and a hash of the section texts. The BM25 index is cached per source version by that same text hash, with no model name. BM25 is `bm25s` 0.3.14, Lucene variant, k1=1.2, b=0.75 (Apache Lucene's BM25Similarity defaults, https://lucene.apache.org/core/9_9_0/core/org/apache/lucene/search/similarities/BM25Similarity.html, inside the ranges 1.2 to 2 for k1 and 0.5 to 0.8 for b given by Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", Foundations and Trends in Information Retrieval 3(4), 2009, https://doi.org/10.1561/1500000019), over lowercase tokens with that library's English stopwords and no stemmer. BM25 results from several source versions are fused by reciprocal rank fusion of the per-version rankings (k=60; Cormack, Clarke and Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods", SIGIR 2009, https://doi.org/10.1145/1571941.1572114), and a single version keeps the raw BM25 score inside that ranking. Meaning-match order is reciprocal rank fusion of that BM25 ranking and the embedding ranking (k=60). The default embedder is `OpenAIEmbeddings` on the knowledge-base builder's OpenAI-compatible connection. With no embedder, `find_sections_about` returns an error and `find_exact_text` and `find_sections_mentioning` still work. Each search log row records the tool, the method (`exact_match`, `closest_match`, or `meaning_match`), the query, the section ids, and the scores. Embeddings are not stored on the knowledge base, the graph, or the reasoning agent.
- **Decided (2026-10-18):** no per-section budgets; loops are avoided by the ledger, context editing and logged revisits.
- **Decided (2026-10-18):** the verifier is code only (schema and syntax with actionable errors, exact quote spans).
- **Decided (2026-10-18):** no source-priority rule; the lead builder decides and writes a DecisionRecord node. **Superseded 2026-10-19:** the decision is a `source_conflict_resolved` entry in the affected node's history, not a graph node.
- **Decided (2026-10-18):** parallel worker count is a speed choice only; it does not change total tokens.
- **Decided (2026-10-18):** the Table 2 gap is filled by adding AHA Part VI as a source rather than patching the Universal Definition text.
- **Decided (2026-10-20):** a global rule's scope is required. There is no default. The value is `source` or `corpus`.
- **Decided (2026-10-20):** encoding a global rule on nodes stays the builder's choice.
- **Decided (2026-10-20):** a new builder implementation alongside the current one. The package is `data/graph_building/agents/V5`. V4 stays runnable and unchanged.

## Source and section metadata (implemented 2026-10-19)

Each literature package has a schema-checked `source.json`: source id, version, title, authors, year, edition, document type, and publisher. Section rows do not copy those fields. `literature.load_sections` joins them and adds page range, heading path, and span-kind availability (`verbatim`, `page_transcription`, `table_transcription`, `figure_description`). Table and figure numbers (`table_number`, `figure_number`) are written on the section record at ingest from the optional number slot on an image-table or figure header, not from a search of the prose. A PDF layout table's number is written to `page_objects.json` only when that table object exposes one. Caption prose is not read. Layout tables from that sidecar on the section's pages are included with the image-table headers when the section is stamped: `table_number` is set only when every layout table and image table in the section carries the same number. A missing or disagreeing number is stored as none. If `page_objects.json` is absent, only the image-table and figure headers are used. The builder header shows year and document type, and a number when the section has one.

The default text dump still does not OCR. `python -m ecgpipeline documents ingest-scans <package>` is opt-in: pages with no text layer go through the vision model, the new sections carry span kind (`page_transcription` for plain transcribed text, or a table or figure kind when the page is one of those) and page number, and tokens and cost go through `src/run_records`. A builder run records the source list and versions on `run_manifest.json` from `source.json` when that file is present.

## Per-source provenance log (decided 2026-10-18, implemented 2026-10-19)
Evaluations are chosen after the builder and reasoning are improved, but the builder must already record, for every source it processes: nodes created, nodes merged, nodes only re-cited (citation added, content unchanged), nodes whose content changed, detected conflicts (`source_conflict_resolved` history entries), and tokens + cost per page. Written by code. Any normal fork chain then yields the scaling-experiment data without extra builds.

`src/run_records/` aggregates those counters into `provenance.json` (including tokens and cost per page) and appends each increment to `run_log.jsonl`. A resolved conflict whose quoted sections were already on the node does not change these per-source counters. That case is the run-manifest total `conflicts_resolved_without_new_source`.

## Run manifest (2026-10-18, Writer's request; implemented 2026-10-19)
Every build run saves next to the KB a `run_manifest.json`: git commit (and dirty flag), model names and settings per role, source list with versions, start/end time, total tokens and cost, and `conflicts_resolved_without_new_source` (resolved conflicts that credited no literature source). Node history (including `source_conflict_resolved` entries), the search log and the per-source provenance log are kept as run files so the paper can quote them without reruns. Evaluation runs save the same manifest plus the delineator setting.

`src/run_records/` starts, updates, and finalizes that file. Extra fields, including an evaluation run's delineator, live in `metadata` (`metadata.delineator`). Role names are free-form strings supplied by the caller.

## Run records (implemented 2026-10-19)

Code in `src/run_records/` writes the files below. The current builder calls it for the manifest, each tool call, and literature search. Later builders and evaluation runs call the same functions. Progress hooks (`ProgressHooks`) do nothing when no UI is connected, and a hook that raises is ignored.

| File | Contents |
|---|---|
| `run_manifest.json` | Git commit and dirty flag, model and settings per role, sources with versions, start and end, total tokens and cost, `conflicts_resolved_without_new_source`, plus `metadata` |
| `run_log.jsonl` | Append-only. `tool_call` (agent id, parent id, role, tool, arguments, result summary and size, tokens, cost, timestamps), `revisit` (section, reason, questions), `relation_decision` (hint, decision, and both agent ids) |
| `search_log.jsonl` | Same search events as the run log: query, tool, method, section ids, scores |
| `provenance.json` | Per-source counters and tokens and cost per page |

## Context per turn (decided 2026-10-19; all four Anthropic context-engineering techniques)
1. **Just-in-time reads.** Sections live on disk; agents fetch them by section ID or by one of the three logged builder search tools (`find_exact_text`, `find_sections_mentioning`, `find_sections_about`). Nothing is preloaded.
2. **Notes outside the window.** The ledger is the agent's memory of what it saw: per section, status, produced node IDs and a 2-line digest. Code enforces that a section is only `done` once its ledger entry is written.
3. **Sub-agents return concise results.** Workers read in a fresh context and return a structured proposal. Prompt guidelines ask them to answer concisely, without wasted text, but there is **no hard length limit** on a worker's reply, because some sections genuinely need longer answers (decided 2026-10-19). The code verifier checks the proposal's schema only, not its size. The lead never sees raw section text it did not request.
4. **Clearing and compaction.** Old tool call+result pairs are removed completely (no stubs). When the context passes a threshold, the agent writes a structured hand-off note into the section ledger: current plan, next step, and open leanings. Code rejects a missing or empty field. The restart context is the task, the rules, the ledger view, that note, the last complete tool pairs kept word for word, and a code-built list of open work. No model call writes a summary. The warning is re-issued once (`HANDOFF_RETRY_TURNS` is 1); if no new note was written, the reset happens anyway and a `handoff_missing` event is logged.

Each lead turn therefore holds: task and rules, ledger view (~2 lines per section), the 1–2 sections in focus, and the last few tool pairs. That is roughly 30–60k tokens regardless of source size, so cost grows with pages, not pages squared. Summaries may be lossy because the original is always re-fetchable by ID. Reference: Anthropic, "Effective context engineering for AI agents"; Zhang, Kraska & Khattab, Recursive Language Models (arXiv:2512.24601).

Implemented 2026-10-20. V4 no longer mounts `list_context` or `offload_context`. Old tool call and result pairs are removed completely once the last billed prompt reaches the configured trigger, and the last few pairs are kept. A configured list of tool names is never cleared. A call is removed only together with its result. V4 config sets the clearing trigger at 100000 prompt tokens and keeps the last 3 pairs. When that fixed point is not strictly below 80% of the current context limit, clearing uses half of that limit instead, so it still happens first. At 80% of the limit the harness injects one note telling the agent to call `write_handoff` with the current plan, the next step, and the open leanings. `plan` and `next_step` are required non-empty one-line text of at most 240 characters. `open_leanings` is a required non-empty list of non-empty one-line strings; pass `["none"]` when nothing is open. The note is stored on `section_ledger.json` under `handoffs` (plan, next_step, open_leanings, written_at, sequence) and appended to `run_log.jsonl` as `handoff_written`. The warning records how many hand-offs were already stored. A new valid note resets on the next turn: the model keeps the task message, a fresh ledger view, the hand-off note, the last complete tool pairs word for word, and a code-built list of open work. `context_compacted` is logged with `handoff` true. Its removed ids leave out the call ids that were kept, and `kept_count` is the number of pairs kept. If none was written, the warning is re-issued once (`HANDOFF_RETRY_TURNS` is 1). The reset then happens anyway, includes the previous hand-off note when one exists, keeps those pairs and the open-work list, logs `context_compacted` with `handoff` false, and logs `handoff_missing`. The system prompt is unchanged. No model call writes a summary. Each clearing and compaction is appended to `run_log.jsonl` as `context_cleared` or `context_compacted`, with the removed tool call ids and counts. The V4 status line shows the ledger view in place of the coverage line. The viewer turn replay reads the execution log and does not read `run_log.jsonl`, so it does not apply these events.

The diagnosis-reasoning agent uses the same three rules (256k-step limit, 100k clearing with the 50% fallback, automatic hand-off and reset at 80% of M) through the shared helpers `agent_context_window`, `clear_trigger_for`, `reset_trigger_tokens`, and `clear_old_tool_pairs`. Its stored cap is `reasoning_context_tokens`, not `builder_context_tokens`. The V4 reasoning hand-off is code-built from the current stage, plan, hypotheses table, and unresolved items so the stage runner continues in that stage after the reset. `rules_only` is not a model loop.

## Related work behind these decisions

Rule (2026-10-19): every design decision based on related work names its source, so the report can cite it. The one list, with a BibTeX entry per source, is [Design decisions and their sources](https://docs.google.com/document/d/1OdHEbtdQDeIwc_4Q9lZRSr8-DOQkdvSmFwfyk6Zc7Ng/edit) (Drive Knowledge/04, owned by Researcher). Add new sources there, not here.
