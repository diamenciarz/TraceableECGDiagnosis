"""Descriptions the knowledge-base builder sees for graph-write tools.

Batch tools take one object or a list. The schema only shows that argument, so
each description names the fields inside the object.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from kb.patient_datatypes import PATIENT_DATATYPES_V5, patient_datatypes_phrase

QUOTE = """\
Return the exact text of one character span in a section. This is the only way to obtain quote text.

section_id: citation id from the section tools (file/version/index). Required.
start: inclusive character offset into that section's text. Required.
end: exclusive character offset. Required. end must be greater than start.

Returns a span reference. Pass that object, unchanged, as quote on a graph write. span_kind is set from the section metadata; do not choose it. It is verbatim, page_transcription, table_transcription, or figure_description. source_version is the literature source record's version and is required. A section whose record has no version fails. A failure names the section length and a short window around the offsets. It does not return the whole section.
"""

_SPAN = (
    "one span reference from quote(section_id, start, end), or a list of them. "
    "Pass the object unchanged. Do not pass {source_id: substring}. "
    "span_kind is set by quote(); pass it back unchanged. "
    "source_version is the literature source record's version and is required."
)

_CITE = f"""\
thoughts: how this write used the cited sections. Required.
quote: {_SPAN} Required.
sources: optional. Pass ["-1"] only for builtin ECG and omit quote. Literature ids come from each span's section_id."""

FINDINGS_ARG = (
    "findings: list of finding ids from ask_sections. Required. "
    "Code expands each id to stored, already-verified quote spans with text "
    "and derives sources. Do not type offsets or quote text."
)

_CITE_FINDINGS = f"""\
thoughts: how this write used the cited sections. Required.
{FINDINGS_ARG}"""


def rewrite_cite_description(text: str) -> str:
    """V5 write-tool text: cite finding ids, not quote spans."""
    out = str(text or "")
    out = out.replace(_CITE.strip(), _CITE_FINDINGS.strip())
    out = out.replace(_MODIFY_CITE.strip(), _CITE_FINDINGS.strip())
    out = out.replace(f"quote: {_SPAN} Required.", FINDINGS_ARG)
    out = out.replace(
        "quote: one span reference from quote(section_id, start, end), or a list of them. Required.",
        FINDINGS_ARG,
    )
    out = out.replace(
        "quotes: at least two span references from quote(section_id, start, end). "
        "Each object includes text, source_id, source_version, section_id, section, start, end, and span_kind. "
        "Pass them unchanged. Required.",
        "findings: at least two finding ids from ask_sections. Code expands them to stored quote spans. Required.",
    )
    out = out.replace(
        "quote may instead be a list of span references from quote(section_id, start, end). Pass each object unchanged.",
        "Pass findings, a list of finding ids from ask_sections.",
    )
    out = out.replace(
        "old_quote: a span reference from quote(section_id, start, end) for the citation to leave. Required.\n"
        "new_quote: a span reference from quote(section_id, start, end) for the citation to keep. Required.",
        "findings: finding ids for the new edition. Required. "
        "Code chooses the old citation from the node's stored quotes.",
    )
    out = out.replace(
        "from_section: a span reference from quote(section_id, start, end) for the referring section. Required.\n"
        "to_section: a span reference from quote(section_id, start, end) for the referred section. Required.",
        "findings: two finding ids, referring section then referred section. Required.",
    )
    out = out.replace(
        "quote is one span from quote(section_id, start, end), or a list of\n"
        "        spans. source_ids is optional; when omitted it is taken from the\n"
        "        verified spans.",
        "findings is a list of finding ids from ask_sections. Code expands them "
        "to quote spans and derives source_ids.",
    )
    out = out.replace(
        "define_ecg_node, define_patient_node, and define_rule_node already add formula edges.",
        "propose_tree already adds formula edges from formulas.",
    )
    out = out.replace(
        "including formula, quote, thoughts, incoming, and outgoing.",
        "including formula, findings, thoughts, incoming, and outgoing.",
    )
    out = out.replace(
        "Pass worker span references to graph writes unchanged.",
        "Cite findings by id in findings. Code adds the quotes and marks them decided.",
    )
    out = out.replace(
        "The result has statements, relation hints, targets, span references,\n"
        "        pointers, and digests. Span references do not include quote text.\n"
        "        Pass those span references to graph writes unchanged.",
        "The result has id, statement, relation, and target.\n"
        "        Cite those finding ids in findings on graph writes.",
    )
    out = out.replace("thoughts and quote are required.", "thoughts and findings are required.")
    out = out.replace(
        "until every quote, edge, and formula check passes.",
        "until every finding, edge, and formula check passes.",
    )
    out = out.replace(
        "Call get_sections for the body and quote to cite.",
        "Pass the section id to ask_sections.",
    )
    out = out.replace(
        "Call get_sections\n        for the body and quote to cite.",
        "Pass the section id to ask_sections.",
    )
    out = out.replace(
        "Other available_versions can be opened with list_versions / get_sections\n"
        "        (comparison, or when an operator prompt asks).",
        "Other available_versions can be listed with list_versions / list_sections. "
        "Pass a section id to ask_sections.",
    )
    out = out.replace(
        "Open an edition with get_sections(file=..., sections='2', version='V1').",
        "List an edition with list_sections(file=..., version='V1') and pass a section id to ask_sections.",
    )
    return out

_MODIFY_CITE = f"""\
thoughts: how this write used the cited sections. Required.
quote: {_SPAN} Required when this write cites a section. Omit to keep the quotes already stored.
sources: optional. Omit to keep the current sources and add span section ids. A list adds to the current sources too; modify never removes a citation. To change a wrong criterion, use refine_criterion; to delete a wrong literature node, use delete_node."""

DEFINE_ECG = f"""\
Define derived ECG nodes. A connected subtree is propose_tree. This call changes nodes of this one type. A formula combines ECG nodes. Pass nodes, a list of objects or one object. Items run in order, so a later formula may name an earlier node in this call. A failed item does not undo earlier successes.

Call describe_ecg_features before a formula that names a lead. Use define_ecg_script when the value needs the waveform or fiducials.

Each object:
node_name: unique snake_case id used in later formulas. Required.
Name: unique canvas title, for example "Inferior ST". Required.
datatype: float, int, str, or bool. Required.
formula: expression over ECG node ids only. Required. derived_from edges are added from those ids.
description: short human comment. Required.
{_CITE}
"""

_DEFINE_ECG_SCRIPT_SENTENCE = " Use define_ecg_script when the value needs the waveform or fiducials."


def define_ecg_description() -> str:
    """On text is ``DEFINE_ECG``. Off drops the sentence that names the script tool."""
    from symptom_detection.ecg_script_sandbox import scripts_enabled

    if scripts_enabled():
        return DEFINE_ECG
    return DEFINE_ECG.replace(_DEFINE_ECG_SCRIPT_SENTENCE, "")


def define_patient_description(datatypes: Sequence[str] | None = None) -> str:
    listed = patient_datatypes_phrase(datatypes or PATIENT_DATATYPES_V5)
    extra = ""
    if datatypes and "enum" in datatypes:
        extra = (
            "allowed_values: non-empty list of distinct short strings. "
            "Required when datatype is enum; omit otherwise.\n"
        )
    return f"""\
Define Patient nodes. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Items run in order. A failed item does not undo earlier successes.

A leaf binds one subject field: node_name is the JSON key (age), datatype is {listed}, and formula is empty. A parent combines other Patient nodes in formula (age >= 65 and sex == "F") and leaves subject_key empty. derived_from edges are added from each Patient name in the formula.

Each object:
node_name: unique snake_case id. On a leaf this is the subject key. Required.
Name: unique canvas title, for example "Age" or "Older Female". Required.
datatype: {listed}. Required.
description: short human comment. Required.
formula: expression over Patient node ids. Empty on a leaf.
subject_key: subject JSON key. Empty on a parent; a leaf defaults to node_name.
{extra}{_CITE}
"""


DEFINE_PATIENT = define_patient_description()

DEFINE_DIAGNOSIS = f"""\
Define Diagnosis nodes. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Items run in order. A failed item does not undo earlier successes.

A Diagnosis is the named condition a Rule may results_in. The viewer shows one row per Diagnosis. The reasoning agent reviews every Diagnosis, fired or not.

Each object:
node_name: unique snake_case id. Required.
Name: unique canvas title in book-title capitals, for example "RCA Occlusion". Required.
description: short human comment. Required.
{_CITE}
"""

DEFINE_RULE = f"""\
Define Rules. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Items run in order, so a later formula may name an earlier rule. A failed item does not undo earlier successes.

A formula mixes ECG parents, Patient parents, other Rules, and Diagnosis nodes. A Diagnosis id is a boolean input: true when that diagnosis is true. Build those parents first. A rule may still name several ECG nodes. triggers edges are added from formula names. diagnosis, when set, adds results_in to that Diagnosis, which must already exist. A formula that would make a diagnosis depend on itself, directly or through a chain, is rejected and the graph is left unchanged.

Each object:
node_name: unique snake_case id. Required.
Name: unique canvas title, for example "Rule Inferior ST and Older Female". Required.
formula: boolean or numeric expression. Required.
description: short human comment. Required.
diagnosis: Diagnosis node id this rule results_in. Optional. Empty means no diagnosis edge.
{_CITE}
"""

DEFINE_QUALIFIER = f"""\
Define Qualifiers. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Items run in order. A failed item does not undo earlier successes.

A Qualifier is prose for the reasoning agent. It is not scored. targets, effect, and condition say what it changes and when it applies. Code infers activation from condition (triggered for boolean, text for text). Add a Qualifier only when the information cannot be a formula; when another section restates an existing Rule, use add_citation on that Rule instead.

Example: {{"node_id": "Q_Paced_STT", "type": "Qualifier", "Name": "Paced rhythm limits ST-T reading", "text": "With a paced rhythm, ST-T findings cannot be read reliably.", "targets": ["Anterior_STEMI", "ST_Elevation_Rule"], "effect": {{"kind": "disable_dx", "how": "ST-T criteria are unreliable in paced beats; leave ST-T diagnoses undetermined on those beats."}}, "condition": {{"type": "boolean", "trigger": ["Paced_Rhythm_Rule"]}}, "findings": ["f31"]}}

Example: {{"node_id": "Q_Low_Voltage_Habitus", "type": "Qualifier", "Name": "Low voltage from habitus or effusion", "text": "Low voltage may reflect body habitus or pericardial effusion.", "targets": ["Low_QRS_Voltage"], "effect": {{"kind": "interpret", "how": "Mention body habitus or pericardial effusion as a possible cause."}}, "condition": {{"type": "text", "text": "Patient context mentions obesity, emphysema or pericardial effusion."}}, "findings": ["f40"]}}

Each object:
node_name: unique snake_case id. Required.
Name: unique canvas title. Required.
text: the prose the reasoning agent reads. Required.
targets: node ids this Qualifier affects (ECG feature, Rule, or Diagnosis). Code writes qualifies edges from this list. Optional when outgoing qualifies edges are present; code fills targets from those edges.
effect: {{kind, how}}. kind is adjust_input, override_result, enable_dx, disable_dx, or interpret. how is one prose line for the reasoning worker; code does not apply it. Required.
condition: {{type: "boolean", trigger: [node ids]}} when graph state switches it on (ECG feature, Patient node, Rule result, Diagnosis status, or a parent Qualifier with a text condition), or {{type: "text", text: prose}} when the condition needs judgement or patient-context documents. Required. Code infers activation.
description: shorter human comment. Optional.
{_CITE}
"""

LINK_QUALIFIER = f"""\
Attach a Qualifier to the node its prose is about. Pass links, a list of objects or one object. Adds from -qualifies-> to.

Code also fills targets from this qualifies edge. to may be an ECG, Patient, Rule, Diagnosis, or Qualifier node.

Each object:
from: Qualifier node id. Required.
to: node id the prose is about. Required.
{_CITE}
"""

TRIGGER_QUALIFIER = f"""\
Show a Qualifier only after a graph-state condition. Pass links, a list of objects or one object. Adds from -triggers-> to.

from is an ECG feature, Patient node, Rule, Diagnosis, or a Qualifier with a text condition. to is a Qualifier whose condition is boolean. Prefer condition.trigger on propose_tree; this call adds one edge on a node that already exists.

Each object:
from: ECG, Patient, Rule, Diagnosis, or text-condition Qualifier id. Required.
to: the boolean-condition Qualifier id. Required.
{_CITE}
"""

ADD_EDGE = f"""\
Add or update an edge the define tools did not add. Pass edges, a list of objects or one object.

propose_tree already adds formula edges from formulas. Prefer link_qualifier and trigger_qualifier for those two relationships. A triggers or results_in edge that would make a diagnosis depend on itself is rejected. subtype_of is not a dependency.

Each object:
from: source node id. Required.
to: target node id. Required.
relationship: derived_from, triggers, results_in, qualifies, or subtype_of. Required.
subtype_of runs from a more specific Diagnosis to a broader Diagnosis.
{_CITE}
"""

MODIFY_ECG = f"""\
Edit derived ECG nodes. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Empty formula, description, Name, and datatype keep the current value. A builtin ECG node cannot be edited.

Each object:
node_name: existing derived ECG id. Required.
formula: new expression over ECG node ids, or empty to keep.
description: new comment, or empty to keep.
Name: new canvas title, or empty to keep.
datatype: float, int, str, or bool, or empty to keep.
{_MODIFY_CITE}
"""

def modify_patient_description(datatypes: Sequence[str] | None = None) -> str:
    listed = patient_datatypes_phrase(datatypes or PATIENT_DATATYPES_V5)
    extra = ""
    if datatypes and "enum" in datatypes:
        extra = (
            "allowed_values: non-empty list of distinct short strings when datatype is enum, "
            "or empty to keep. Omit for bool and number.\n"
        )
    return f"""\
Edit Patient nodes. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Empty fields keep the current value.

Each object:
node_name: existing Patient id. Required.
formula: new expression over Patient node ids, or empty to keep. Setting a formula makes this a parent.
description: new comment, or empty to keep.
Name: new canvas title, or empty to keep.
datatype: {listed}, or empty to keep.
subject_key: subject JSON key, or empty to keep. Leave empty on a parent.
{extra}{_MODIFY_CITE}
"""


MODIFY_PATIENT = modify_patient_description()

MODIFY_RULE = f"""\
Edit Rules. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Empty fields keep the current value. A new formula rebuilds triggers edges and may name a Diagnosis as a boolean input. diagnosis replaces the results_in edge. A loop, where a diagnosis would depend on itself, is rejected and the graph is left unchanged.

Each object:
node_name: existing Rule id. Required.
formula: new expression, or empty to keep.
description: new comment, or empty to keep.
Name: new canvas title, or empty to keep.
diagnosis: Diagnosis id this rule results_in, or empty to keep the current one.
{_MODIFY_CITE}
"""

MODIFY_DIAGNOSIS = f"""\
Edit Diagnoses. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Empty fields keep the current value.

Each object:
node_name: existing Diagnosis id. Required.
description: new comment, or empty to keep.
Name: new canvas title, or empty to keep.
{_MODIFY_CITE}
"""

MODIFY_QUALIFIER = f"""\
Edit Qualifiers. A connected subtree is propose_tree. This call changes nodes of this one type. Pass nodes, a list of objects or one object. Empty text, description, Name, targets, effect, and condition keep the current value.

Code infers activation from condition. A boolean condition writes triggers edges from condition.trigger. targets writes qualifies edges.

Each object:
node_name: existing Qualifier id. Required.
text: new prose, or empty to keep.
targets: node ids this Qualifier affects, or empty to keep.
effect: {{kind, how}}, or empty to keep. kind is adjust_input, override_result, enable_dx, disable_dx, or interpret.
condition: boolean {{type, trigger}} or text {{type, text}}, or empty to keep.
description: new shorter comment, or empty to keep.
Name: new canvas title, or empty to keep.
{_MODIFY_CITE}
"""

PROPOSE_TREE = f"""\
Patch the lead's one draft, then try to commit it. Pass nodes (one object or a list). Each object needs action add or modify. add is a node that is not on the graph and not already in the draft. modify edits a node on the graph or a node that is only in the draft. A mismatch names the field and the closest ids.

Nothing is written until every finding, edge, and formula check passes. A failure keeps the draft and lists the problems. Duplicate node_id entries merge: list fields combine, equal scalars stay, a real conflict names the field. The next propose_tree call patches the same draft. view_draft shows it; remove_from_draft and discard_draft edit or clear it.

thoughts: once per call (how this write used the cited sections). Required unless every node sets thoughts. A node may override.

Each node object also needs node_id and, on add, findings (list of finding ids from ask_sections) on that node, not on the call. On add: type, Name, and the required fields for that type (formula on ECG/Rule, text, effect and condition on Qualifier, and so on). On modify: send only fields to change. incoming, outgoing, remove_edges are optional edge lists. Formula children come from the formula; Qualifiers are not formula children. Findings cited in the draft stay pending until the draft commits.
"""

VIEW_DRAFT = """\
Show every draft node with its fields, edges, and findings, plus the open problems. No arguments.
"""

REMOVE_FROM_DRAFT = """\
Remove node ids from the draft, then try to commit what remains. node_ids: one id or a list.
"""

DISCARD_DRAFT = """\
Clear the draft without writing the graph. No arguments.
"""

SHOW_SUBTREE = """\
Print one node and its children. Children are the nodes with an edge into it, walked recursively: a formula's inputs, the Rules that results_in a Diagnosis, and the Qualifiers that qualify a node. A Qualifier is shown even when the formula does not name it. A cycle is printed once.

node_id: snake_case id. Required.
"""

MERGE_NODES = f"""\
Merge two same-type literature nodes into one. Builtins cannot be merged. When the graph changes, this writes a merged history entry and keeps every quote. A failed merge writes nothing to history.

node_ids: two node ids [a, b]. Required.
new_node_id: unique snake_case id of the merged node. Required.
Name: canvas title of the merged node. Empty keeps or derives a title.
new_description: human comment for the merged node. Required.
{_CITE}
quote may instead be a list of span references from quote(section_id, start, end). Pass each object unchanged.
"""

RESOLVE_CONFLICT = """\
Resolve a disagreement between sources on one existing node. Writes a source_conflict_resolved history entry only when the node changes. A rejected outcome writes nothing.

node_id: snake_case id. Required.
quotes: at least two span references from quote(section_id, start, end). Each object includes text, source_id, source_version, section_id, section, start, end, and span_kind. Pass them unchanged. Required.
outcome: {"kind": "one_kept", "criterion", "quote_index"} keeps one criterion. {"kind": "several_kept", "kept": [{"criterion", "conditions", "quote_index"}, ...]} keeps several criteria only when every criterion is the same formula and the conditions differ. Different thresholds or formulas are rejected: split them into separate rules with split_node. Do not merge different formulas into one formula. {"kind": "rejected"} writes nothing. Required.
reason: why this outcome was chosen. Required. Stored on the history entry, not copied onto the node.
field: description, formula, or text. Optional. Defaults by node type. When field is formula, the shared formula is stored unchanged and the conditions are written on the description.
"""

SPLIT_NODE = """\
Split one node into at least two new nodes. The original node stays. Each new node is linked back to it: ECG and Patient use derived_from, Rule uses triggers, Qualifier uses qualifies, and Diagnosis uses subtype_of. The new Diagnosis is the more specific one. Writes a split history entry only when the new nodes are created.

node_id: snake_case id of the original. Required.
parts: at least two objects. Each object:
node_id: new snake_case id. Required.
Name: canvas title. Required.
criterion: value of the chosen field. Required.
conditions: optional. Appended to a description or text as "criterion when conditions".
field: description, formula, or text for that part. Optional.
quote: one span reference from quote(section_id, start, end), or a list of them. Required.
field: default field for parts that omit one. Optional.
"""

ADD_CITATION = """\
Cite another section on a node without changing its criterion. Writes a citation_added history entry only when the section is new.

Example: add_citation {{"node_id": "STE_Men_Over40", "quote": ["f12"]}}

node_id: snake_case id. Required.
quote: one span reference from quote(section_id, start, end), or a list of them. Required.
"""

REFINE_CRITERION = f"""\
Replace one criterion field. old is optional; code reads the current value. {_CITE_FINDINGS.strip()}
"""

SUPERSEDE_EDITION = """\
Move a quote from one source version to another. Writes an edition_superseded history entry only when the citation changes.

node_id: snake_case id. Required.
old_quote: a span reference from quote(section_id, start, end) for the citation to leave. Required.
new_quote: a span reference from quote(section_id, start, end) for the citation to keep. Required.
wording: unchanged when the quote text is the same, reworded when it is not. Required.
"""

APPLY_GLOBAL_RULE = f"""\
Apply a proposed global rule to one node. old is optional; code reads the current value. {_CITE_FINDINGS.strip()}
"""

LINK_CROSS_REFERENCE = """\
Add an edge because one section refers to another. Writes an edge_from_cross_reference history entry only when the edge is added or its relationship changes.

from: edge start. Required.
to: edge end. Required.
relationship: derived_from, triggers, results_in, qualifies, or subtype_of. Required.
subtype_of runs from a more specific Diagnosis to a broader Diagnosis.
from_section: a span reference from quote(section_id, start, end) for the referring section. Required.
to_section: a span reference from quote(section_id, start, end) for the referred section. Required.
"""

READ_HISTORY = """\
Read history for one node or one edge. Returns typed entries. Set include_operations to return low-level operations instead. The reasoning agent does not have this tool.

node_id: a node id, or the start of an edge. Required.
edge_to: when set, the end node of the edge node_id -> edge_to. Optional.
include_operations: false by default. True, "operations", "yes", or "1" returns operations and omits entries.
"""

DELETE_NODE = """\
Delete literature nodes. Pass a list of names, or one name. A builtin name is an error line; other names in the call still delete. A deleted node is a low-level history operation, not a typed entry.

node_ids: one snake_case id, or a list.
"""

AUDIT_HINTS = (
    "List hint-only notes, one page of 100 at a time. Hints never block save_graph. "
    "Hints are ordered most actionable first: no_quote_spans, then criteria_windows. `total`, `by_check` "
    "and `remaining_by_check` count the whole list, so you can see what later pages hold. "
    "Call audit_hints with offset=next_offset for the next page; later pages are never dropped "
    "and can be read at any time."
)

READ_TOOL_ARGS = (
    "Return the full arguments of an earlier tool call, exactly as you sent them. Use it when a "
    "call in your history shows `arguments cut from N characters`: pass that call's id. A call "
    "whose arguments are still in your context is refused, because you can read them there."
)

# Shorter lead-facing text for V5 only (see data/graph_building/agents/V5/run.py).
V5_COMPACT_DESCRIPTIONS: dict[str, str] = {
    "ask_sections": (
        "Dispatch section workers. requests[].section_id required; questions, node_ids, "
        "context_sections, context_findings optional. Phrase the question as a question; "
        "pass extra context as ids. Example: {\"section_id\": \"V1/18\", \"questions\": "
        "[\"What criterion does this section state?\"], \"context_sections\": [\"V1/19\"], "
        "\"context_findings\": [\"worker-012/f3\"]}. Returns finding ids, statements, "
        "relation, target, and existing nodes that already cover a finding. Cite ids "
        "in findings on writes."
    ),
    "decide_finding": "Mark a finding rejected or related. rejected needs a reason. created/merged_into come from writes that cite findings.",
    "read_findings": "Reload findings by section_id or id list when they left context. Existing nodes that already cover a finding are listed for undecided findings; for a decided finding, call query_node_names to get candidate nodes. A finding whose full text is still in this conversation comes back as a pointer row {id, pointer} naming the turn, plus only the fields that changed since; read that turn for the rest.",
    "read_ledger": "Counts per source file. Pass section_id for one entry.",
    "finish_sections": "Close sections. node_ids and digest derived per section.",
    "fail_sections": "Fail sections; undecided findings auto-reject per section; result lists rejected ids.",
    "record_conflict": "Record a conflict. summary is one line; node_id is the graph node it concerns, when there is one.",
    "write_handoff": "Plan, next_step, open_leanings before context reset.",
    "define_ecg_script": (
        "Leaf ECG script (compute(ecg)); read ecg_scripts skill. findings required unless sources are builtin only."
    ),
    "revise_ecg_script": "Replace script code on a script leaf. findings required.",
    "describe_ecg_features": "List computed ECG feature nodes before writing a lead formula.",
    "feedback": "Once per run: capabilities, repeatability, context (stored in run history).",
    "resolve_conflict": "Resolve a source disagreement on one node. findings: two or more ids. outcome and reason required.",
    "merge_nodes": "Merge two same-type nodes. findings cite the merge.",
    "split_node": "Split one node into parts. findings on the call and/or each part.",
    "add_citation": "Add a citation without changing the criterion. findings required.",
    "supersede_edition": "Move a citation to a newer edition. findings for the new quote; code picks old.",
    "link_cross_reference": "Edge from cross-reference. findings: referring id then referred id.",
    "record_global_rule": "Propose a corpus-wide rule. findings required.",
    "link_qualifier": "Qualifier qualifies a host. findings per link.",
    "trigger_qualifier": "ECG/Patient/Rule/Diagnosis or text-condition Qualifier triggers a boolean Qualifier. findings per link.",
    "add_or_update_edge": "Add or replace one edge. findings per edge.",
    "list_files": "Literature files in the corpus.",
    "list_versions": "Stored editions for a file.",
    "list_sections": "Section ids, titles, heading path, neighbours, and table/box/figure for a file/edition.",
    "find_sections_about": "Search by topic. Returns ids; pass id to ask_sections.",
    "find_sections_mentioning": "Search by name/term. Returns ids; pass id to ask_sections.",
    "find_exact_text": "Verbatim phrase search. Returns ids; pass id to ask_sections.",
}


def apply_v5_compact_tool_descriptions(tools: list[Any]) -> None:
    """Shrink repeated V5 lead tool schema text without changing V2–V4 mounts."""
    for item in tools:
        name = str(getattr(item, "name", "") or "")
        short = V5_COMPACT_DESCRIPTIONS.get(name)
        if short:
            item.description = short
            continue
        description = str(getattr(item, "description", "") or "")
        if description:
            item.description = rewrite_cite_description(description)
