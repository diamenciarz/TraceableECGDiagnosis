"""V5/V6 lead and worker tool contracts: typed JSON schemas plus one example each.

LangChain's subset-model step drops Pydantic aliases, so ``from`` cannot appear
as a function parameter. These contracts are JSON-schema dicts assigned as
``args_schema``; invoke then passes the payload through unchanged.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agent_harness.tool_contracts import (
    ToolContract,
    ToolContractSpec,
    ToolOverride,
    schema_argument_names as schema_argument_names,
    tool_json_schema as tool_json_schema,
    unknown_argument_error as _kernel_unknown_argument_error,
)
from kb.qualifier_fields import EFFECT_KINDS
from graph_building.tool_descriptions import READ_TOOL_ARGS, rewrite_cite_description
from kb.patient_datatypes import patient_datatypes_for, patient_datatypes_phrase

RELATIONSHIPS = (
    "derived_from",
    "triggers",
    "results_in",
    "qualifies",
    "subtype_of",
)
ECG_DATATYPES = ("float", "int", "str", "bool")
PATIENT_DATATYPES = patient_datatypes_for("V5")
NODE_TYPES = ("ECG", "Patient", "Rule", "Diagnosis", "Qualifier")
ACTIVATIONS = ("always", "triggered")
FEATURE_GLOBAL_FAMILIES = (
    "heart_rate",
    "hr_min",
    "hr_max",
    "PR_interval",
    "RR_interval",
    "QRS_duration",
    "QT_interval",
    "JT_interval",
    "QTc_Bazett",
    "QTc_Fridericia",
)
FEATURE_LEAD_FAMILIES = (
    "ST_deviation_J_point",
    "ST_deviation_60ms",
    "ST_deviation_80ms",
    "P_amplitude",
    "R_amplitude",
    "S_amplitude",
    "T_amplitude",
)
FEATURE_FAMILIES = (*FEATURE_GLOBAL_FAMILIES, *FEATURE_LEAD_FAMILIES)
DECISIONS = (
    "created",
    "merged_into",
    "conflict_resolved",
    "related",
    "rejected",
)
RELATIONS = ("adds_to", "conflicts_with", "related_to")
TASK_STATUSES = ("open", "in_progress", "done", "cancelled")
FEATURE_SCOPES = ("beat", "recording")
RULE_SCOPES = ("source", "corpus")
MEMORY_MODES = ("add", "set")
WORDING = ("unchanged", "reworded")
OUTCOME_KINDS = ("one_kept", "several_kept", "rejected")
CRITERION_FIELDS = ("description", "formula", "text")
SEARCH_MATCHES = ("topic", "term", "exact")
SCRIPT_ACTIONS = ("add", "modify")

_EXAMPLE_RE = re.compile(r"Example:\s*(\{.*\})\s*$", re.DOTALL)


def _example(payload: dict[str, Any]) -> str:
    return "Example: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _obj(
    properties: dict[str, Any],
    required: list[str] | None = None,
    *,
    additional_properties: bool | dict[str, Any] = False,
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": additional_properties,
    }
    if required:
        schema["required"] = required
    return schema


def _enum(
    values: tuple[str, ...] | list[str],
    description: str = "",
    default: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "string", "enum": list(values)}
    if description:
        out["description"] = description
    if default is not None:
        out["default"] = default
    return out


def _str(description: str = "", default: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "string"}
    if description:
        out["description"] = description
    if default is not None:
        out["default"] = default
    return out


def _str_item(description: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {"type": "string"}
    if description:
        out["description"] = description
    return out


def _array(
    items: dict[str, Any],
    description: str = "",
    *,
    min_items: int | None = None,
    max_items: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "array", "items": items}
    if description:
        out["description"] = description
    if min_items is not None:
        out["minItems"] = min_items
    if max_items is not None:
        out["maxItems"] = max_items
    return out


def _str_list(description: str = "", item_description: str = "") -> dict[str, Any]:
    return _array(_str_item(item_description), description)


def _one_or_list(item: dict[str, Any], description: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {
        "anyOf": [item, _array(item, min_items=1)],
    }
    if description:
        out["description"] = description
    return out


def _one_or_str_list(description: str = "", item_description: str = "") -> dict[str, Any]:
    item = _str_item(item_description)
    out: dict[str, Any] = {
        "anyOf": [item, _array(item, min_items=1)],
    }
    if description:
        out["description"] = description
    return out


def _int(description: str = "", default: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "integer"}
    if description:
        out["description"] = description
    if default is not None:
        out["default"] = default
    return out


def _bool(description: str = "", default: bool | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "boolean"}
    if description:
        out["description"] = description
    if default is not None:
        out["default"] = default
    return out


_EMPTY = _obj({})
_FINDINGS = _str_list(
    "Finding ids from ask_sections. Code expands them to stored quote spans.",
    "A finding id such as worker-001/f1.",
)
_REL = _enum(
    RELATIONSHIPS,
    "derived_from: formula parent of an ECG, Patient, or Rule. "
    "triggers: graph state that fires this node. "
    "results_in: a Rule produces a Diagnosis. "
    "qualifies: a Qualifier comments on this host. "
    "subtype_of: a more specific Diagnosis of the same condition.",
)
PATIENT_INPUT_RULE = (
    "Clinical-context inputs are Patient nodes, one leaf per key with datatype bool, number, or enum: "
    "troponin values and kinetics, symptom timing, procedure context, prior history, symptoms, vitals. "
    "A criterion the ECG cannot compute is still a Patient node; \"not computable from the ECG\" is "
    "not a reason to leave a source criterion out."
)
_CRITERION_FIELD = _enum(
    CRITERION_FIELDS,
    "description: human comment. formula: computable expression. "
    "text: Qualifier prose. When the tool allows omitting field, the default is "
    "formula for ECG/Patient/Rule, text for Qualifier, description for Diagnosis.",
)
_NODE_ACTION = _enum(
    ("add", "modify"),
    "add: a node that is not on the graph and not already in the draft. "
    "modify: a node on the graph or only in the draft.",
)
_NODE_TYPE = _enum(
    NODE_TYPES,
    "ECG: tracing formula or script. Patient: subject leaf or formula. "
    "Rule: formula that mixes parents. Diagnosis: named condition. "
    "Qualifier: cited prose for the reasoning agent. Required on add.",
)
_EFFECT = _obj(
    {
        "kind": _enum(
            EFFECT_KINDS,
            "adjust_input: change how an ECG or Patient input is read. "
            "override_result: change a Rule result. "
            "enable_dx: allow a diagnosis the engine did not fire. "
            "disable_dx: leave a diagnosis undetermined. "
            "interpret: mention a cause or reading without changing scored truth.",
        ),
        "how": _str("One prose line the reasoning worker reads. Code does not apply it."),
    },
    ["kind", "how"],
)
_EFFECT["description"] = (
    "What this Qualifier changes. kind plus one prose line. Code does not apply the effect."
)
_CONDITION = {
    "anyOf": [
        _obj(
            {
                "type": _enum(("boolean",), "Graph state switches this Qualifier on."),
                "trigger": _str_list(
                    "Node ids that trigger this Qualifier.",
                    "An ECG, Patient, Rule, Diagnosis, or text-condition Qualifier id.",
                ),
            },
            ["type", "trigger"],
        ),
        _obj(
            {
                "type": _enum(("text",), "Needs judgement or patient-context documents."),
                "text": _str("Prose condition the reasoning agent judges."),
            },
            ["type", "text"],
        ),
    ],
    "description": (
        "boolean: trigger from ECG, Patient, Rule, Diagnosis, or a text-condition Qualifier. "
        "text: prose that needs judgement. Code infers activation from this field."
    ),
}
def _datatype_schema(patient_datatypes: tuple[str, ...]) -> dict[str, Any]:
    listed = patient_datatypes_phrase(patient_datatypes)
    return {
        "anyOf": [
            _enum(ECG_DATATYPES, "ECG nodes: float, int, str, or bool."),
            _enum(
                patient_datatypes,
                f"Patient nodes: {listed}. float and int are accepted as number.",
            ),
        ],
        "description": (
            f"ECG: float, int, str, or bool. Patient: {listed}. "
            "Patient also accepts float and int as number."
        ),
    }


def _tree_node_schema(patient_datatypes: tuple[str, ...]) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "node_id": _str("Snake_case graph id."),
        "action": _NODE_ACTION,
        "type": _NODE_TYPE,
        "Name": _str("Canvas title. Unique. Diagnosis names use book-title capitals."),
        "description": _str("Short human comment. Required on ECG, Patient, Rule, Diagnosis add."),
        "datatype": _datatype_schema(patient_datatypes),
        "formula": _str("ECG/Rule required on add. Patient optional. Names other graph ids."),
        "subject_key": _str("Patient leaf JSON key. Defaults to node_id when omitted."),
        "text": _str("Qualifier prose. Required on Qualifier add."),
        "targets": _str_list(
            "Node ids this Qualifier affects (ECG feature, Rule, or Diagnosis). Code writes qualifies edges from this list.",
            "A host node id.",
        ),
        "effect": _EFFECT,
        "condition": _CONDITION,
        "incoming": _array(_INCOMING, "Edges into this node. Each item is {from, relationship}."),
        "outgoing": _array(_OUTGOING, "Edges out of this node. Each item is {to, relationship}."),
        "remove_edges": _array(
            _REMOVE,
            "Existing edges to drop. Each item is {from, to, relationship}.",
        ),
        "thoughts": _str("Override the call-level thoughts for this node."),
        "findings": _FINDINGS,
    }
    if "enum" in patient_datatypes:
        properties["allowed_values"] = _array(
            _str("One allowed value for an enum Patient node."),
            "Closed list of distinct short strings. Required when datatype is enum; omit for bool and number.",
            min_items=1,
        )
    return _obj(properties, ["node_id", "action"])


_DATATYPE = _datatype_schema(PATIENT_DATATYPES)
_OUTCOME_KIND = _enum(
    OUTCOME_KINDS,
    "one_kept: keep one wording of the criterion. "
    "several_kept: keep the same formula with different conditions. "
    "rejected: drop the disputed claim.",
)

_INCOMING = _obj(
    {
        "from": _str("Start node id. The source of this incoming edge."),
        "relationship": _REL,
    },
    ["from", "relationship"],
)
_OUTGOING = _obj(
    {
        "to": _str("End node id. The destination of this outgoing edge."),
        "relationship": _REL,
    },
    ["to", "relationship"],
)
_REMOVE = _obj(
    {
        "from": _str("Start node id of the edge to drop."),
        "to": _str("End node id of the edge to drop."),
        "relationship": _REL,
    },
    ["from", "to", "relationship"],
)

_TREE_NODE = _tree_node_schema(PATIENT_DATATYPES)

_LINK = _obj(
    {
        "from": _str("Start node id."),
        "to": _str("End node id."),
        "thoughts": _str("How this write used the cited sections."),
        "findings": _FINDINGS,
    },
    ["from", "to", "thoughts", "findings"],
)

_EDGE = _obj(
    {
        "from": _str("Start node id."),
        "to": _str("End node id."),
        "relationship": _REL,
        "thoughts": _str("How this write used the cited sections."),
        "findings": _FINDINGS,
    },
    ["from", "to", "relationship", "thoughts", "findings"],
)

_SPLIT_PART = _obj(
    {
        "node_id": _str("New snake_case id."),
        "Name": _str("Canvas title of this new node."),
        "criterion": _str("Value written into the chosen field (formula, description, or text)."),
        "conditions": _str("Optional. Appended as 'criterion when conditions' for formula splits."),
        "field": _CRITERION_FIELD,
        "findings": _FINDINGS,
    },
    ["node_id", "Name", "criterion"],
)

_ASK_QUESTION = {
    "anyOf": [
        _str("The question to ask about this section. Phrase it as a question; do not state findings or values."),
        _obj(
            {
                "question": _str(
                    "What to ask about this section. Phrase it as a question; pass findings as context_findings ids."
                ),
                "node_ids": _str_list(
                    "Graph ids named for this question; code fills Name, formula, description.",
                    "A graph node id already on the graph or in the draft.",
                ),
            },
            ["question"],
        ),
    ],
    "description": (
        "A question string, or an object with question and optional node_ids. Extra context is ids on the request."
    ),
}

_ASK_REQUEST = _obj(
    {
        "section_id": _str("Citation id from list_sections or find_sections, file/version/index."),
        "questions": _array(
            _ASK_QUESTION,
            "Questions for this section. Omit on a first visit to use the default question.",
        ),
        "reason": _str("Required when re-asking a done section. Why it is being opened again."),
        "context_sections": _str_list(
            "Other section ids to attach as read-only context. The lead chooses; code attaches none automatically.",
            "A section id from list_sections, such as V1/19.",
        ),
        "context_findings": _str_list(
            "Other workers' finding ids to attach as read-only context.",
            "A finding id such as worker-012/f3.",
        ),
    },
    ["section_id"],
)

_KEPT_CRITERION = _obj(
    {
        "criterion": _str("The formula, description, or text to keep."),
        "conditions": _str("Optional extra conditions on that criterion."),
        "quote_index": _int("0-based index into the cited findings/quotes for this kept wording."),
    }
)

_CONFLICT_OUTCOME = {
    "anyOf": [
        _OUTCOME_KIND,
        _obj(
            {
                "kind": _OUTCOME_KIND,
                "criterion": _str("The kept wording when kind is one_kept."),
                "quote_index": _int(
                    "0-based index into the cited findings/quotes for the kept wording."
                ),
                "kept": _array(
                    _KEPT_CRITERION,
                    "The wordings to keep when kind is several_kept. Each item is {criterion, optional conditions, optional quote_index}.",
                ),
            },
            ["kind"],
        ),
    ],
    "description": (
        "one_kept, several_kept, or rejected — a string, or an object with kind "
        "and the kept wording(s). several_kept is only for the same formula with different conditions."
    ),
}

_ANSWER_VALUE = {
    "anyOf": [
        _bool("True means this question is not_found_here."),
        _str("One finding id, several ids in one string, or not_found_here."),
        _str_list(
            "Finding ids from this worker, or a one-item list of not_found_here.",
            "A finding id returned by submit_finding, or not_found_here.",
        ),
        _obj(
            {
                "not_found_here": _bool(
                    "If true, this question has no finding. Do not also pass finding ids."
                ),
                "answer": _str(
                    "not_found_here, or omit when listing finding ids. "
                    "The key status is accepted as a synonym of answer."
                ),
                "finding_ids": _str_list(
                    "Finding ids for this question. Omit when not_found_here.",
                    "A finding id returned by submit_finding.",
                ),
                "findings": _str_list(
                    "Synonym of finding_ids. The code currently accepts this key.",
                    "A finding id returned by submit_finding.",
                ),
            },
            additional_properties=True,
        ),
    ],
    "description": (
        "Finding ids for that question, or not_found_here. True also means not_found_here. "
        "A map value may be a string, a list, or an object with finding_ids."
    ),
}

PROPOSE_EXAMPLE = {
    "thoughts": (
        "Encodes the cited inferior ST pattern as an ECG parent, a Rule, its "
        "Diagnosis, and the cited localisation caveat."
    ),
    "nodes": [
        {
            "node_id": "inferior_st_elevation",
            "action": "add",
            "type": "ECG",
            "Name": "Inferior ST Elevation",
            "datatype": "bool",
            "formula": (
                "ST_deviation_J_point_lead_II > 1 and "
                "ST_deviation_J_point_lead_III > 1 and "
                "ST_deviation_J_point_lead_aVF > 1"
            ),
            "description": "ST elevation in leads II, III and aVF.",
            "findings": ["worker-001/f1"],
        },
        {
            "node_id": "suspected_rca_inferior_occlusion",
            "action": "add",
            "type": "Diagnosis",
            "Name": "Suspected RCA Occlusion in Inferior MI",
            "description": "Inferior ST elevation with an RCA-pattern ST vector.",
            "findings": ["worker-001/f1"],
        },
        {
            "node_id": "rule_suspected_rca_inferior_occlusion",
            "action": "add",
            "type": "Rule",
            "Name": "Rule Suspected RCA Occlusion in Inferior MI",
            "formula": "inferior_st_elevation",
            "description": "The inferior ECG parent holds.",
            "incoming": [
                {
                    "from": "inferior_st_elevation",
                    "relationship": "triggers",
                }
            ],
            "outgoing": [
                {
                    "to": "suspected_rca_inferior_occlusion",
                    "relationship": "results_in",
                }
            ],
            "findings": ["worker-001/f1"],
        },
        {
            "node_id": "inferior_culprit_caveat",
            "action": "add",
            "type": "Qualifier",
            "Name": "Inferior Culprit Localization Caveat",
            "text": "The limb-lead vector suggests the culprit artery; it does not prove it.",
            "targets": ["suspected_rca_inferior_occlusion"],
            "effect": {
                "kind": "interpret",
                "how": "The limb-lead vector is a localisation hint, not proof of the culprit.",
            },
            "condition": {
                "type": "boolean",
                "trigger": ["rule_suspected_rca_inferior_occlusion"],
            },
            "description": "Localisation caveat for the inferior diagnosis.",
            "findings": ["worker-001/f3"],
        },
    ],
}

PROPOSE_REMOVE_EDGE_EXAMPLE = {
    "thoughts": (
        "The cited section no longer attaches the localisation caveat to this diagnosis."
    ),
    "nodes": [
        {
            "node_id": "inferior_culprit_caveat",
            "action": "modify",
            "remove_edges": [
                {
                    "from": "inferior_culprit_caveat",
                    "to": "suspected_rca_inferior_occlusion",
                    "relationship": "qualifies",
                }
            ],
        }
    ],
}

PROPOSE_RETYPE_EDGE_EXAMPLE = {
    "thoughts": (
        "The rule was linked with qualifies; the relationship is results_in. "
        "Remove the old edge and add it back with the new type."
    ),
    "nodes": [
        {
            "node_id": "rule_suspected_rca_inferior_occlusion",
            "action": "modify",
            "remove_edges": [
                {
                    "from": "rule_suspected_rca_inferior_occlusion",
                    "to": "suspected_rca_inferior_occlusion",
                    "relationship": "qualifies",
                }
            ],
            "outgoing": [
                {
                    "to": "suspected_rca_inferior_occlusion",
                    "relationship": "results_in",
                }
            ],
        }
    ],
}

VIEW_DRAFT_EXAMPLE: dict[str, Any] = {}
REMOVE_FROM_DRAFT_EXAMPLE = {"node_ids": ["stale_draft_node"]}
DISCARD_DRAFT_EXAMPLE: dict[str, Any] = {}


def _desc(text: str, example: dict[str, Any]) -> str:
    return text.strip() + "\n" + _example(example)


def _descs(text: str, *examples: dict[str, Any]) -> str:
    return "\n".join([text.strip(), *(_example(item) for item in examples)])


TOOL_SPECS: dict[str, dict[str, Any]] = {
    "list_files": {
        "schema": _EMPTY,
        "description": _desc(
            "List enabled literature files with current_version, available_versions, and citation_prefix.",
            {},
        ),
    },
    "list_versions": {
        "schema": _obj({"file": _str("Literature file name.")}, ["file"]),
        "description": _desc(
            "List stored editions of one file. current_version is the operator-selected edition.",
            {"file": "Demo_Source"},
        ),
    },
    "list_sections": {
        "schema": _obj(
            {
                "file": _str(
                    "Literature file name. Omit or pass an empty string to list every enabled file. Default empty."
                ),
                "version": _str(
                    "Stored edition such as V1. Requires file. Default is that file's current_version."
                ),
            }
        ),
        "description": _desc(
            "List section ids, titles, heading path, neighbours, and table/box/figure. Pass a section id to ask_sections.",
            {"file": "Demo_Source", "version": "V1"},
        ),
    },
    "find_sections_about": {
        "schema": _obj(
            {
                "query": _str("Topic or idea to search for."),
                "top_k": _int("How many sections to return. Default 3. Maximum 10.", 3),
                "file": _str("Optional literature file name. Omit to search every enabled file."),
                "version": _str("Optional stored edition such as V1. Requires file."),
            },
            ["query"],
        ),
        "description": _desc(
            "Search by topic. Returns section ids; pass an id to ask_sections.",
            {"query": "inferior ST elevation", "top_k": 3},
        ),
    },
    "find_sections_mentioning": {
        "schema": _obj(
            {
                "query": _str("Name or term, including a different spelling."),
                "top_k": _int("How many sections to return. Default 3. Maximum 10.", 3),
                "file": _str("Optional literature file name. Omit to search every enabled file."),
                "version": _str("Optional stored edition such as V1. Requires file."),
            },
            ["query"],
        ),
        "description": _desc(
            "Search by name or term. Returns section ids; pass an id to ask_sections.",
            {"query": "RCA occlusion", "top_k": 3},
        ),
    },
    "find_exact_text": {
        "schema": _obj(
            {
                "query": _str("Verbatim phrase to find in section text."),
                "top_k": _int("How many sections to return. Default 3. Maximum 10.", 3),
                "file": _str("Optional literature file name. Omit to search every enabled file."),
                "version": _str("Optional stored edition such as V1. Requires file."),
            },
            ["query"],
        ),
        "description": _desc(
            "Verbatim phrase search. Returns section ids; pass an id to ask_sections.",
            {"query": "ST elevation in lead III", "top_k": 3},
        ),
    },
    "find_sections": {
        "schema": _obj(
            {
                "query": _str("Topic, term, or verbatim phrase, depending on match."),
                "match": _enum(
                    SEARCH_MATCHES,
                    "topic: a topic or idea (BM25 plus embeddings). "
                    "term: a name that may be spelled differently. "
                    "exact: a verbatim phrase.",
                ),
                "top_k": _int("How many sections to return. Default 3. Maximum 10.", 3),
                "file": _str("Optional literature file name. Omit to search every enabled file."),
                "version": _str("Optional stored edition such as V1. Requires file."),
            },
            ["query", "match"],
        ),
        "description": _descs(
            "Search literature. match topic is for a topic or idea (BM25 plus embeddings). "
            "match term is for a name or term the source may spell differently. "
            "match exact is a verbatim phrase. Returns section ids; pass an id to ask_sections.",
            {"query": "inferior ST elevation", "match": "topic", "top_k": 3},
            {"query": "RCA occlusion", "match": "term", "top_k": 3},
            {"query": "ST elevation in lead III", "match": "exact", "top_k": 3},
        ),
    },
    "propose_tree": {
        "schema": _obj(
            {
                "nodes": _one_or_list(
                    _TREE_NODE,
                    "One node object or a list of them. Each item needs node_id and action; add also needs type and the fields for that type.",
                ),
                "thoughts": _str(
                    "How this write used the cited sections. Required unless every node sets thoughts."
                ),
            },
            ["nodes"],
        ),
        "description": _descs(
            """
Patch this lead's one draft, then try to commit it. This is the write tool for nodes and edges. Every node and edge is checked first; if anything fails, nothing is written, the draft stays, and the reply lists each problem by JSON path.

Each nodes item is one node. action is add or modify. add is a node that is not on the graph and not already in the draft. modify edits a node on the graph or a node that is only in the draft. Duplicate node_id entries merge (lists combine; a real conflict names the field). findings on add nodes: finding ids from ask_sections. thoughts once per call; a node may override. Do not pass findings on the call. Findings cited in the draft stay pending until commit.

Formula variables must be labels (node ids) of nodes already on the graph or of other nodes in the same tree (this call or the draft). Example: a Rule may use inferior_st_elevation when that id is an ECG node in the same nodes list. String literals in comparisons are not variables; e.g. sex == 'F' names only the Patient id sex when sex has datatype string.

Add fields by type:
- ECG: Name, datatype (float|int|str|bool), formula over ECG ids (describe_ecg_features lists them), description.
- Patient: Name, datatype (bool|number|string), description; optional formula over Patient ids.
- Rule: Name, formula over ECG/Patient/Rule/Diagnosis ids, description. A results_in edge is not required while in the draft; finish_sections refuses a Rule that still has none.
- Diagnosis: Name, description.
- Qualifier: Name, text, targets, effect {kind, how}, condition (boolean trigger list or text), description. Code writes qualifies edges from targets and triggers edges from a boolean condition. kind is adjust_input|override_result|enable_dx|disable_dx|interpret.

Edges live on the node that owns them: incoming [{from, relationship}], outgoing [{to, relationship}], remove_edges [{from, to, relationship}]. relationship is derived_from|triggers|results_in|qualifies|subtype_of. Formula edges are added from the formula. To drop one edge, modify the node and pass it in remove_edges. To change an edge's type, remove it and add it back with the new relationship (same ends, new relationship). Deleting a node is delete_node, which stays in view. Dropping a draft entry without writing the graph is remove_from_draft.
""",
            PROPOSE_EXAMPLE,
            PROPOSE_REMOVE_EDGE_EXAMPLE,
            PROPOSE_RETYPE_EDGE_EXAMPLE,
        ),
    },
    "view_draft": {
        "schema": _EMPTY,
        "description": _desc(
            "Show every draft node with its fields, edges, and findings, plus the open problems. No arguments.",
            VIEW_DRAFT_EXAMPLE,
        ),
    },
    "remove_from_draft": {
        "schema": _obj(
            {
                "node_ids": _one_or_str_list(
                    "One draft node id, or a list of them, to drop from the draft.",
                    "A node id currently in the draft.",
                )
            },
            ["node_ids"],
        ),
        "description": _desc(
            "Remove node ids from the draft, then try to commit what remains.",
            REMOVE_FROM_DRAFT_EXAMPLE,
        ),
    },
    "discard_draft": {
        "schema": _EMPTY,
        "description": _desc(
            "Clear the draft without writing the graph. No arguments.",
            DISCARD_DRAFT_EXAMPLE,
        ),
    },
    "link_qualifier": {
        "schema": _obj(
            {
                "links": _one_or_list(
                    _LINK,
                    "One link object or a list of them. Each needs from (Qualifier), to (host), thoughts, and findings.",
                )
            },
            ["links"],
        ),
        "description": _desc(
            "Attach a Qualifier to the node its prose is about. from is the Qualifier; to is the host (ECG, Patient, Rule, Diagnosis, or Qualifier). Adds from -qualifies-> to.",
            {
                "links": [
                    {
                        "from": "inferior_culprit_caveat",
                        "to": "suspected_rca_inferior_occlusion",
                        "thoughts": "The caveat is about this diagnosis.",
                        "findings": ["worker-001/f3"],
                    }
                ]
            },
        ),
    },
    "trigger_qualifier": {
        "schema": _obj(
            {
                "links": _one_or_list(
                    _LINK,
                    "One link object or a list of them. Each needs from (ECG, Patient, Rule, Diagnosis, or text-condition Qualifier), to (boolean Qualifier), thoughts, and findings.",
                )
            },
            ["links"],
        ),
        "description": _desc(
            "Show a boolean Qualifier only after graph state. from is an ECG, Patient, Rule, Diagnosis, or text-condition Qualifier; to is the boolean Qualifier. Adds from -triggers-> to.",
            {
                "links": [
                    {
                        "from": "rule_suspected_rca_inferior_occlusion",
                        "to": "posterior_lead_caveat",
                        "thoughts": "The book states this comment only after the rule fires.",
                        "findings": ["worker-001/f2"],
                    }
                ]
            },
        ),
    },
    "add_or_update_edge": {
        "schema": _obj(
            {
                "edges": _one_or_list(
                    _EDGE,
                    "One edge object or a list of them. Each needs from, to, relationship, thoughts, and findings.",
                )
            },
            ["edges"],
        ),
        "description": _desc(
            "Add or replace one edge. from and to are node ids. relationship is derived_from|triggers|results_in|qualifies|subtype_of. Prefer propose_tree incoming/outgoing when encoding a tree.",
            {
                "edges": [
                    {
                        "from": "rule_suspected_rca_inferior_occlusion",
                        "to": "suspected_rca_inferior_occlusion",
                        "relationship": "results_in",
                        "thoughts": "This rule results in that diagnosis.",
                        "findings": ["worker-001/f1"],
                    }
                ]
            },
        ),
    },
    "delete_node": {
        "schema": _obj(
            {
                "node_ids": _one_or_str_list(
                    "One literature node id, or a list of them, to delete. A builtin id is an error line; other ids in the call still delete.",
                    "A literature node id on the graph.",
                )
            },
            ["node_ids"],
        ),
        "description": _desc(
            "Delete literature nodes. A builtin id is an error line; other ids in the call still delete.",
            {"node_ids": ["stale_pattern"]},
        ),
    },
    "resolve_conflict": {
        "schema": _obj(
            {
                "node_id": _str("Existing node id whose sources disagree."),
                "outcome": _CONFLICT_OUTCOME,
                "reason": _str("Why this outcome was chosen."),
                "field": _CRITERION_FIELD,
                "findings": _str_list(
                    "At least two finding ids, one from each disagreeing source.",
                    "A finding id such as worker-001/f1.",
                ),
            },
            ["node_id", "outcome", "reason", "findings"],
        ),
        "description": _desc(
            "Resolve a disagreement between sources on one existing node. outcome is one_kept, several_kept, or rejected (object or string). several_kept is only for the same formula with different conditions.",
            {
                "node_id": "inferior_st_elevation",
                "outcome": {"kind": "one_kept", "criterion": "ST_deviation_J_point_lead_II > 1", "quote_index": 0},
                "reason": "The later edition restates the same threshold.",
                "field": "formula",
                "findings": ["worker-001/f1", "worker-002/f1"],
            },
        ),
    },
    "split_node": {
        "schema": _obj(
            {
                "node_id": _str("Original node id. It stays on the graph."),
                "parts": _array(
                    _SPLIT_PART,
                    "At least two new nodes. Each part needs node_id, Name, and criterion; optional conditions, field, and findings.",
                    min_items=2,
                ),
                "field": _CRITERION_FIELD,
                "findings": _FINDINGS,
            },
            ["node_id", "parts"],
        ),
        "description": _desc(
            "Split one node into at least two new nodes. The original stays. Each part needs node_id, Name, and criterion. findings on the call and/or each part.",
            {
                "node_id": "rate_band",
                "field": "formula",
                "findings": ["worker-001/f1"],
                "parts": [
                    {
                        "node_id": "rate_low",
                        "Name": "Rate Low",
                        "criterion": "heart_rate > 40",
                    },
                    {
                        "node_id": "rate_high",
                        "Name": "Rate High",
                        "criterion": "heart_rate > 90",
                    },
                ],
            },
        ),
    },
    "add_citation": {
        "schema": _obj(
            {"node_id": _str("Existing node id."), "findings": _FINDINGS},
            ["node_id", "findings"],
        ),
        "description": _desc(
            "Cite another section on a node without changing its criterion.",
            {"node_id": "inferior_st_elevation", "findings": ["worker-002/f1"]},
        ),
    },
    "refine_criterion": {
        "schema": _obj(
            {
                "node_id": _str("Existing node id."),
                "field": _CRITERION_FIELD,
                "new": _str("Replacement value for that field."),
                "old": _str("Optional previous value. Code reads the current value when omitted."),
                "findings": _FINDINGS,
            },
            ["node_id", "field", "new", "findings"],
        ),
        "description": _desc(
            "Replace one criterion field. old is optional; code reads the current value.",
            {
                "node_id": "inferior_st_elevation",
                "field": "formula",
                "new": "ST_deviation_J_point_lead_II > 1",
                "findings": ["worker-001/f1"],
            },
        ),
    },
    "supersede_edition": {
        "schema": _obj(
            {
                "node_id": _str("Existing node id."),
                "wording": _enum(
                    WORDING,
                    "unchanged: the new edition quotes the same wording. "
                    "reworded: the new edition uses different wording for the same criterion.",
                ),
                "findings": _FINDINGS,
            },
            ["node_id", "wording", "findings"],
        ),
        "description": _desc(
            "Move a citation onto a newer source version. findings are for the new quote; code chooses the old citation from the node's stored quotes.",
            {
                "node_id": "inferior_st_elevation",
                "wording": "unchanged",
                "findings": ["worker-002/f1"],
            },
        ),
    },
    "apply_global_rule": {
        "schema": _obj(
            {
                "node_id": _str("Existing node id."),
                "rule_id": _str("Id from list_global_rules, a lowercase slug."),
                "field": _CRITERION_FIELD,
                "new": _str("Replacement value for that field after applying the rule."),
                "old": _str("Optional previous value. Code reads the current value when omitted."),
                "findings": _FINDINGS,
            },
            ["node_id", "rule_id", "field", "new", "findings"],
        ),
        "description": _desc(
            "Apply a recorded global rule to one node. old is optional; code reads the current value.",
            {
                "node_id": "inferior_st_elevation",
                "rule_id": "lead_threshold_mm",
                "field": "formula",
                "new": "ST_deviation_J_point_lead_II > 1",
                "findings": ["worker-001/f1"],
            },
        ),
    },
    "link_cross_reference": {
        "schema": _obj(
            {
                "from": _str("Start node id (the referring node)."),
                "to": _str("End node id (the referred node)."),
                "relationship": _REL,
                "findings": _str_list(
                    "Two finding ids: referring section, then referred section.",
                    "A finding id such as worker-001/f1.",
                ),
            },
            ["from", "to", "relationship", "findings"],
        ),
        "description": _desc(
            "Add an edge because one section refers to another. findings: referring id then referred id.",
            {
                "from": "rule_suspected_rca_inferior_occlusion",
                "to": "suspected_rca_inferior_occlusion",
                "relationship": "results_in",
                "findings": ["worker-001/f1", "worker-001/f2"],
            },
        ),
    },
    "read_history": {
        "schema": _obj(
            {
                "node_id": _str("Node id, or the start of an edge."),
                "edge_to": _str(
                    "When set, read the edge node_id -> edge_to instead of the node. Default empty."
                ),
                "include_operations": {
                    "anyOf": [
                        _bool(
                            "True returns low-level operations and omits typed entries. Default false.",
                            False,
                        ),
                        _str(
                            "Also true when set to operations, yes, true, or 1. "
                            "Other strings are treated as false. Integers are accepted: nonzero is true."
                        ),
                    ],
                    "description": (
                        "False by default. True, operations, yes, true, or 1 returns low-level operations. "
                        "Other values are treated as false. Integers are accepted: nonzero is true."
                    ),
                    "default": False,
                },
            },
            ["node_id"],
        ),
        "description": _desc(
            "Read history for one node or one edge. Returns typed entries. Set include_operations for low-level operations.",
            {"node_id": "inferior_st_elevation"},
        ),
    },
    "get_all_ecg_nodes": {
        "schema": _EMPTY,
        "description": _desc(
            "List every ECG node id. describe_ecg_features is the family view.",
            {},
        ),
    },
    "get_edge_details": {
        "schema": _obj(
            {"from": _str("Start node id."), "to": _str("End node id.")},
            ["from", "to"],
        ),
        "description": _desc(
            "Return one edge's relationship and sources.",
            {"from": "inferior_st_elevation", "to": "rule_suspected_rca_inferior_occlusion"},
        ),
    },
    "get_node_details": {
        "schema": _obj(
            {
                "node_ids": _one_or_str_list(
                    "One node id, or a list of them. A missing id is an error entry.",
                    "A graph node id.",
                )
            },
            ["node_ids"],
        ),
        "description": _desc(
            "Return stored node fields plus predecessors and successors. Each neighbour is {id, relationship, sources} for that edge. A missing id is an error entry.",
            {"node_ids": ["inferior_st_elevation"]},
        ),
    },
    "merge_nodes": {
        "schema": _obj(
            {
                "node_ids": _array(
                    _str_item("A literature node id of the same type as the other."),
                    "The two same-type literature node ids to merge.",
                    min_items=2,
                    max_items=2,
                ),
                "new_node_id": _str("Snake_case id of the merged node."),
                "new_description": _str("Human comment for the merged node."),
                "thoughts": _str("How this write used the cited sections."),
                "Name": _str("Canvas title. Omit or pass empty to keep or derive a title."),
                "findings": _FINDINGS,
            },
            ["node_ids", "new_node_id", "new_description", "thoughts", "findings"],
        ),
        "description": _desc(
            "Merge two same-type literature nodes into one. Builtins cannot be merged.",
            {
                "node_ids": ["rate_low", "rate_high"],
                "new_node_id": "rate_band",
                "Name": "Rate Band",
                "new_description": "Heart rate in the cited band.",
                "thoughts": "The two thresholds describe one band.",
                "findings": ["worker-001/f1"],
            },
        ),
    },
    "query_node_names": {
        "schema": _obj(
            {
                "query": _str("Search text, not necessarily an existing id."),
                "top_k": _int("How many ids to return. Default 3.", 3),
            },
            ["query"],
        ),
        "description": _desc(
            "Closest node ids and canvas Names for a query string.",
            {"query": "inferior ST", "top_k": 3},
        ),
    },
    "define_ecg_script": {
        "schema": _obj(
            {
                "node_id": _str("New snake_case ECG id."),
                "Name": _str("Canvas title."),
                "feature_scope": _enum(
                    FEATURE_SCOPES,
                    "beat: one value per heartbeat id. recording: one value for the whole tracing.",
                ),
                "code": _str("Python source that defines compute(ecg). numpy and math only."),
                "description": _str("Short human comment."),
                "thoughts": _str("How this write used the cited sections."),
                "findings": _FINDINGS,
            },
            ["node_id", "Name", "feature_scope", "code", "description", "thoughts", "findings"],
        ),
        "description": _desc(
            "Leaf ECG script whose compute(ecg) reads the waveform. Read the ecg_scripts skill first. findings required.",
            {
                "node_id": "v1_has_r",
                "Name": "V1 Has R",
                "feature_scope": "beat",
                "code": "def compute(ecg):\n    return ecg.r_peak('V1') is not None\n",
                "description": "R peak present in V1.",
                "thoughts": "The section asks for an R in V1 on each beat.",
                "findings": ["worker-001/f1"],
            },
        ),
    },
    "revise_ecg_script": {
        "schema": _obj(
            {
                "node_id": _str("Existing script leaf id."),
                "Name": _str("Canvas title."),
                "feature_scope": _enum(
                    FEATURE_SCOPES,
                    "beat: one value per heartbeat id. recording: one value for the whole tracing.",
                ),
                "code": _str("Replacement compute(ecg) source. numpy and math only."),
                "description": _str("Short human comment."),
                "thoughts": _str("How this write used the cited sections."),
                "findings": _FINDINGS,
            },
            ["node_id", "Name", "feature_scope", "code", "description", "thoughts", "findings"],
        ),
        "description": _desc(
            "Replace script code on an existing ECG script leaf. A failed revision keeps the previous script. findings required.",
            {
                "node_id": "v1_has_r",
                "Name": "V1 Has R",
                "feature_scope": "beat",
                "code": "def compute(ecg):\n    return bool(ecg.r_peak('V1'))\n",
                "description": "R peak present in V1.",
                "thoughts": "The section restates the same R-in-V1 check.",
                "findings": ["worker-002/f1"],
            },
        ),
    },
    "write_ecg_script": {
        "schema": _obj(
            {
                "action": _enum(
                    SCRIPT_ACTIONS,
                    "add: define a new script leaf. modify: replace code on an existing script leaf.",
                ),
                "node_id": _str("Snake_case ECG id."),
                "Name": _str("Canvas title."),
                "feature_scope": _enum(
                    FEATURE_SCOPES,
                    "beat: one value per heartbeat id. recording: one value for the whole tracing.",
                ),
                "code": _str("Python source that defines compute(ecg). numpy and math only."),
                "description": _str("Short human comment."),
                "thoughts": _str("How this write used the cited sections."),
                "findings": _FINDINGS,
            },
            ["action", "node_id", "Name", "feature_scope", "code", "description", "thoughts", "findings"],
        ),
        "description": _descs(
            "Write an ECG script leaf whose compute(ecg) reads the waveform. action add is a new leaf; action modify replaces code on an existing script leaf. Read the ecg_scripts skill first. Same AST check and example-recording sandbox as before: numpy and math only; a failed add leaves no file and no node; a failed modify keeps the previous script. findings required.",
            {
                "action": "add",
                "node_id": "v1_has_r",
                "Name": "V1 Has R",
                "feature_scope": "beat",
                "code": "def compute(ecg):\n    return ecg.r_peak('V1') is not None\n",
                "description": "R peak present in V1.",
                "thoughts": "The section asks for an R in V1 on each beat.",
                "findings": ["worker-001/f1"],
            },
            {
                "action": "modify",
                "node_id": "v1_has_r",
                "Name": "V1 Has R",
                "feature_scope": "beat",
                "code": "def compute(ecg):\n    return bool(ecg.r_peak('V1'))\n",
                "description": "R peak present in V1.",
                "thoughts": "The section restates the same R-in-V1 check.",
                "findings": ["worker-002/f1"],
            },
        ),
    },
    "record_global_rule": {
        "schema": _obj(
            {
                "rule_id": _str("Lowercase slug, letters digits and underscores, starting with a letter."),
                "statement": _str("One sentence stating the convention."),
                "scope": _enum(
                    RULE_SCOPES,
                    "source: this literature file. corpus: every enabled file in this run.",
                ),
                "applies_to": _str_list(
                    "What the rule applies to, for example feature family names.",
                    "A short label such as ST_deviation_J_point.",
                ),
                "findings": _FINDINGS,
            },
            ["rule_id", "statement", "scope", "applies_to", "findings"],
        ),
        "description": _desc(
            "Record a source-wide or corpus-wide convention, with a citation. A new rule is proposed. An applied rule is left as it is.",
            {
                "rule_id": "lead_threshold_mm",
                "statement": "ST elevation thresholds in this source are in millimetres.",
                "scope": "source",
                "applies_to": ["ST_deviation_J_point"],
                "findings": ["worker-001/f1"],
            },
        ),
    },
    "list_global_rules": {
        "schema": _EMPTY,
        "description": _desc(
            "List builder rules. Each row has id, scope, status, statement, and applies_to.",
            {},
        ),
    },
    "get_graph_summary": {
        "schema": _EMPTY,
        "description": _desc("Node and edge counts by type.", {}),
    },
    "list_nodes": {
        "schema": _obj(
            {
                "node_type": _enum(
                    ("",) + NODE_TYPES,
                    "ECG, Patient, Rule, Diagnosis, or Qualifier. "
                    "Omit or pass an empty string for every type. Default empty.",
                    default="",
                ),
                "with_formula": _bool(
                    "If true, only nodes that have a formula, each row with label, type, and formula. Default false.",
                    False,
                ),
            }
        ),
        "description": _descs(
            "List node ids and types. node_type ECG, Patient, Diagnosis, Rule, or Qualifier; omit it for every type. with_formula true returns formula rows (label, type, formula) the way list_formulas used to.",
            {"node_type": "Diagnosis"},
            {"with_formula": True},
        ),
    },
    "list_formulas": {
        "schema": _EMPTY,
        "description": _desc("List ECG, Patient, and Rule nodes that have a formula.", {}),
    },
    "list_disconnected_nodes": {
        "schema": _EMPTY,
        "description": _desc("Literature nodes with no edges.", {}),
    },
    "describe_ecg_features": {
        "schema": _obj(
            {
                "family": _enum(
                    ("",) + FEATURE_FAMILIES,
                    "Omit or pass an empty string for one line per family (unit, datatype, lead scope, one example id). "
                    "A family name lists that family's node ids. Default empty. Allowed families: "
                    + ", ".join(FEATURE_FAMILIES)
                    + ".",
                    default="",
                )
            }
        ),
        "description": _descs(
            "List builtin ECG features a formula may name. Covers every builtin ECG id. 17 families: "
            "10 whole-ECG (one node, id is the family name): "
            + ", ".join(FEATURE_GLOBAL_FAMILIES)
            + ". 7 per-lead with id {family}_lead_{lead}: "
            + ", ".join(FEATURE_LEAD_FAMILIES)
            + ". Omit family for one line per family (unit, datatype, lead scope, the leads that exist, one example id). A family name lists that family's ids. "
            "V3R, V4R, V7, V8, V9, and posterior leads are not families; those criteria are Qualifiers.",
            {},
            {"family": "ST_deviation_J_point"},
        ),
    },
    "validate_graph": {
        "schema": _EMPTY,
        "description": _desc("Hygiene report for the current graph.", {}),
    },
    "read_tool_args": {
        "schema": _obj(
            {"call_id": _str("Id of the call whose arguments were cut, as shown in the cut stub.")},
            ["call_id"],
        ),
        "description": _desc(READ_TOOL_ARGS, {"call_id": "call_ab12cd34"}),
    },
    "show_subtree": {
        "schema": _obj(
            {"node_id": _str("Snake_case id of the root to print, walked along incoming edges.")},
            ["node_id"],
        ),
        "description": _desc(
            "Print one node and the nodes with an edge into it, walked recursively. A Qualifier is shown even when the formula does not name it.",
            {"node_id": "suspected_rca_inferior_occlusion"},
        ),
    },
    "write_memory": {
        "schema": _obj(
            {
                "note": _str("What this run learned that the graph and ledger do not show."),
                "category": _str(
                    "Groups the note. review is also stored on the graph for the reasoning agent. Default general.",
                    default="general",
                ),
                "mode": _enum(
                    MEMORY_MODES,
                    "add: append this note to the category. set: replace that category with this note. Default add.",
                    default="add",
                ),
            },
            ["note"],
        ),
        "description": _desc(
            "Write a note the next prompt already includes. mode add appends; set replaces that category.",
            {"note": "This source uses millimetres for ST elevation.", "category": "general", "mode": "add"},
        ),
    },
    "delete_memory": {
        "schema": _obj({"category": _str("Category to delete.")}, ["category"]),
        "description": _desc(
            "Delete the notes in one category.",
            {"category": "general"},
        ),
    },
    "list_tasks": {
        "schema": _obj(
            {
                "status": _enum(
                    ("",) + TASK_STATUSES,
                    "open: not started. in_progress: underway. done: finished. cancelled: dropped. "
                    "Omit or pass an empty string for every status. Default empty.",
                    default="",
                )
            }
        ),
        "description": _desc(
            "List the run task list. status is open, in_progress, done, or cancelled; omit it for every status.",
            {"status": "open"},
        ),
    },
    "add_task": {
        "schema": _obj(
            {
                "title": _str("What to do, one short line."),
                "notes": _str("Optional detail. Default empty."),
            },
            ["title"],
        ),
        "description": _desc(
            "Add a task. status starts open. Use this for work planned more than one turn ahead.",
            {"title": "Encode the AV block chapter", "notes": "After the inferior MI tree."},
        ),
    },
    "update_task": {
        "schema": _obj(
            {
                "task_id": _str("Id from list_tasks, such as t1."),
                "status": _enum(
                    TASK_STATUSES,
                    "open: not started. in_progress: underway. done: finished. cancelled: dropped. Omit to leave status unchanged.",
                ),
                "notes": _str("Optional replacement notes. Omit to leave notes unchanged."),
            },
            ["task_id"],
        ),
        "description": _desc(
            "Update a task. status is open, in_progress, done, or cancelled.",
            {"task_id": "t1", "status": "done"},
        ),
    },
    "ask_sections": {
        "schema": _obj(
            {
                "requests": _array(
                    _ASK_REQUEST,
                    "One or more section requests. Each needs section_id; questions are strings or {question, node_ids}; context_sections and context_findings are id lists; reason is required when re-asking a done section.",
                    min_items=1,
                )
            },
            ["requests"],
        ),
        "description": _desc(
            "Dispatch section workers. Each request needs section_id. questions are strings or {question, node_ids}. Phrase the question as a question; pass extra context as context_sections / context_findings ids. reason is required when re-asking a done section. Returns finding ids, statements, relation, target, and existing nodes that already cover a finding. When a listed node covers the finding, add those sources to that node.",
            {
                "requests": [
                    {
                        "section_id": "V1/18",
                        "questions": [
                            {
                                "question": "What diagnostic criterion does this section state?",
                                "node_ids": ["inferior_st_elevation"],
                            }
                        ],
                        "context_sections": ["V1/19"],
                        "context_findings": ["worker-012/f3"],
                    }
                ]
            },
        ),
    },
    "decide_finding": {
        "schema": _obj(
            {
                "finding_id": _str("Id returned by ask_sections, such as worker-001/f1."),
                "decision": _enum(
                    DECISIONS,
                    "created: wrote a new node from this finding. "
                    "merged_into: cited it on an existing node. "
                    "conflict_resolved: used resolve_conflict. "
                    "related: linked it without changing the criterion. "
                    "rejected: will not encode it.",
                ),
                "node_id": _str("Node written or kept, when there is one. Omit when rejected."),
                "reason": _str(
                    "Required with rejected: one line on why you will not encode this finding. "
                    "Stored with the finding and shown by read_findings. Optional for other decisions."
                ),
            },
            ["finding_id", "decision"],
        ),
        "description": _desc(
            "Record what you did with one finding. decision is created, merged_into, conflict_resolved, related, or rejected. created and merged_into also come from writes that cite the finding. A rejection is refused without a reason.",
            {"finding_id": "worker-001/f2", "decision": "rejected", "reason": "A label list, not a criterion."},
        ),
    },
    "read_findings": {
        "schema": _obj(
            {
                "section_id": _str(
                    "Citation id; returns every finding of that section. Omit when passing ids."
                ),
                "ids": _str_list(
                    "Specific finding ids to reload. Omit when passing section_id.",
                    "A finding id such as worker-001/f1.",
                ),
            }
        ),
        "description": _desc(
            "Reload findings by section_id or id list when they left context. Returns id, statement, relation, target, and decision. Existing nodes that already cover a finding are listed for undecided findings; for a decided finding, call query_node_names to get candidate nodes. Call this when findings left context; finish_sections still needs a decision on each. A finding whose full text is still in this conversation comes back as a pointer row {id, pointer} that names the turn, plus only the fields that changed since; read that turn for the rest.",
            {"section_id": "Demo_Source/V1/1"},
        ),
    },
    "read_ledger": {
        "schema": _obj(
            {
                "section_id": _str(
                    "One section citation id. Omit or pass empty to return the whole ledger. Default empty."
                )
            }
        ),
        "description": _desc(
            "Counts per source file. The same compact view is injected each turn. Pass section_id for one entry.",
            {"section_id": "Demo_Source/V1/1"},
        ),
    },
    "record_conflict": {
        "schema": _obj(
            {
                "section_id": _str("Section the conflict is in."),
                "summary": _str("One short line."),
                "node_id": _str("Graph node it concerns, when there is one."),
            },
            ["section_id", "summary"],
        ),
        "description": _desc(
            "Record an unresolved conflict on one section. summary is one short line. node_id is the graph node it concerns, when there is one.",
            {
                "section_id": "Demo_Source/V1/1",
                "summary": "Two editions disagree on the ST threshold.",
                "node_id": "inferior_st_elevation",
            },
        ),
    },
    "fail_sections": {
        "schema": _obj(
            {
                "items": _array(
                    _obj(
                        {
                            "section_id": _str("Section citation id to fail."),
                            "reason": _str("Why this section cannot be encoded."),
                        },
                        ["section_id", "reason"],
                    ),
                    "One or more sections to fail, each with section_id and reason.",
                    min_items=1,
                )
            },
            ["items"],
        ),
        "description": _desc(
            "Fail one or more sections and store each reason. Undecided findings from each section are rejected; each result lists how many and which ids. Returns one result per item.",
            {
                "items": [
                    {
                        "section_id": "Demo_Source/V1/1",
                        "reason": "The section is only a figure caption.",
                    }
                ]
            },
        ),
    },
    "finish_sections": {
        "schema": _obj(
            {
                "section_ids": _array(
                    _str_item("A section citation id whose findings all have a decision."),
                    "Sections to close after every finding from each has a decision.",
                    min_items=1,
                )
            },
            ["section_ids"],
        ),
        "description": _desc(
            "Close one or more sections after every finding from each has a decision. node_ids and digest are derived per section. A Rule sourced from a section that has no results_in edge is refused for that section. Returns one result per section_id.",
            {"section_ids": ["Demo_Source/V1/1", "Demo_Source/V1/2"]},
        ),
    },
    "write_handoff": {
        "schema": _obj(
            {
                "plan": _str("Current plan, one line."),
                "next_step": _str("What to do after the reset, one line."),
                "open_leanings": _str_list(
                    'Non-empty list of unfinished thoughts. Pass ["none"] when nothing is open.',
                    'One unfinished thought, or the token none.',
                ),
            },
            ["plan", "next_step", "open_leanings"],
        ),
        "description": _desc(
            "Plan, next_step, and open_leanings before a context reset. Pass open_leanings as [\"none\"] when nothing is open.",
            {
                "plan": "Finish the inferior MI tree, then the AV block chapter.",
                "next_step": "ask_sections on Demo_Source/V1/2",
                "open_leanings": ["none"],
            },
        ),
    },
    "read_skill": {
        "schema": _obj(
            {
                "skill_name": _str(
                    "Skill slug from the skill index. On-demand V5 skills are "
                    "default_build, audit_quality, revise_graph, and ecg_scripts; "
                    "a run-local slug also works if that file exists."
                )
            },
            ["skill_name"],
        ),
        "description": _desc(
            "Read an on-demand skill named in the skill index. Prefix skills are already in the system prompt. A skill that lists tools adds them to view for the rest of the run.",
            {"skill_name": "audit_quality"},
        ),
    },
    "list_skills": {
        "schema": _EMPTY,
        "description": _desc(
            "List package and run-local skills. Prefix skills are tagged as already in the system prompt. On-demand skills are audit_quality and ecg_scripts.",
            {},
        ),
    },
    "create_skill": {
        "schema": _obj(
            {
                "skill_name": _str("File slug for the new run-local skill, without .md."),
                "instructions": _str("Markdown body of the skill."),
            },
            ["skill_name", "instructions"],
        ),
        "description": _desc(
            "Create a run-local skill file.",
            {"skill_name": "local_note", "instructions": "Prefer millimetres for ST thresholds in this corpus."},
        ),
    },
    "save_graph": {
        "schema": _EMPTY,
        "description": _desc("Write the current graph to the run folder.", {}),
    },
    "create_checkpoint": {
        "schema": _obj(
            {
                "label": _str("Snapshot label, for example dx_inferior or final."),
                "note": _str("Optional comment stored with the snapshot. Default empty."),
            },
            ["label"],
        ),
        "description": _desc(
            "Save a full resume snapshot after a coherent set of diagnoses.",
            {"label": "dx_inferior", "note": "Inferior MI tree written."},
        ),
    },
    "feedback": {
        "schema": _obj(
            {
                "capabilities": _str("A tool or behaviour that would have made this run easier, or that nothing was missing."),
                "repeatability": _str("How a later run on these sources could build a more similar graph."),
                "context": _str("Gaps in what we should have told you before the run, or that nothing was missing."),
            },
            ["capabilities", "repeatability", "context"],
        ),
        "description": _desc(
            "Record three notes once, with save_graph when you can. capabilities: a tool or behaviour that would have made this run easier. repeatability: how a later run on these sources could build a more similar graph. context: problems that came from information missing before the run.",
            {
                "capabilities": "Nothing missing.",
                "repeatability": "The same section order and the same node ids would match this graph.",
                "context": "Nothing missing.",
            },
        ),
    },
    "submit_finding": {
        "schema": _obj(
            {
                "claim": _str("Self-contained statement of one finding from this section."),
                "quotes": _array(
                    {
                        "anyOf": [
                            _str_item("An exact substring of the section text."),
                            _obj(
                                {
                                    "text": _str("An exact substring of the section text."),
                                    "states_certainty": _bool(
                                        "True when this quoted sentence itself states how certain or likely the diagnosis is "
                                        "(a stated sensitivity or specificity, is diagnostic of, suggests but does not confirm, "
                                        "a stated probability or evidence level). "
                                        "A sentence that only names the diagnosis is not a certainty statement. Default false.",
                                        False,
                                    ),
                                    "stated_figures": _array(
                                        _obj(
                                            {
                                                "label": _str(
                                                    "The figure's name copied exactly from the quote text, as the source wrote it."
                                                ),
                                                "value": _str(
                                                    "The figure's value copied exactly from the quote text, as the source wrote it."
                                                ),
                                            },
                                            ["label", "value"],
                                        ),
                                        "Figures the quoted sentence states for this diagnosis's certainty or test performance. "
                                        "Each label and value is an exact substring of the quote text. "
                                        "Omit when the sentence states certainty without a figure.",
                                    ),
                                },
                                ["text"],
                            ),
                        ]
                    },
                    "Exact quotes copied from the section. Quote just enough to support the claim. "
                    "Each item is an exact string, or {text, states_certainty, stated_figures}. "
                    "Set states_certainty true when that sentence itself states how certain or likely the diagnosis is. "
                    "When that sentence gives a figure for the diagnosis's certainty or test performance, "
                    "add stated_figures as [{label, value}] copied exactly from the quote. "
                    "A sentence that only names the diagnosis is not a certainty statement: pass it as a plain string.",
                ),
                "relation": _enum(
                    ("",) + RELATIONS,
                    "Omit or pass empty for a new node. "
                    "adds_to: extra support for an existing node named in the questions. "
                    "conflicts_with: this section disagrees with that node. "
                    "related_to: related but not the same criterion. Default empty.",
                    default="",
                ),
                "node_id": _str(
                    "Graph id named in the questions. Required for adds_to, conflicts_with, and related_to. Omit for a new node."
                ),
            },
            ["claim", "quotes"],
        ),
        "description": _descs(
            "Submit one finding. Accepted arguments: claim, quotes, relation, node_id. "
            "claim is a self-contained statement. quotes are exact strings from the section, or objects "
            "{text, states_certainty, stated_figures}; you may omit inline reference numbers glued after punctuation "
            "(e.g. period plus digits). Set states_certainty true when that quoted sentence itself states "
            "how certain or likely the diagnosis is (a stated sensitivity or specificity, is diagnostic of, "
            "suggests but does not confirm, a stated probability or evidence level). When that sentence gives a "
            "figure for the diagnosis's certainty or test performance, add stated_figures as [{label, value}] "
            "copied exactly from the quote. A sentence that only "
            "names the diagnosis is not a certainty statement: pass it as a plain string, as in the first example. "
            "Omit relation for a new node. adds_to, conflicts_with, and related_to need node_id named in the questions. "
            "digest and answers belong to finalize, not this tool.",
            {
                "claim": "ST elevation in leads II, III and aVF is the inferior pattern.",
                "quotes": ["ST elevation in leads II, III and aVF"],
            },
            {
                "claim": "A zedq-token match is diagnostic of the zedq pattern.",
                "quotes": [
                    {
                        "text": "A zedq-token match is diagnostic of the zedq pattern.",
                        "states_certainty": True,
                    }
                ],
            },
        ),
    },
    "finalize": {
        "schema": _obj(
            {
                "digest": _str("At most two non-empty lines summarising the section."),
                "answers": {
                    "type": "object",
                    "additionalProperties": _ANSWER_VALUE,
                    "description": (
                        "With several questions, map index keys (\"1\", \"2\", ...) to finding ids or not_found_here. "
                        "Omit with one question to use every submitted finding id."
                    ),
                },
                "pointers": _str_list(
                    "Short notes about a place the section refers to that you cannot open. Omit or pass empty when none.",
                    "One short note naming a place this section refers to.",
                ),
            },
            ["digest"],
        ),
        "description": _desc(
            "End this assignment after every finding is submitted. Accepted arguments: digest, answers, pointers. "
            "digest is at most two lines. With one question, omit answers to use every submitted finding id. "
            "With several questions, key answers by index (\"1\", \"2\", ...). "
            "claim and quotes belong to submit_finding, not this tool.",
            {"digest": "Inferior ST elevation in II, III and aVF."},
        ),
    },
    "check_finding_quotes": {
        "schema": _obj(
            {
                "claim": _str("The finding's self-contained statement."),
                "quotes": _str_list(
                    "Exact quotes the worker copied from the section.",
                    "An exact substring of the section text.",
                ),
                "existing_nodes": _array(
                    _obj(
                        {
                            "node_id": _str("Existing graph node id."),
                            "type": _enum(
                                NODE_TYPES,
                                "ECG, Patient, Rule, Diagnosis, or Qualifier.",
                            ),
                            "formula": _str("Rule or feature formula, when the node has one."),
                            "text": _str("Qualifier or description text."),
                            "sources": _str_list(
                                "Citation ids already on the node.",
                                "A citation id such as Book/V1/3.",
                            ),
                            "reason": _str(
                                "exact_cutoff, same_inputs, related_section, or wording."
                            ),
                        }
                    ),
                    "Existing nodes that already say something similar. Optional.",
                ),
            },
            ["claim", "quotes"],
        ),
        "description": _desc(
            "You check whether the quoted passages support one claim. "
            "You see the claim, the quotes, and any existing graph nodes that already "
            "say something similar. Answer JSON "
            '{"supported": true or false, "reason": "one short sentence", '
            '"overlap": true or false}. Set overlap true when a listed node already '
            "covers the claim. Overlap is a flag only.",
            {
                "claim": "ST elevation in leads II, III and aVF is the inferior pattern.",
                "quotes": ["ST elevation in leads II, III and aVF"],
            },
        ),
    },
}


_SKIP_PARAM_NAMES = frozenset({"args", "kwargs"})


def extract_examples(description: str) -> list[dict[str, Any]]:
    """Return every JSON object after ``Example:`` in a tool description."""
    text = str(description or "")
    found: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    needle = "Example:"
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx < 0:
            break
        rest = text[idx + len(needle) :].lstrip()
        if not rest.startswith("{"):
            start = idx + len(needle)
            continue
        try:
            payload, consumed = decoder.raw_decode(rest)
        except json.JSONDecodeError:
            start = idx + len(needle)
            continue
        if isinstance(payload, dict):
            found.append(payload)
        skipped = len(text[idx + len(needle) :]) - len(rest)
        start = idx + len(needle) + skipped + consumed
    return found


def extract_example(description: str) -> dict[str, Any] | None:
    """Return the last JSON object after ``Example:`` in a tool description."""
    examples = extract_examples(description)
    if examples:
        return examples[-1]
    match = _EXAMPLE_RE.search(str(description or ""))
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None




def _schema_has_type(spec: dict[str, Any]) -> bool:
    if spec.get("type") or spec.get("enum") or spec.get("anyOf") or spec.get("oneOf"):
        return True
    return "properties" in spec or "items" in spec or isinstance(spec.get("additionalProperties"), dict)


def _schema_has_string_enum(spec: dict[str, Any]) -> bool:
    if spec.get("enum") and spec.get("type") in (None, "string"):
        return True
    for alt in spec.get("anyOf") or spec.get("oneOf") or []:
        if isinstance(alt, dict) and _schema_has_string_enum(alt):
            return True
    return False


def model_facing_schema_problems(schema: dict[str, Any] | None) -> list[str]:
    """Return problems that would leave a model unsure how to call the tool."""
    if not isinstance(schema, dict):
        return ["schema is missing"]
    problems: list[str] = []

    def walk(
        spec: Any,
        path: str,
        *,
        property_name: str | None = None,
        require_description: bool = False,
    ) -> None:
        if not isinstance(spec, dict):
            problems.append(f"{path}: not an object schema")
            return
        if require_description and not str(spec.get("description") or "").strip():
            problems.append(f"{path}: missing description")
        if property_name is not None and not _schema_has_type(spec):
            problems.append(f"{path}: missing type")
        if property_name in CLOSED_STRING_PROPERTY_NAMES and not _schema_has_string_enum(spec):
            problems.append(f"{path}: {property_name} accepts a fixed set of values but is not an enum")
        alts = spec.get("anyOf") or spec.get("oneOf")
        if alts:
            for index, alt in enumerate(alts):
                walk(alt, f"{path}.anyOf[{index}]")
            return
        types = spec.get("type")
        type_list = types if isinstance(types, list) else [types] if types else []
        if "array" in type_list:
            items = spec.get("items")
            if not isinstance(items, dict) or items == {}:
                problems.append(f"{path}: array has no item schema")
            else:
                walk(items, f"{path}[]")
        is_object = "object" in type_list or (
            not type_list and ("properties" in spec or "additionalProperties" in spec)
        )
        if not is_object:
            return
        props = spec.get("properties")
        additional = spec.get("additionalProperties")
        if props is None:
            if isinstance(additional, dict):
                walk(additional, f"{path}.*")
            else:
                problems.append(f"{path}: object has no properties")
            return
        if not isinstance(props, dict):
            problems.append(f"{path}: properties is not an object")
            return
        for name, field in props.items():
            if name in _SKIP_PARAM_NAMES:
                continue
            field_path = f"{path}.{name}"
            walk(field, field_path, property_name=name, require_description=True)
        if isinstance(additional, dict):
            walk(additional, f"{path}.*")

    walk(schema, "$")
    return problems


def argument_owners() -> dict[str, list[str]]:
    """Map each declared argument name to the tools that accept it."""
    owners: dict[str, list[str]] = {}
    for name, spec in TOOL_SPECS.items():
        schema = spec.get("schema") if isinstance(spec, dict) else None
        if not isinstance(schema, dict):
            continue
        for argument in schema_argument_names(schema):
            owners.setdefault(argument, []).append(name)
    return owners


def unknown_argument_error(tool_name: str, extras: list[str], accepted: list[str]) -> str:
    """Tool-result error for extra or wrong arguments. Never raise."""
    return _kernel_unknown_argument_error(
        tool_name, extras, accepted, owners=argument_owners()
    )


_WRAP_HANDLED_EXTRAS = {
    "propose_tree": frozenset({"findings"}),
}


def _with_patient_datatypes(text: str, datatypes: tuple[str, ...]) -> str:
    listed = patient_datatypes_phrase(datatypes)
    piped = "|".join(datatypes)
    text = text.replace("bool, number, or string", listed)
    text = text.replace("bool|number|string", piped)
    if "enum" in datatypes:
        text = text.replace("when sex has datatype string", "when sex has datatype enum")
        text = text.replace(
            "optional formula over Patient ids.",
            "optional formula over Patient ids; allowed_values when datatype is enum.",
        )
    return text


def _propose_tree_schema(datatypes: tuple[str, ...]) -> dict[str, Any]:
    return _obj(
        {
            "nodes": _one_or_list(
                _tree_node_schema(datatypes),
                "One node object or a list of them. Each item needs node_id and action; add also needs type and the fields for that type.",
            ),
            "thoughts": _str(
                "How this write used the cited sections. Required unless every node sets thoughts."
            ),
        },
        ["nodes"],
    )


# Off-only. The on strings stay in TOOL_SPECS and are not rewritten.
_SCRIPT_TEXT_OFF = (
    ("ECG: tracing formula or script. ", "ECG: tracing formula. "),
    (
        "default_build, audit_quality, revise_graph, and ecg_scripts; ",
        "default_build, audit_quality, and revise_graph; ",
    ),
    (
        "On-demand skills are audit_quality and ecg_scripts.",
        "On-demand skills are audit_quality.",
    ),
)


def _without_script_mentions(value: Any) -> Any:
    if isinstance(value, str):
        for old, new in _SCRIPT_TEXT_OFF:
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [_without_script_mentions(item) for item in value]
    if isinstance(value, dict):
        return {key: _without_script_mentions(item) for key, item in value.items()}
    return value


def builder_tool_contract_spec(agent_version: str | None = None) -> ToolContractSpec:
    """Builder table passed into the shared kernel contract.

    Patient datatypes come from the agent version: V5/V6 keep string, V7 uses enum.
    Script wording is dropped only while numeric programs are off, and the on
    specs are left as the objects built at import.
    """
    from symptom_detection.ecg_script_sandbox import scripts_enabled

    datatypes = patient_datatypes_for(agent_version)
    hide_scripts = not scripts_enabled()
    tools: dict[str, ToolOverride] = {}
    for name, spec in TOOL_SPECS.items():
        schema = spec["schema"]
        description = spec["description"]
        if name == "propose_tree" and datatypes != PATIENT_DATATYPES:
            schema = _propose_tree_schema(datatypes)
            description = _with_patient_datatypes(spec["description"], datatypes)
        if str(agent_version or "") == "V8":
            schema, description = _v8_schema_extras(name, schema, description)
        if hide_scripts:
            schema = _without_script_mentions(schema)
            description = _without_script_mentions(description)
        tools[name] = ToolOverride(
            schema=schema,
            description=description,
            deferred_extras=_WRAP_HANDLED_EXTRAS.get(name, frozenset()),
        )
    return ToolContractSpec(tools=tools)


def reject_unknown_arguments(tool: Any) -> None:
    """Return extra kwargs as a tool error instead of raising TypeError."""
    ToolContract.apply([tool], builder_tool_contract_spec())


def apply_v5_tool_contracts(tools: list[Any]) -> None:
    """Kept as a name while V5 uses it; the contract lives in the kernel."""
    for item in tools:
        name = str(getattr(item, "name", "") or "")
        if TOOL_SPECS.get(name) is None:
            description = str(getattr(item, "description", "") or "")
            if description:
                item.description = rewrite_cite_description(description)
    ToolContract.apply(tools, builder_tool_contract_spec())


V5_IN_VIEW_TOOLS = frozenset(
    {
        "list_files",
        "list_sections",
        "find_sections",
        "propose_tree",
        "view_draft",
        "remove_from_draft",
        "discard_draft",
        "delete_node",
        "add_citation",
        "record_global_rule",
        "get_graph_summary",
        "list_nodes",
        "describe_ecg_features",
        "get_node_details",
        "show_subtree",
        "query_node_names",
        "validate_graph",
        "list_global_rules",
        "ask_sections",
        "decide_finding",
        "read_findings",
        "read_ledger",
        "record_conflict",
        "finish_sections",
        "fail_sections",
        "write_handoff",
        "write_memory",
        "delete_memory",
        "list_tasks",
        "add_task",
        "update_task",
        "read_skill",
        "save_graph",
        "create_checkpoint",
        "feedback",
    }
)
V5_REVISE_GRAPH_TOOLS = frozenset(
    {
        "resolve_conflict",
        "split_node",
        "refine_criterion",
        "supersede_edition",
        "apply_global_rule",
        "link_cross_reference",
        "merge_nodes",
        "read_history",
    }
)
V5_ECG_SCRIPT_TOOLS = frozenset({"write_ecg_script"})
V5_LEAD_TOOLS = V5_IN_VIEW_TOOLS | V5_REVISE_GRAPH_TOOLS | V5_ECG_SCRIPT_TOOLS
V7_LEAD_TOOLS = V5_LEAD_TOOLS - frozenset({"create_checkpoint"})
V8_AUDIT_TOOLS = frozenset({"audit_hints", "resolve_flags", "review_inferences"})
V8_CONTEXT_TOOLS = frozenset({"read_tool_args"})
V8_LEAD_TOOLS = V7_LEAD_TOOLS | V8_AUDIT_TOOLS | V8_CONTEXT_TOOLS
V5_WORKER_TOOLS = frozenset({"submit_finding", "finalize"})

P1_GROUPING = (
    "Put parentheses around every group when a formula combines `and` with `or`, "
    "e.g. `(a and b) or c`. Inside function calls, group each argument the same way."
)
P2_LEAD_NUMBERS = (
    "Each number in a node's description or formula comes from a quote the node cites. "
    "When a term is defined by a number elsewhere, find that section with `find_sections`, "
    "ask it with `ask_sections`, and cite the finding."
)
P2_WORKER_NUMBERS = "Keep in your claim every number your quote states."
P3_BRANCHES = (
    "Write each branch your quote states, and list any other branch in `inferred_branches` "
    "with one line on why you inferred it."
)
P6_DEFERRED = (
    "A branch your quote states that you cannot encode in this call: one line on what is left. "
    "Code adds one open task per node; save_graph and validate_graph list the open tasks. "
    "Free text such as 'later' creates no task."
)
P5_RESOLVE = (
    "Run `validate_graph`, then record an outcome for every listed flag in one `resolve_flags` call."
)

P7_GATES = (
    "A Rule keeps every gate or precondition its quote states. When the source applies a criterion only "
    "under a condition (a measurement was or was not taken, a patient state, a prior finding), "
    "write that condition as a Patient, ECG or Rule node and `and` it into the formula of every branch it governs; "
    "the description names the gate but never replaces it. A branch whose quote has a gate is not written without it."
    '\nExample: {"nodes": [{"node_id": "rule_ratio_high_when_extra_missing", "action": "add", "type": "Rule", '
    '"Name": "Rule Ratio High When Extra Lead Missing", '
    '"formula": "ratio_above_one and extra_lead_not_recorded", '
    '"description": "The ratio branch applies only when the extra lead was not recorded, as the source states.", '
    '"findings": ["worker-001/f4"]}], "thoughts": "The quote states the gate with the criterion; both are in the formula."}'
)
P8_SHARED_CAVEAT = (
    "A caveat the source applies to several rules or diagnoses (for example one that holds for both branches of a "
    "comparison) is one Qualifier whose `targets` lists every node it covers; code writes a qualifies edge to each. "
    "Before you write a Qualifier, list the sibling nodes its sentence covers and put each in `targets`."
    '\nExample: {"nodes": [{"node_id": "q_shared_limit", "action": "add", "type": "Qualifier", '
    '"Name": "Limit Shared By Both Branches", '
    '"text": "When the stated finding is present, the source cannot tell the two branches apart.", '
    '"targets": ["dx_branch_one", "dx_branch_two"], '
    '"effect": {"kind": "interpret", "how": "Say the two branches cannot be separated on this finding."}, '
    '"condition": {"type": "text", "text": "The stated finding is present on the tracing."}, '
    '"findings": ["worker-001/f6"]}], "thoughts": "The sentence covers both branches, so both are targets."}'
)
P10_COMPARATOR = (
    "When a source compares ST elevation or depression between leads, the state it presupposes is part of the "
    "formula: the compared values are elevated (or depressed) in the source's sense, for example at least the stated "
    "threshold. `and` that polarity and magnitude term into the same branch as the comparison, as a comparison of a "
    "compared value with the threshold or as a parent node that states it. A comparison of signed values between "
    "leads never stands alone; a formula that has none is refused and the error names the missing term. "
    "A parent that holds the comparison carries the term too."
    '\nExample: {"nodes": [{"node_id": "rule_larger_in_lead_b_when_elevated", "action": "add", "type": "Rule", '
    '"Name": "Rule Larger Deviation In Lead B When Elevated", '
    '"formula": "(ST_deviation_J_point_lead_V6 > ST_deviation_J_point_lead_V5) and (ST_deviation_J_point_lead_V6 >= 1)", '
    '"description": "Elevation is present in the compared lead and exceeds the other lead, as the source states.", '
    '"findings": ["worker-001/f7"]}], "thoughts": "The comparison and its elevation threshold are one branch."}'
)
P7_WORKER_SCOPE = (
    "Keep in your claim every gate or precondition the quote states, and name each rule or branch a caveat covers. "
    "When the quote compares elevation or depression between leads, keep the elevation or depression it presupposes."
)
P9_CITATION = (
    "add_citation records provenance for content the node already carries. "
    "Content the node does not yet carry goes in a Qualifier, a formula, or the description."
)
P9_MERGE = (
    "A finding is merged only onto a node that keeps its content: a Qualifier, a Rule, an ECG or a Patient node. "
    "A Diagnosis has no text field, so propose_tree modify or decide_finding merged_into onto it is refused unless the "
    "same write puts the content in its description; the refusal names valid targets."
)


def _append_sentence(text: str, sentence: str) -> str:
    if sentence in text:
        return text
    return text.rstrip() + "\n" + sentence


def _v8_schema_extras(name: str, schema: Any, description: str) -> tuple[Any, str]:
    """Copy V8-only sentences onto a contract spec. Shared TOOL_SPECS stay put."""
    import copy

    if name == "propose_tree":
        schema = copy.deepcopy(schema)
        description = _append_sentence(description, P1_GROUPING)
        description = _append_sentence(description, P2_LEAD_NUMBERS)
        description = _append_sentence(description, P7_GATES)
        description = _append_sentence(description, P8_SHARED_CAVEAT)
        description = _append_sentence(description, P10_COMPARATOR)
        description = _append_sentence(description, P9_MERGE)
        _v8_node_fields(schema)
        return schema, description
    if name in {"split_node", "refine_criterion"}:
        description = _append_sentence(description, P1_GROUPING)
        description = _append_sentence(description, P3_BRANCHES)
    elif name == "submit_finding":
        description = _append_sentence(description, P2_WORKER_NUMBERS)
        description = _append_sentence(description, P7_WORKER_SCOPE)
    elif name == "decide_finding":
        description = _append_sentence(description, P9_MERGE)
    elif name == "add_citation":
        description = _append_sentence(description, P9_CITATION)
    elif name == "validate_graph":
        schema = _obj(
            {
                "show_dismissed": _bool(
                    "List the flags hidden by a recorded false_flag or overruled too, with their outcome and reason. Default false.",
                    False,
                )
            }
        )
        description = description.replace(
            "\nExample:",
            " A flag you dismissed stays hidden, counted in hidden_dismissed, until something its check reads changes."
            "\nExample:",
            1,
        )
        description = _append_sentence(description, P5_RESOLVE)
    elif name == "save_graph":
        description = _append_sentence(description, P5_RESOLVE)
    return schema, description


def _v8_node_fields(schema: Any) -> None:
    if not isinstance(schema, dict):
        return
    properties = schema.get("properties")
    if isinstance(properties, dict) and "formula" in properties and "node_id" in properties:
        formula = properties.get("formula")
        if isinstance(formula, dict):
            formula["description"] = _append_sentence(
                str(formula.get("description") or ""),
                P1_GROUPING + " " + P2_LEAD_NUMBERS,
            )
        for key in ("type", "datatype"):
            field = properties.get(key)
            if isinstance(field, dict):
                field["description"] = _append_sentence(str(field.get("description") or ""), PATIENT_INPUT_RULE)
        properties["deferred"] = {
            "type": "string",
            "description": P6_DEFERRED,
        }
        properties["inferred_branches"] = {
            "type": "array",
            "description": P3_BRANCHES,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["branch", "why"],
                "properties": {
                    "branch": {"type": "string"},
                    "why": {"type": "string"},
                },
            },
        }
        return
    for value in schema.values():
        if isinstance(value, dict):
            _v8_node_fields(value)
        elif isinstance(value, list):
            for item in value:
                _v8_node_fields(item)
V5_JUDGE_TOOLS = frozenset({"check_finding_quotes"})

# Property names whose implementation only accepts a closed set of strings.
CLOSED_STRING_PROPERTY_NAMES = frozenset(
    {
        "action",
        "activation",
        "decision",
        "datatype",
        "family",
        "feature_scope",
        "field",
        "kind",
        "match",
        "mode",
        "node_type",
        "op",
        "outcome",
        "relationship",
        "scope",
        "section",
        "status",
        "type",
        "wording",
    }
)
