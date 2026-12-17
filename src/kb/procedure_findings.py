"""Procedure-conditioned Patient leaves, read from KB graph metadata.

A Diagnosis depends on a procedure when its Name or description frames it as
PCI, CABG, angiography, stent/scaffold, MINOCA, or other procedural injury.
A Patient leaf depends on a procedure when it triggers a Rule that results in
such a Diagnosis. Subject keys are not listed in code.

An asserted value for those leaves is kept only when the quotes state the
node's described fact, not a plan, a suspicion, or a pre-procedure value used
as a post-procedure finding.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

DEPENDS_ON_PROCEDURE_ATTR = "depends_on_procedure"

# How this KB's diagnosis Name/description text marks a procedure-conditioned
# diagnosis. Applied to graph metadata, not to a list of Patient keys.
_DIAGNOSIS_MARKERS = re.compile(
    r"procedur|periprocedur|\bpci\b|cabg|angiograph|minoca|\bstent\b|scaffold",
    re.I,
)

# Phrases copied out of a Patient node's own Name/description when present.
# Quote matching uses only the phrases that node actually carries.
_REQUIREMENT_PHRASES = (
    "post-procedure",
    "post-procedural",
    "post-pci",
    "post-cabg",
    "after pci",
    "after cabg",
    "after the procedure",
    "pre-procedure",
    "before the procedure",
    "before cabg",
    "before pci",
    "angiograph",
    "autopsy",
    "post-mortem",
    "postmortem",
    "atherothrombotic",
    "plaque rupture",
    "plaque erosion",
    "ischaemic mechanism",
    "ischemic mechanism",
)

_HEDGE = re.compile(
    r"\b(suspected|possible|planned|awaiting)\b",
    re.I,
)
_BEFORE_PROCEDURE = re.compile(r"\bbefore the procedure\b", re.I)
_PRE_PROCEDURE_NODE = re.compile(
    r"pre-procedure|before the procedure|before cabg|before pci",
    re.I,
)


def diagnosis_depends_on_procedure(data: Mapping[str, Any] | None) -> bool:
    """True when this Diagnosis node's Name/description is procedure-conditioned."""
    if not isinstance(data, Mapping):
        return False
    blob = f"{data.get('Name') or data.get('name') or ''} {data.get('description') or ''}"
    return bool(_DIAGNOSIS_MARKERS.search(blob))


def procedure_dependent_patient_keys(graph: Any) -> set[str]:
    """Node ids and subject_keys of Patient leaves that feed a procedure Diagnosis."""
    if graph is None:
        return set()
    keys: set[str] = set()
    for node_id, data in graph.nodes(data=True):
        if str(data.get("type") or "") != "Diagnosis":
            continue
        if not diagnosis_depends_on_procedure(data):
            continue
        for rule_id in graph.predecessors(node_id):
            rule = graph.nodes[rule_id]
            if str(rule.get("type") or "") != "Rule":
                continue
            if _edge_rel(graph, rule_id, node_id) not in {None, "", "results_in"}:
                continue
            for source in graph.predecessors(rule_id):
                src = graph.nodes[source]
                if str(src.get("type") or "") != "Patient":
                    continue
                if str(src.get("formula") or "").strip():
                    continue
                if _edge_rel(graph, source, rule_id) not in {None, "", "triggers"}:
                    continue
                keys.add(str(source))
                subject = str(src.get("subject_key") or "").strip()
                if subject:
                    keys.add(subject)
    return keys


def annotate_procedure_dependence(
    nodes: Sequence[Mapping[str, Any]],
    graph: Any = None,
) -> list[dict[str, Any]]:
    """Copy ``nodes`` and mark those that depend on a procedure."""
    dependent = procedure_dependent_patient_keys(graph)
    rows: list[dict[str, Any]] = []
    for item in nodes:
        row = dict(item)
        name = str(row.get("node_name") or "").strip()
        subject = str(row.get("subject_key") or name).strip()
        if name in dependent or subject in dependent:
            row[DEPENDS_ON_PROCEDURE_ATTR] = True
        rows.append(row)
    return rows


def procedure_finding_rejection(
    node: Mapping[str, Any] | None,
    quotes: Any,
) -> str | None:
    """None when ``quotes`` may be stored as a value. Otherwise a recoverable reason.

    The reason is for ``submit_value`` and the merge backstop. It does not
    drop the quote. Callers file it as a context note.
    """
    if not isinstance(node, Mapping):
        return None
    if not node.get(DEPENDS_ON_PROCEDURE_ATTR):
        return None
    hedged = False
    pre_procedure = False
    stated: list[str] = []
    for quote in _quote_list(quotes):
        if _HEDGE.search(str(quote or "")):
            hedged = True
            continue
        if _BEFORE_PROCEDURE.search(str(quote or "")) and not _pre_procedure_node(node):
            pre_procedure = True
            continue
        stated.append(quote)
    if not stated:
        if hedged and pre_procedure:
            return "this quote is hedged / pre-procedure"
        if pre_procedure:
            return "this quote is pre-procedure"
        if hedged:
            return "this quote is hedged"
        return "this quote does not state the procedure finding"
    cues = requirement_cues(node)
    if not cues:
        return "this node's described fact is not stated in the quote"
    blob = " ".join(stated).casefold()
    if any(cue in blob for cue in cues):
        return None
    return "this quote does not state the node's described fact"


def quotes_state_procedure_finding(
    node: Mapping[str, Any] | None,
    quotes: Any,
) -> bool:
    """True when ``quotes`` state this procedure-conditioned node's described fact."""
    return procedure_finding_rejection(node, quotes) is None


def requirement_cues(node: Mapping[str, Any]) -> tuple[str, ...]:
    """Requirement phrases that appear in this node's Name/label/description."""
    blob = " ".join(
        str(node.get(field) or "")
        for field in ("label", "Name", "name", "description")
    ).casefold()
    return tuple(phrase for phrase in _REQUIREMENT_PHRASES if phrase in blob)


def _pre_procedure_node(node: Mapping[str, Any]) -> bool:
    blob = f"{node.get('label') or ''} {node.get('description') or ''}"
    return bool(_PRE_PROCEDURE_NODE.search(blob))


def _quote_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item or "").strip()]


def _edge_rel(graph: Any, source: str, target: str) -> str | None:
    data = graph.get_edge_data(source, target) or {}
    if isinstance(data, dict) and 0 in data and isinstance(data[0], dict):
        data = data[0]
    rel = data.get("relationship")
    return str(rel) if rel is not None else None
