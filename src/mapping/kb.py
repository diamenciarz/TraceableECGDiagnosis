"""Refuse a KB that still has string Patient nodes before any worker starts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from kb.procedure_findings import annotate_procedure_dependence
from symptom_detection.patient_values import normalize_patient_datatype

STRING_PATIENT_NODES_MESSAGE = (
    "The KB must be converted to bool / number / enum first"
)


class StringPatientNodesError(ValueError):
    """A0: mapping workers do not run against string Patient nodes."""

    def __init__(self, message: str = STRING_PATIENT_NODES_MESSAGE) -> None:
        super().__init__(message)


def refuse_string_patient_nodes(nodes: Sequence[dict[str, Any]]) -> None:
    """Raise before any worker or paid call when a leaf Patient node is string."""
    for node in nodes:
        kind = normalize_patient_datatype(node.get("datatype"))
        if kind == "string":
            raise StringPatientNodesError(STRING_PATIENT_NODES_MESSAGE)


def prepare_mapping_nodes(
    nodes: Sequence[dict[str, Any]],
    graph: Any = None,
) -> list[dict[str, Any]]:
    """Copy mapping nodes and mark procedure-conditioned leaves from the graph."""
    return annotate_procedure_dependence(nodes, graph)
