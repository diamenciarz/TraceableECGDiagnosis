"""Install the app readers reasoning uses for mapped patient context.

Reasoning must not import mapping or app. Callers that seed a V10 case
import this module first so picks, annotations, and assignment values resolve.
"""

from __future__ import annotations

from typing import Any


def _review_payload(patient_id: str, scope_id: str = "") -> dict[str, Any]:
    from mapping.review import review_payload

    payload = review_payload(patient_id, scope_id=scope_id)
    return payload if isinstance(payload, dict) else {}


def _annotations_document(signal_id: str) -> Any:
    from app.annotations import annotations_document_for_signal
    from app.config import settings

    return annotations_document_for_signal(
        signal_id,
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
    )


def _assignment_cache(graph_path: str, patient_id: str, signal_id: str) -> Any:
    from app.patient_assignment_cache import load_assignment_cache

    return load_assignment_cache(graph_path, patient_id, signal_id)


def install() -> None:
    from reasoning.mapped_context import bind_context_sources

    bind_context_sources(
        review_payload=_review_payload,
        annotations_document=_annotations_document,
        assignment_cache=_assignment_cache,
    )
