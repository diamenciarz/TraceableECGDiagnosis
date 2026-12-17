"""Patient-context helpers that are not the removed one-shot mapper.

``map_patient_context`` is gone. Document mapping goes through the mapping agent.
``missing_context_from_assignments`` stays here so older imports keep working.
"""

from __future__ import annotations

from mapping.projection import missing_context_from_assignments

STATUS_FOUND = "found"
STATUS_NOT_FOUND = "not_found"
STATUS_DROPPED = "dropped"
MISSING_CONTEXT_LINE = "No patient context: the documents gave no values"

__all__ = [
    "MISSING_CONTEXT_LINE",
    "STATUS_DROPPED",
    "STATUS_FOUND",
    "STATUS_NOT_FOUND",
    "missing_context_from_assignments",
]
