"""Types for one document's mapping extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

POLARITY_ASSERTED = "asserted"
POLARITY_EXPLICITLY_NEGATIVE = "explicitly_negative"
POLARITY_NOT_MENTIONED = "not_mentioned"
POLARITIES = (
    POLARITY_ASSERTED,
    POLARITY_EXPLICITLY_NEGATIVE,
    POLARITY_NOT_MENTIONED,
)

STATUS_READ = "read"
STATUS_FAILED = "failed"
DocumentStatus = Literal["read", "failed"]

CONFLICT_POLARITIES = frozenset({POLARITY_ASSERTED, POLARITY_EXPLICITLY_NEGATIVE})


def empty_records() -> dict[str, list[dict[str, Any]]]:
    return {"labs": [], "meds": [], "visits": []}


@dataclass
class DocumentResult:
    """One document's worker output, returned to the UI as ``read`` or ``failed``."""

    document_id: str
    document_name: str
    status: DocumentStatus
    candidates: list[dict[str, Any]] = field(default_factory=list)
    rejections: list[dict[str, Any]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    records: dict[str, list[dict[str, Any]]] = field(default_factory=empty_records)
    cache_hit: bool = False
    cache_key: str = ""
    error: str | None = None
    request_sizes: tuple[int, ...] = ()
    pinned_text: str = ""
    patient_id: str = ""
    run_dir: str = ""

    def to_payload(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "patient_id": self.patient_id,
            "status": self.status,
            "candidates": list(self.candidates),
            "rejections": list(self.rejections),
            "notes": list(self.notes),
            "records": {
                "labs": list(self.records.get("labs") or []),
                "meds": list(self.records.get("meds") or []),
                "visits": list(self.records.get("visits") or []),
            },
            "error": self.error,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], *, cache_key: str = "") -> DocumentResult:
        records = payload.get("records") if isinstance(payload.get("records"), dict) else {}
        return cls(
            document_id=str(payload.get("document_id") or ""),
            document_name=str(payload.get("document_name") or ""),
            status="failed" if payload.get("status") == STATUS_FAILED else STATUS_READ,
            candidates=list(payload.get("candidates") or []),
            rejections=list(payload.get("rejections") or []),
            notes=list(payload.get("notes") or []),
            records={
                "labs": list(records.get("labs") or []),
                "meds": list(records.get("meds") or []),
                "visits": list(records.get("visits") or []),
            },
            cache_hit=True,
            cache_key=cache_key,
            error=str(payload["error"]) if payload.get("error") else None,
            patient_id=str(payload.get("patient_id") or ""),
            run_dir=str(payload.get("run_dir") or ""),
        )
