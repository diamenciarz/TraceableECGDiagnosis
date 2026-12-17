"""In-memory extraction for one document worker. Lookups are by subject_key."""

from __future__ import annotations

from typing import Any

from mapping.quotes import document_id_of
from mapping.types import empty_records


class ExtractionStore:
    """Candidates, notes, and typed records for one document."""

    def __init__(self, document: dict[str, Any], nodes: list[dict[str, Any]]) -> None:
        self.document = document
        self.nodes = list(nodes)
        self.document_id = document_id_of(document)
        self.document_name = str(document.get("name") or self.document_id).strip() or self.document_id
        self.candidates: list[dict[str, Any]] = []
        self.rejections: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []
        self.records: dict[str, list[dict[str, Any]]] = empty_records()
        self.pages_served: set[int] = set()
        self._by_subject: dict[str, dict[str, Any]] = {}
        self._by_node: dict[str, dict[str, Any]] = {}
        for node in self.nodes:
            subject = str(node.get("subject_key") or node.get("node_name") or "").strip()
            node_id = str(node.get("node_name") or "").strip()
            if subject:
                self._by_subject[subject] = node
            if node_id:
                self._by_node[node_id] = node

    def mark_page_served(self, page: int) -> None:
        """``read_document`` returned this 1-based page body."""
        self.pages_served.add(int(page))

    def unread_pages(self, total: int) -> list[int]:
        """Pages of a ``total``-page document that no ``read_document`` call served."""
        return [index for index in range(1, int(total) + 1) if index not in self.pages_served]

    def resolve_node(self, raw: str) -> dict[str, Any] | None:
        text = str(raw or "").strip()
        if not text:
            return None
        found = self._by_subject.get(text) or self._by_node.get(text)
        return found

    def add_candidate(self, row: dict[str, Any]) -> None:
        self.candidates.append(row)

    def add_rejection(self, row: dict[str, Any]) -> None:
        """A tool-gate refusal. Not a stored value. Merge may refile it as a note."""
        self.rejections.append(row)

    def add_note(self, row: dict[str, Any]) -> None:
        self.notes.append(row)

    def add_record(self, bucket: str, row: dict[str, Any]) -> None:
        self.records.setdefault(bucket, []).append(row)

    def candidates_for(self, subject_key: str) -> list[dict[str, Any]]:
        key = str(subject_key or "").strip()
        return [row for row in self.candidates if str(row.get("subject_key") or "") == key]

    def span_id(self, span: dict[str, Any]) -> str:
        return f"{span.get('doc_id', self.document_id)}:{span.get('start')}-{span.get('end')}"

    def pinned_text(self) -> str:
        lines = ["Pinned submissions:"]
        if not self.candidates:
            lines.append("(none)")
        for row in self.candidates:
            display = str(row.get("node_name") or row.get("subject_key") or "")
            value = row.get("value")
            polarity = row.get("polarity")
            date = row.get("measured_date") or ""
            spans = row.get("spans") if isinstance(row.get("spans"), list) else []
            span_ids = ",".join(self.span_id(span) for span in spans if isinstance(span, dict))
            date_bit = f" date={date}" if date else ""
            span_bit = f" spans={span_ids}" if span_ids else ""
            lines.append(f"{display} = {value} ({polarity}){date_bit}{span_bit}")
        if self.notes:
            lines.append("Context notes:")
            for note in self.notes:
                why = str(note.get("why_relevant") or "").strip()
                text = str(note.get("text") or "").strip()
                lines.append(f"- {text}" + (f" ({why})" if why else ""))
        return "\n".join(lines)
