from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from langchain_core.documents import Document


SEARCH_FULL_TEXT_LIMIT = 20


@dataclass(frozen=True)
class SearchHit:
    document: Document
    score: float
    occurrences: int = 1

    @property
    def source_id(self) -> str:
        return str(self.document.metadata.get("source_id") or "")

    @property
    def file_name(self) -> str:
        return str(self.document.metadata.get("file_name") or "")

    @property
    def version(self) -> str:
        return str(self.document.metadata.get("version") or "")

    @property
    def title(self) -> str:
        return str(self.document.metadata.get("title") or "")


def load_documents(path: Path) -> list[Document]:
    documents = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            documents.append(Document(page_content=record["page_content"], metadata=record["metadata"]))
    return documents


def load_book_section_index(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip() != ""]


def build_documents_by_index(documents: Sequence[Document]) -> dict[int, Document]:
    return {index: document for index, document in enumerate(documents)}


def build_documents_by_title(documents: Sequence[Document]) -> dict[str, Document]:
    return {document.metadata["title"]: document for document in documents}


def hits_by_file(hits: Sequence[SearchHit]) -> list[dict]:
    buckets: dict[tuple[str, str], list[SearchHit]] = {}
    for hit in hits:
        buckets.setdefault((hit.file_name, hit.version), []).append(hit)
    rows: list[dict] = []
    for (file_name, version), group in sorted(
        buckets.items(),
        key=lambda item: (-len(item[1]), item[0][0], item[0][1]),
    ):
        rows.append(
            {
                "file_name": file_name,
                "version": version,
                "hit_count": len(group),
                "hits": [
                    {
                        "source_id": hit.source_id,
                        "title": hit.title,
                        "score": hit.score,
                        "occurrences": hit.occurrences,
                    }
                    for hit in group
                ],
            }
        )
    return rows


def format_search_results(
    hits: Sequence[SearchHit],
    *,
    tool: str,
    query: str,
    format_docs,
    full_text_limit: int = SEARCH_FULL_TEXT_LIMIT,
) -> tuple[str, list[Document]]:
    """Render search hits. Full section text only when there are fewer than ``full_text_limit``.

    Returns ``(message, documents_whose_bodies_were_shown)``.
    """
    total = len(hits)
    header = f"Search tool={tool} query={query!r} hits={total}"
    if total == 0:
        return f"{header}. No matches.", []

    if full_text_limit > 0 and total < full_text_limit:
        documents = [hit.document for hit in hits]
        body = format_docs(documents)
        return (
            f"{header} (<{full_text_limit}; showing section text)\n\n{body}",
            documents,
        )

    if full_text_limit <= 0:
        note = "source_id and title only; open a section to read the body."
        omitted = "section text omitted"
    else:
        note = (
            f"{total} hits is at or above {full_text_limit}, so section text is omitted "
            "to protect the context window. Tighten the phrase or call get_sections "
            "on a source_id below."
        )
        omitted = f">={full_text_limit}; section text omitted"
    payload = {
        "tool": tool,
        "query": query,
        "total_hits": total,
        "note": note,
        "by_file": [
            {
                "file_name": row["file_name"],
                "version": row["version"],
                "hit_count": row["hit_count"],
            }
            for row in hits_by_file(hits)
        ],
        "source_ids": [
            {
                "source_id": hit.source_id,
                "title": hit.title,
                "occurrences": hit.occurrences,
            }
            for hit in hits
        ],
    }
    return (
        header
        + f" ({omitted})\n"
        + json.dumps(payload, ensure_ascii=False, indent=2),
        [],
    )


def format_docs(documents: Sequence[Document]) -> str:
    parts = []
    for document in documents:
        meta = document.metadata
        parts.append(
            f"Title: {meta['title']} | Index: {meta['index']}\n Full section contents: {document.page_content}"
        )
    return "\n\n".join(parts)
