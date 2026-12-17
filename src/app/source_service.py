import html
from pathlib import Path
from typing import Any

from app.literature import load_record, parse_source_id
from app.models import SourcePayload, SourcesResponse
from literature.packages import original_format


def _original_format_for(documents_root: Path, source_id: str) -> str:
    parsed = parse_source_id(source_id)
    if parsed is None:
        return "text"
    file_name, _version, _index = parsed
    return original_format(documents_root / file_name)


def _dummy_document() -> dict[str, Any]:
    return {
        "metadata": {
            "index": -1,
            "source_id": "-1",
            "heading_level": 0,
            "title": "Base Graph Nodes",
            "start_page": 0,
            "heading_path": "",
            "chunk_type": "dummy",
        },
        "page_content": "These nodes calculated directly from ECG signals are a starting point for all other calculations",
    }


def _format_source_html(document: dict[str, Any] | None) -> str:
    if not document:
        return "<p>Source not available.</p>"

    metadata = document.get("metadata", {})
    title = html.escape(str(metadata.get("title", "Source")))
    heading_path = html.escape(str(metadata.get("heading_path", "")))
    start_page = html.escape(str(metadata.get("start_page", "")))
    file_name = html.escape(str(metadata.get("file_name", "")))
    version = html.escape(str(metadata.get("version", "")))
    content = html.escape(str(document.get("page_content", "")))
    paragraphs = [
        f"<p>{part.strip()}</p>" for part in content.split("\n\n") if part.strip()
    ]

    extras = ""
    if file_name:
        extras += f"<p><strong>File:</strong> {file_name} {version}</p>"
    if heading_path:
        extras += f"<p><strong>Path:</strong> {heading_path}</p>"
    if start_page:
        extras += f"<p><strong>Page:</strong> {start_page}</p>"

    return f"<article><h4>{title}</h4>{extras}{''.join(paragraphs)}</article>"


def get_sources_payload(
    ids: list[str], documents_root: Path, documents_filename: str = "book_documents.jsonl"
) -> SourcesResponse:
    payload: dict[str, SourcePayload] = {}

    for source_id in ids:
        if source_id.strip() == "-1":
            document = _dummy_document()
        else:
            resolved = source_id
            document = load_record(documents_root, resolved) if resolved != "-1" else _dummy_document()

        if not document:
            payload[source_id] = SourcePayload(
                id=source_id,
                title="Missing source",
                html="<p>Source not found in the literature corpus.</p>",
                metadata={},
                original_format="text",
            )
            continue

        metadata = document.get("metadata", {})
        payload[source_id] = SourcePayload(
            id=source_id,
            title=str(metadata.get("title", "Source")),
            heading_path=str(metadata.get("heading_path", "")),
            start_page=metadata.get("start_page"),
            page_content=str(document.get("page_content", "")),
            html=_format_source_html(document),
            metadata=metadata,
            original_format=_original_format_for(documents_root, source_id),
        )

    return SourcesResponse(sources=payload)
