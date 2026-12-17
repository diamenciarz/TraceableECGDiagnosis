import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from app.book_references import load_or_build_reference_index
from app.graph_service import validate_graph_path
from app.literature import load_jsonl, parse_source_id, scan_corpus
from literature.packages import original_format
from app.models import (
    AgentReasoningMessage,
    BookFile,
    BookIndexEntry,
    BookResponse,
    BookSection,
    BookSectionMetadata,
    BookVersionOption,
    GraphSourceEntry,
)

NODE_HISTORY_FILENAME = "node_history.json"
_INTERNAL_GRAPH_WRITES = {"add_or_update_edge"}


def _documents_path(documents_root: Path, documents_filename: str) -> Path:
    return documents_root / documents_filename


def _section_index_path(documents_root: Path) -> Path:
    return documents_root / "section_index.txt"


def _results_path(graph_root: Path, results_path: str | None) -> Path | None:
    if not results_path:
        return None

    candidate = Path(results_path).expanduser()
    if candidate.is_absolute():
        return candidate
    return (graph_root / candidate).resolve()


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str, indent=2)
    return str(value)


def _message_role(raw_message: Any) -> str:
    explicit_type = getattr(raw_message, "type", None)
    if isinstance(explicit_type, str) and explicit_type.strip():
        return explicit_type.strip().lower()

    class_name = type(raw_message).__name__.replace("Message", "")
    return class_name.strip().lower() or "message"


def _normalize_message(raw_message: Any) -> AgentReasoningMessage:
    if isinstance(raw_message, dict):
        role = str(
            raw_message.get("role") or raw_message.get("type") or "message"
        ).lower()
        content = _to_text(raw_message.get("content", ""))
        details = {
            key: value
            for key, value in raw_message.items()
            if key not in {"role", "type", "content"}
        }
        return AgentReasoningMessage(role=role, content=content, details=details)

    content = _to_text(getattr(raw_message, "content", ""))
    details: dict[str, Any] = {}
    for field_name in (
        "name",
        "id",
        "tool_calls",
        "invalid_tool_calls",
        "response_metadata",
    ):
        value = getattr(raw_message, field_name, None)
        if value not in (None, "", [], {}):
            details[field_name] = value

    return AgentReasoningMessage(
        role=_message_role(raw_message), content=content, details=details
    )


def is_internal_graph_write(name: str) -> bool:
    text = str(name).strip()
    if not text:
        return True
    lower = text.lower()
    if lower in _INTERNAL_GRAPH_WRITES:
        return True
    if text.startswith("_") or lower.startswith("probe_") or "quote_probe" in lower:
        return True
    return False


def run_directory_for_graph(graph_file: Path, graph_root: Path) -> Path:
    """Run folder that owns Graph.graphml, including checkpoint graphs.

    ``run/Graph.graphml`` and ``run/checkpoints/<id>/Graph.graphml`` both
    resolve to ``run/``. History is the sibling ``node_history.json``.
    """
    resolved = graph_file.resolve()
    root = graph_root.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        return resolved.parent
    parts = relative.parts
    if "checkpoints" in parts:
        index = parts.index("checkpoints")
        if index > 0:
            return root.joinpath(*parts[:index])
    return resolved.parent


def _find_sidecar(graph_file: Path, filename: str) -> Path | None:
    sibling = graph_file.parent / filename
    if sibling.is_file():
        return sibling
    return None


def _load_node_history_by_section(path: Path) -> dict[str, list[AgentReasoningMessage]]:
    from graph_building.node_history import flatten_section_use_history

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        return {}
    by_section: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        for source_id in event.get("sources") or []:
            by_section.setdefault(str(source_id), []).append(event)
    return {
        source_id: [
            AgentReasoningMessage(**message)
            for message in flatten_section_use_history(items)
        ]
        for source_id, items in by_section.items()
    }


def _load_reasoning_by_section(
    results_file: Path | None,
    graph_file: Path | None = None,
    graph_root: Path | None = None,
) -> dict[str, list[AgentReasoningMessage]]:
    if graph_file is not None:
        history_path = _find_sidecar(graph_file, NODE_HISTORY_FILENAME)
        if history_path is not None:
            return _load_node_history_by_section(history_path)
        return {}
    if results_file is not None:
        candidate = Path(results_file)
        history = candidate if candidate.name == NODE_HISTORY_FILENAME else candidate.with_name(NODE_HISTORY_FILENAME)
        if history.is_file():
            return _load_node_history_by_section(history)
    return {}


def section_history_for_graph(
    graph_file: Path,
    graph_root: Path,
    *,
    source: str | None = None,
    version: str | None = None,
) -> dict[str, list[AgentReasoningMessage]]:
    """Section history (node interactions) of a graph, keyed by section source id.

    ``source`` / ``version`` keep only sections of that source and/or edition,
    the same filter the Source Viewer applies when an edition is selected.
    """
    history = _load_reasoning_by_section(None, graph_file=graph_file, graph_root=graph_root)
    wanted_source = str(source or "").strip()
    wanted_version = str(version or "").strip()
    if not wanted_source and not wanted_version:
        return history
    filtered: dict[str, list[AgentReasoningMessage]] = {}
    for source_id, messages in history.items():
        parsed = parse_source_id(source_id)
        if parsed is None:
            continue
        name, edition, _index = parsed
        if wanted_source and name != wanted_source:
            continue
        if wanted_version and edition != wanted_version:
            continue
        filtered[source_id] = messages
    return filtered


def _versions_from_run_citations(run_dir: Path) -> dict[str, str]:
    from literature.packages import version_sort_key

    ids: list[str] = []
    history = run_dir / NODE_HISTORY_FILENAME
    if history.is_file():
        try:
            payload = json.loads(history.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        events = payload.get("events") if isinstance(payload, dict) else None
        if isinstance(events, list):
            for event in events:
                if isinstance(event, dict):
                    ids.extend(str(item) for item in (event.get("sources") or []))

    found: dict[str, set[str]] = {}
    for source_id in ids:
        parsed = parse_source_id(source_id)
        if parsed is None:
            continue
        name, version, _index = parsed
        found.setdefault(name, set()).add(version)
    return {
        name: max(versions, key=version_sort_key)
        for name, versions in found.items()
    }


def versions_used_by_graph(graph_file: Path | None, graph_root: Path | None) -> dict[str, str]:
    """Per-file versions frozen on a graph run (catalog, else citations)."""
    if graph_file is None or graph_root is None:
        return {}
    from graph_building.corpus import load_parent_catalog

    run_dir = run_directory_for_graph(graph_file, graph_root)
    catalog = load_parent_catalog(run_dir)
    used: dict[str, str] = {}
    if catalog:
        for row in catalog.get("files") or []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip()
            version = str(row.get("latest_version") or "").strip()
            if name and version:
                used[name] = version
    if used:
        return used
    return _versions_from_run_citations(run_dir)


def _display_version(item: Any, graph_versions: dict[str, str]) -> str:
    used = graph_versions.get(item.name)
    if used and used in item.versions:
        return used
    return item.latest_version


def _load_section_index(index_path: Path) -> list[BookIndexEntry]:
    if not index_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Section index not found: {index_path}",
        )

    entries: list[BookIndexEntry] = []
    with index_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                title, index_text = stripped.rsplit(" ", 1)
                entries.append(BookIndexEntry(title=title, index=int(index_text)))
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Invalid section index line {line_number}: {stripped}",
                ) from exc

    return entries


def get_book_payload(
    documents_root: Path,
    documents_filename: str,
    graph_root: Path,
    results_path: str | None,
    graph_relative_path: str | None = None,
    scope: str = "all",
) -> BookResponse:
    """Book payload for the Source Viewer.

    ``scope="all"`` lists every source in the corpus (all stored editions).
    ``scope="graph"`` lists only the sources and editions the graph at
    ``graph_relative_path`` was built from (see :mod:`app.graph_sources`);
    with no valid graph it returns no documents and ``graph_loaded=False``.
    """
    graph_file: Path | None = None
    if graph_relative_path:
        try:
            graph_file = validate_graph_path(graph_relative_path, graph_root)
        except HTTPException:
            graph_file = None

    graph_scope = scope == "graph"
    used_by_name: dict[str, Any] = {}
    options_by_name: dict[str, list[BookVersionOption]] = {}
    graph_source_entries: list[GraphSourceEntry] = []
    graph_basis: list[str] = []
    if graph_scope:
        if graph_file is None:
            return BookResponse(
                documents_path=str(documents_root),
                scope="graph",
                graph_loaded=False,
            )
        from app.graph_sources import sources_for_graph_file

        used = sources_for_graph_file(graph_file, graph_root, documents_root)
        used_by_name = used.by_name()
        graph_basis = list(used.basis)
        graph_source_entries = [
            GraphSourceEntry(
                name=item.name,
                versions=list(item.versions),
                primary_version=item.primary_version,
                version_details=[
                    BookVersionOption(**detail.to_json()) for detail in item.version_details
                ],
            )
            for item in used.sources
        ]
        options_by_name = {
            entry.name: entry.version_details for entry in graph_source_entries
        }

    reasoning_by_section = _load_reasoning_by_section(
        _results_path(graph_root, results_path),
        graph_file=graph_file,
        graph_root=graph_root if graph_file is not None else None,
    )
    corpus = scan_corpus(documents_root)
    graph_versions = versions_used_by_graph(
        graph_file,
        graph_root if graph_file is not None else None,
    )
    documents: list[BookFile] = []
    all_sections: list[BookSection] = []
    index_entries: list[BookIndexEntry] = []
    missing: list[str] = []

    if graph_scope:
        on_disk = {item.name: set(item.versions) for item in corpus}
        for name, used_source in used_by_name.items():
            for version in used_source.versions:
                if version not in on_disk.get(name, set()):
                    missing.append(f"{name}/{version}")

    for item in corpus:
        item_versions = list(item.versions)
        if graph_scope:
            used_source = used_by_name.get(item.name)
            if used_source is None:
                continue
            item_versions = [v for v in item.versions if v in used_source.versions]
            if not item_versions:
                continue
        sections_by_version: dict[str, list[BookSection]] = {}
        for version in item_versions:
            rows = load_jsonl(item.jsonl_for_version(version), item.name, version)
            version_sections: list[BookSection] = []
            for row in rows:
                metadata = row.get("metadata") or {}
                source_id = str(metadata.get("source_id") or "")
                section = BookSection(
                    metadata=BookSectionMetadata(
                        index=int(metadata.get("index", len(version_sections))),
                        heading_level=int(metadata.get("heading_level", 1) or 1),
                        title=str(metadata.get("title", "Untitled")),
                        start_page=metadata.get("start_page"),
                        heading_path=str(metadata.get("heading_path", "")),
                        chunk_type=str(metadata.get("chunk_type", "")),
                        source_id=source_id,
                        file_name=item.name,
                        version=version,
                        virtual_path=item.virtual_path,
                    ),
                    page_content=str(row.get("page_content", "")),
                    agent_reasoning=reasoning_by_section.get(source_id, []),
                )
                version_sections.append(section)
            sections_by_version[version] = version_sections

        if graph_scope:
            primary = used_by_name[item.name].primary_version
            display_version = primary if primary in item_versions else item_versions[-1]
        else:
            display_version = _display_version(item, graph_versions)
        file_sections = sections_by_version.get(display_version, [])
        all_sections.extend(file_sections)
        for section in file_sections:
            index_entries.append(
                BookIndexEntry(title=section.metadata.title, index=section.metadata.index)
            )
        references_by_version = {
            version: load_or_build_reference_index(
                item.name,
                version,
                version_sections,
                item.jsonl_for_version(version),
            )
            for version, version_sections in sections_by_version.items()
        }
        documents.append(
            BookFile(
                file_name=item.name,
                version=display_version,
                virtual_path=item.virtual_path,
                versions=item_versions,
                sections=file_sections,
                sections_by_version=sections_by_version,
                references_by_version=references_by_version,
                version_options=options_by_name.get(item.name, []),
                original_format=original_format(documents_root / item.name),
            )
        )

    return BookResponse(
        documents_path=str(documents_root),
        index_path="",
        sections=all_sections,
        section_index=index_entries,
        documents=documents,
        scope="graph" if graph_scope else "all",
        graph_loaded=True if graph_scope else None,
        graph_sources=graph_source_entries,
        graph_sources_basis=graph_basis,
        missing_sources=missing,
    )


def _book_file_for_version(
    *,
    file_name: str,
    version: str,
    jsonl_path: Path,
    documents_root: Path,
    virtual_path: str = "",
) -> BookFile:
    from app.literature import load_jsonl

    rows = load_jsonl(jsonl_path, file_name, version)
    sections: list[BookSection] = []
    for row in rows:
        metadata = row.get("metadata") or {}
        source_id = str(metadata.get("source_id") or "")
        sections.append(
            BookSection(
                metadata=BookSectionMetadata(
                    index=int(metadata.get("index", len(sections))),
                    heading_level=int(metadata.get("heading_level", 1) or 1),
                    title=str(metadata.get("title", "Untitled")),
                    start_page=metadata.get("start_page"),
                    heading_path=str(metadata.get("heading_path", "")),
                    chunk_type=str(metadata.get("chunk_type", "")),
                    source_id=source_id,
                    file_name=file_name,
                    version=version,
                    virtual_path=virtual_path or str(metadata.get("virtual_path") or ""),
                ),
                page_content=str(row.get("page_content", "")),
            )
        )
    return BookFile(
        file_name=file_name,
        version=version,
        virtual_path=virtual_path or f"data/{file_name}",
        versions=[version],
        sections=sections,
        sections_by_version={version: sections},
        original_format=original_format(documents_root / file_name),
    )


def get_run_selected_book(run_folder: Path) -> BookResponse:
    """Every source and section selected for a builder run (Select Sources)."""
    from graph_building.source_selection import load_source_selection
    from graph_building.paths import SOURCE_CATALOG_FILENAME, SOURCE_SELECTION_FILENAME

    root = Path(run_folder)
    catalog: dict[str, Any] = {}
    catalog_path = root / SOURCE_CATALOG_FILENAME
    if catalog_path.is_file():
        try:
            loaded = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            loaded = {}
        if isinstance(loaded, dict):
            catalog = loaded
    documents_root = Path(str(catalog.get("documents_root") or ""))
    selection = load_source_selection(root / SOURCE_SELECTION_FILENAME)
    enabled = selection.names
    selected_versions = {name: selection.versions_of(name)[-1] for name in enabled}
    files_raw = catalog.get("files") if isinstance(catalog.get("files"), list) else []
    documents: list[BookFile] = []
    all_sections: list[BookSection] = []
    index_entries: list[BookIndexEntry] = []
    for raw in files_raw:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        if enabled is not None and name not in enabled:
            continue
        version = str(
            selected_versions.get(name) or raw.get("latest_version") or raw.get("version") or ""
        ).strip()
        if not version:
            continue
        jsonl = Path(str(raw.get("jsonl_path") or ""))
        if jsonl.name and jsonl.parent.name != version:
            jsonl = jsonl.parent.parent / version / jsonl.name
        if not jsonl.is_file() and documents_root:
            jsonl = documents_root / name / "generated_documents" / version / "book_documents.jsonl"
        book_file = _book_file_for_version(
            file_name=name,
            version=version,
            jsonl_path=jsonl,
            documents_root=documents_root if documents_root else jsonl.parent,
            virtual_path=str(raw.get("virtual_path") or ""),
        )
        allowed = selection.allowed(name, version)
        book_file = book_file.model_copy(
            update={"sections": [item for item in book_file.sections if item.metadata.index in allowed]}
        )
        documents.append(book_file)
        all_sections.extend(book_file.sections)
        for section in book_file.sections:
            index_entries.append(
                BookIndexEntry(title=section.metadata.title, index=section.metadata.index)
            )
    return BookResponse(
        documents_path=str(documents_root),
        index_path="",
        sections=all_sections,
        section_index=index_entries,
        documents=documents,
        scope="selection",
        graph_loaded=None,
    )
