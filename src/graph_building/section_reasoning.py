"""Source Coverage heatmap: graph writes per section from node_history.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from graph_building.paths import BOOK_DOCUMENTS_FILENAME
from graph_building.sources import coerce_sources, is_builtin_source, parse_source_id


def _jsonl_for_version(jsonl: str, version: str, *, file_name: str, documents_root: Path) -> Path:
    fallback = documents_root / file_name / "generated_documents" / version / BOOK_DOCUMENTS_FILENAME
    if not jsonl:
        return fallback
    jsonl_path = Path(jsonl)
    if version and jsonl_path.parent.name != version:
        return jsonl_path.parent.parent / version / jsonl_path.name
    return jsonl_path


def _versions_for_file(
    *,
    selected: str,
    catalog_versions: list[str],
    write_versions: set[str],
    version_key,
) -> list[str]:
    versions = set(write_versions)
    if selected:
        versions.add(selected)
    elif catalog_versions:
        versions.add(catalog_versions[-1])
    return sorted(versions, key=version_key)


def _graph_for_heatmap(run_path: Path, graph: Any | None) -> Any | None:
    if graph is not None:
        return graph
    from graph_building.run_state import peek_run_state

    state = peek_run_state(run_path)
    if state is not None:
        live = state._graph_value()
        if live is not None:
            return live
    try:
        from graph_building.run_files import resolve_graph_file
        from graph_building.graph_saving import load_graphml

        return load_graphml(resolve_graph_file(Path(run_path)))
    except Exception:
        return None


def _node_fields(run_path: Path, graph: Any | None = None) -> dict[str, dict[str, str]]:
    graph = _graph_for_heatmap(run_path, graph)
    if graph is None:
        return {}
    out: dict[str, dict[str, str]] = {}
    for node_id, attrs in graph.nodes(data=True):
        data = attrs if isinstance(attrs, dict) else {}
        out[str(node_id)] = {
            "formula": str(data.get("formula") or "").strip(),
            "text": str(data.get("text") or "").strip(),
            "description": str(data.get("description") or "").strip(),
        }
    return out


def _write_from_event(event: dict[str, Any], node_fields: dict[str, dict[str, str]]) -> dict[str, Any]:
    node = str(event.get("node") or "")
    fields = node_fields.get(node) or {}
    return {
        "event_id": str(event.get("event_id") or ""),
        "op": str(event.get("op") or ""),
        "at": str(event.get("at") or ""),
        "node_name": node,
        "formula": fields.get("formula") or "",
        "text": fields.get("text") or "",
        "thoughts": str(event.get("thoughts") or "").strip(),
        "description": fields.get("description") or "",
    }


def _history_payload(run_path: Path) -> dict[str, Any]:
    from graph_building.run_state import NODE_HISTORY_STORE, peek_run_state, thaw

    state = peek_run_state(run_path)
    if state is not None:
        payload = thaw(state.read().store(NODE_HISTORY_STORE))
        return payload if isinstance(payload, dict) else {}
    try:
        from graph_building.run_files import current_state, read_run_json

        cs = current_state(Path(run_path))
        if cs is None or "node_history" not in cs.files:
            return {}
        raw = read_run_json(
            cs.files["node_history"],
            run_dir=Path(run_path),
            store_name="node_history",
        )
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError, FileNotFoundError):
        return {}


def _writes_by_source(
    run_path: Path,
    graph: Any | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, set[str]]]:
    writes_by_id: dict[str, list[dict[str, Any]]] = {}
    write_versions: dict[str, set[str]] = {}
    payload = _history_payload(run_path)
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        return writes_by_id, write_versions
    node_fields = _node_fields(run_path, graph)
    for event in events:
        if not isinstance(event, dict):
            continue
        write = _write_from_event(event, node_fields)
        for source_id in coerce_sources(event.get("sources")):
            if is_builtin_source(source_id):
                continue
            writes_by_id.setdefault(source_id, []).append(write)
            parsed = parse_source_id(source_id)
            if parsed:
                write_versions.setdefault(parsed[0], set()).add(parsed[1])
    return writes_by_id, write_versions


def _sections_for_version(
    *,
    file_name: str,
    version: str,
    documents: list[Any],
    writes_by_id: dict[str, list[dict[str, Any]]],
    titles_by_id: dict[str, str],
) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    seen: set[str] = set()
    for document in documents:
        source_id = str(document.metadata.get("source_id") or "")
        writes = writes_by_id.get(source_id, [])
        title = str(document.metadata.get("title") or titles_by_id.get(source_id) or "")
        try:
            index = int(document.metadata.get("index", 0))
        except (TypeError, ValueError):
            index = 0
        sections.append(
            {
                "index": index,
                "title": title,
                "source_id": source_id,
                "write_count": len(writes),
                "writes": writes,
            }
        )
        if source_id:
            seen.add(source_id)
    extras: list[dict[str, Any]] = []
    for source_id, writes in writes_by_id.items():
        if not writes or source_id in seen:
            continue
        parsed = parse_source_id(source_id)
        if parsed is None or parsed[0] != file_name or parsed[1] != version:
            continue
        extras.append(
            {
                "index": parsed[2] if parsed else 0,
                "title": titles_by_id.get(source_id, ""),
                "source_id": source_id,
                "write_count": len(writes),
                "writes": writes,
            }
        )
    extras.sort(key=lambda row: int(row["index"]))
    sections.extend(extras)
    return sections


def section_visit_heatmap(run_path: Path, graph: Any | None = None) -> list[dict[str, Any]]:
    """Per-source, per-version section cells with graph-write counts."""
    from graph_building.corpus import _version_key, load_jsonl_sections
    from graph_building.source_selection import SelectionError, load_source_selection
    from graph_building.paths import SOURCE_CATALOG_FILENAME, SOURCE_SELECTION_FILENAME

    root = Path(run_path)
    writes_by_id, write_versions = _writes_by_source(root, graph)
    titles_by_id: dict[str, str] = {}

    catalog_path = root / SOURCE_CATALOG_FILENAME
    if not catalog_path.is_file():
        return []
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    documents_root = Path(str(catalog.get("documents_root") or ""))
    try:
        selection = load_source_selection(root / SOURCE_SELECTION_FILENAME)
    except SelectionError:
        # A run from before the allow-list: its editions come from its catalog below.
        selected_versions: dict[str, str] = {}
    else:
        selected_versions = {
            name: max(selection.versions_of(name), key=_version_key) for name in selection.names
        }
    files_out: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    def emit_file(name: str, version: str, jsonl: str) -> None:
        jsonl_path = _jsonl_for_version(
            jsonl, version, file_name=name, documents_root=documents_root,
        )
        documents = load_jsonl_sections(jsonl_path, file_name=name, version=version)
        files_out.append(
            {
                "file_name": name,
                "version": version,
                "sections": _sections_for_version(
                    file_name=name,
                    version=version,
                    documents=documents,
                    writes_by_id=writes_by_id,
                    titles_by_id=titles_by_id,
                ),
            }
        )

    for item in catalog.get("files") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        seen_names.add(name)
        catalog_versions = [str(value) for value in (item.get("versions") or []) if str(value).strip()]
        selected = str(selected_versions.get(name) or item.get("latest_version") or "").strip()
        jsonl = str(item.get("jsonl_path") or "")
        for version in _versions_for_file(
            selected=selected,
            catalog_versions=catalog_versions,
            write_versions=write_versions.get(name, set()),
            version_key=_version_key,
        ):
            emit_file(name, version, jsonl)

    leftover = [name for name in write_versions if name not in seen_names]
    leftover.sort(key=str.lower)
    for name in leftover:
        for version in sorted(write_versions[name], key=_version_key):
            emit_file(name, version, "")
    return files_out
