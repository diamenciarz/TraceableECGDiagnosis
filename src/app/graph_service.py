import ast
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from app.models import GraphEdge, GraphMeta, GraphNode, GraphResponse, NodeHistoryEvent
from graph_building.node_history import viewer_history_events

NODE_INTERNAL_KEYS = {"label", "type", "sources", "id", "Name", "name"}
EDGE_INTERNAL_KEYS = {
    "id",
    "source",
    "target",
    "from",
    "to",
    "relation",
    "sources",
    "operator",
    "number",
    "value",
    "compare_to",
    "qualifier",
}


from graph_building.run_files import current_state, labelled_state, parse_run_ref
from ecgpipeline.paths import GRAPH_BUILDING_ROOT
from graph_building.paths import GRAPH_NAME

ARCHIVIZED_RUNS_V2_DIR = GRAPH_BUILDING_ROOT / "archivized_runs_v2"
ARCHIVIZED_GRAPH_PREFIX = "archivized_runs_v2/"
ARCHIVIZED_RUNS_NAME = "archivized_runs"


def _refuse_unconfined_graph_path(relative_path: str, graph_root: Path) -> None:
    """Refuse rooted, UNC, drive, and ``..`` text before joining it onto the root."""
    import os
    from pathlib import PurePosixPath, PureWindowsPath

    from app.folder_confine import refuse_unconfined
    from ecgpipeline.portable_paths import InvalidFolderPath, OutsideFolderPath, whole_string_invalid

    text = str(relative_path or "")
    flavour = PureWindowsPath if os.name == "nt" else PurePosixPath
    folded = text.replace("\\", "/") if flavour is PurePosixPath else text
    drive = len(text) > 1 and text[0].isalpha() and text[1] == ":"
    disguised = flavour is PurePosixPath and (text.startswith("\\") or drive)
    absolute = disguised or whole_string_invalid(text, flavour) or flavour(folded).is_absolute()
    if absolute:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Absolute paths are not allowed",
        )
    try:
        refuse_unconfined(text, [graph_root], base=graph_root)
    except OutsideFolderPath as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Path escapes graph root"
        ) from exc
    except InvalidFolderPath as exc:
        detail = "Path escapes graph root" if ".." in folded.split("/") else "Invalid path"
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail) from exc


def validate_graph_path(relative_path: str, graph_root: Path) -> Path:
    if not relative_path or relative_path.strip() == "":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid path"
        )

    _refuse_unconfined_graph_path(relative_path, graph_root)

    requested = Path(relative_path)
    if requested.is_absolute():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Absolute paths are not allowed",
        )

    if requested.suffix.lower() != ".graphml":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .graphml files are allowed",
        )

    requested_posix = requested.as_posix()
    if requested_posix.startswith(ARCHIVIZED_GRAPH_PREFIX):
        archive_root = ARCHIVIZED_RUNS_V2_DIR.resolve()
        if not archive_root.is_dir():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Graph not found"
            )
        resolved = (archive_root / requested_posix[len(ARCHIVIZED_GRAPH_PREFIX) :]).resolve()
        if archive_root not in resolved.parents and resolved != archive_root:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Path escapes graph root"
            )
    else:
        resolved = (graph_root / requested).resolve()
        root = graph_root.resolve()
        if root not in resolved.parents and resolved != root:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Path escapes graph root"
            )

    if resolved.exists():
        return resolved
    if requested_posix.startswith(ARCHIVIZED_GRAPH_PREFIX):
        run_rel, label = parse_run_ref(requested_posix[len(ARCHIVIZED_GRAPH_PREFIX) :])
        run_dir = archive_root / run_rel
    else:
        run_rel, label = parse_run_ref(requested_posix)
        run_dir = graph_root / run_rel
    try:
        cs = labelled_state(run_dir, label) if label else current_state(run_dir)
    except OSError:
        cs = None
    if cs is not None and "graph" in cs.files:
        return cs.files["graph"]
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail="Graph not found"
    )


def _under_archivized_runs(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return any(part.name == ARCHIVIZED_RUNS_NAME for part in (resolved, *resolved.parents))


def _iter_listed_graphs(root: Path, *, prefix: str = "") -> Iterator[tuple[str, Path]]:
    """Yield ``(listed relative path, file or run dir the list used)``."""
    if not root.is_dir():
        return
    for child in sorted(root.iterdir()):
        if child.is_file() and child.suffix.lower() == ".graphml":
            yield f"{prefix}{child.name}", child
            continue
        if not child.is_dir():
            continue
        cs = current_state(child)
        if cs is None or "graph" not in cs.files:
            continue
        yield f"{prefix}{child.name}/{GRAPH_NAME}", child


def list_graphs(graph_root: Path) -> list[str]:
    listed = [relative for relative, _target in _iter_listed_graphs(graph_root)]
    listed.extend(
        relative
        for relative, _target in _iter_listed_graphs(
            ARCHIVIZED_RUNS_V2_DIR, prefix=ARCHIVIZED_GRAPH_PREFIX
        )
    )
    ordered = sorted(listed)
    try:
        from app.kb_identity import kb_hash_for_graph
    except Exception:
        return ordered
    for relative in ordered:
        try:
            resolved = validate_graph_path(relative, graph_root)
        except Exception:
            continue
        try:
            kb_hash_for_graph(resolved)
        except Exception:
            continue
    return ordered


def find_listed_graph(relative_path: str, graph_root: Path) -> Path:
    """Return the file or run directory ``list_graphs`` used for this path."""
    cleaned = str(relative_path or "").strip().replace("\\", "/")
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid path"
        )
    for relative, target in (
        *_iter_listed_graphs(graph_root),
        *_iter_listed_graphs(ARCHIVIZED_RUNS_V2_DIR, prefix=ARCHIVIZED_GRAPH_PREFIX),
    ):
        if relative != cleaned:
            continue
        if _under_archivized_runs(target):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Archived knowledge bases cannot be deleted.",
            )
        try:
            resolved = target.resolve()
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Graph not found"
            ) from exc
        allowed = {graph_root.resolve(), ARCHIVIZED_RUNS_V2_DIR.resolve()}
        if not any(root == resolved or root in resolved.parents for root in allowed):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Path escapes graph root"
            )
        return target
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Graph not found")


def remove_listed_graph(relative_path: str, graph_root: Path) -> None:
    """Delete the file or run directory ``list_graphs`` used for this path.

    Never touches ``data/graph_building/archivized_runs``.
    """
    target = find_listed_graph(relative_path, graph_root)
    if target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)


def _decode_attr(value: Any) -> Any:
    if isinstance(value, (int, float, bool, list, dict)) or value is None:
        return value

    if isinstance(value, str):
        trimmed = value.strip()
        if trimmed == "":
            return ""
        if trimmed.lower() in {"true", "false"}:
            return trimmed.lower() == "true"
        if trimmed.isdigit() or (trimmed.startswith("-") and trimmed[1:].isdigit()):
            try:
                return int(trimmed)
            except ValueError:
                pass
        try:
            return float(trimmed)
        except ValueError:
            pass

        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(trimmed)
                if isinstance(parsed, (list, dict, tuple, int, float, bool)):
                    return parsed
            except Exception:
                continue

    return value


def _normalize_sources(raw_sources: Any) -> list[str]:
    decoded = _decode_attr(raw_sources)

    if decoded is None:
        return []

    if isinstance(decoded, (list, tuple, set)):
        return [str(item) for item in decoded]

    if isinstance(decoded, str):
        text = decoded.strip()
        if not text:
            return []
        if "," in text:
            return [token.strip() for token in text.split(",") if token.strip()]
        return [text]

    return [str(decoded)]


def _safe_label(node_id: str, data: dict[str, Any]) -> str:
    """Canvas title: GraphML ``Name`` when present, else a string ``name``/``label``, else the id."""
    for key in ("Name", "name"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    label = data.get("label")
    if isinstance(label, str) and label.strip():
        return label.strip()
    return str(node_id)


def load_and_normalize_graph(graph_path: Path, relative_path: str) -> GraphResponse:
    import networkx as nx

    try:
        graph = nx.read_graphml(graph_path)
        from graph_building.retired_builtins import drop_retired_builtins

        drop_retired_builtins(graph)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Graph not found"
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Graph parse error: {exc}",
        )

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    source_to_nodes: dict[str, list[str]] = {}
    source_to_edges: dict[str, list[str]] = {}

    for raw_node_id, raw_data in graph.nodes(data=True):
        node_id = str(raw_node_id)
        data = {key: _decode_attr(value) for key, value in raw_data.items()}
        node_type = str(data.get("type") or "unknown")
        node_sources = _normalize_sources(data.get("sources"))
        attrs = {
            key: value for key, value in data.items() if key not in NODE_INTERNAL_KEYS
        }

        node = GraphNode(
            id=node_id,
            label=_safe_label(node_id, data),
            type=node_type,
            sources=node_sources,
            attrs=attrs,
        )
        nodes.append(node)

        for src in node_sources:
            source_to_nodes.setdefault(src, []).append(node_id)

    for idx, (u, v, raw_data) in enumerate(graph.edges(data=True)):
        data = {key: _decode_attr(value) for key, value in raw_data.items()}

        edge_id = str(data.get("id") or f"{u}->{v}#{idx}")
        relation = data.get("relation")
        sources = _normalize_sources(data.get("sources"))
        number = data.get("number", data.get("value"))
        attrs = {
            key: value for key, value in data.items() if key not in EDGE_INTERNAL_KEYS
        }

        edge = GraphEdge(
            id=edge_id,
            **{"from": str(u), "to": str(v)},
            relation=None if relation is None else str(relation),
            sources=sources,
            operator=(
                None if data.get("operator") is None else str(data.get("operator"))
            ),
            number=number,
            compare_to=data.get("compare_to"),
            qualifier=(
                None if data.get("qualifier") is None else str(data.get("qualifier"))
            ),
            attrs=attrs,
        )
        edges.append(edge)

        for src in sources:
            source_to_edges.setdefault(src, []).append(edge_id)

    meta = GraphMeta(path=relative_path, node_count=len(nodes), edge_count=len(edges))
    history_events: list[NodeHistoryEvent] = []
    run_dir = graph_path.parent.parent if graph_path.parent.name == "state" else graph_path.parent
    payload: dict[str, Any] = {}
    cs = current_state(run_dir)
    if cs is not None and "node_history" in cs.files:
        try:
            from graph_building.run_files import read_run_json

            raw = read_run_json(
                cs.files["node_history"],
                run_dir=run_dir,
                store_name="node_history",
            )
            if isinstance(raw, dict):
                payload = raw
        except (OSError, json.JSONDecodeError):
            payload = {}
    if payload:
        for event in viewer_history_events(payload):
            if not isinstance(event, dict):
                continue
            sources = [str(item) for item in (event.get("sources") or [])]
            history_events.append(
                NodeHistoryEvent(
                    event_id=str(event.get("event_id") or ""),
                    op=str(event.get("op") or ""),
                    node=str(event.get("node") or ""),
                    tool=str(event.get("tool") or ""),
                    at=str(event.get("at") or ""),
                    agent=str(event.get("agent") or ""),
                    thoughts=str(event.get("thoughts") or ""),
                    quotes=event.get("quotes") if isinstance(event.get("quotes"), list) else [],
                    sources=sources,
                    details=event.get("details") if isinstance(event.get("details"), dict) else {},
                    from_visits=[],
                )
            )
    return GraphResponse(
        meta=meta,
        nodes=nodes,
        edges=edges,
        source_to_nodes=source_to_nodes,
        source_to_edges=source_to_edges,
        node_history=history_events,
    )
