"""HTTP helpers for typed wiki pages (STA-171 / W2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
from fastapi import HTTPException, status

from app.config import settings
from app.graph_service import validate_graph_path
from reasoning.generated_text import present_wiki_page
from reasoning.wiki_index import build_wiki_index
from reasoning.wiki_pages import WikiPageNotFound, build_page


def get_wiki_index(
    *,
    graph: str = "",
    session: str = "",
) -> list[dict[str, Any]]:
    relative = str(graph or "").strip()
    if not relative:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="graph is required")
    graph_file = validate_graph_path(relative, settings.graph_root_resolved)
    nx_graph = _load_graph(graph_file)
    stages = None
    case = None
    patient_values = None
    signal_id = ""
    context_tabs = None
    session_id = str(session or "").strip()
    if session_id:
        from app.case_session import get_case_session

        case_session = get_case_session(session_id)
        stages = case_session.stages
        case = case_session.case if isinstance(case_session.case, dict) else None
        patient_values = case_session.patient_values
        signal_id = str(case_session.signal_id or "")
        context_tabs = list(case_session.context_tabs)
    return build_wiki_index(
        nx_graph,
        case=case,
        stages=stages,
        patient_values=patient_values,
        signal_id=signal_id,
        context_tabs=context_tabs,
    )


def get_wiki_page(
    page_type: str,
    node_id: str,
    *,
    graph: str = "",
    run: str = "",
    session: str = "",
    audience: str = "clinician",
) -> dict[str, Any]:
    relative = str(graph or "").strip()
    if not relative:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="graph is required")
    graph_file = validate_graph_path(relative, settings.graph_root_resolved)
    nx_graph = _load_graph(graph_file)
    try:
        mtime = float(graph_file.stat().st_mtime)
    except OSError:
        mtime = None
    run_dir = _run_dir(run) if str(run or "").strip() else None
    context_tabs = None
    context_unavailable = False
    missing_context = False
    mapping = None
    context_error = ""
    evidence = None
    session_id = str(session or "").strip()
    if session_id:
        from app.case_session import get_case_session

        case_session = get_case_session(session_id)
        context_tabs = list(case_session.context_tabs)
        context_row = case_session.stages.get("context") or {}
        context_unavailable = str(context_row.get("state") or "") == "error"
        missing_context = bool(getattr(case_session, "patient_context_missing", False))
        mapping = _session_mapping(case_session)
        context_error = _session_context_error(case_session) if context_unavailable else ""
        if _is_patient_context_index(page_type, node_id):
            evidence = _session_evidence(case_session)
    try:
        page = build_page(
            page_type,
            node_id,
            graph=nx_graph,
            run_dir=run_dir,
            graph_path=relative,
            graph_mtime=mtime,
            context_tabs=context_tabs,
            context_unavailable=context_unavailable,
            missing_context=missing_context,
            mapping=mapping,
            context_error=context_error,
        )
        if evidence:
            from app.patient_context_evidence import attach_patient_evidence

            page = attach_patient_evidence(page, evidence)
        return present_wiki_page(page, audience=audience)
    except WikiPageNotFound as exc:
        detail = exc.as_detail()
        if not detail.get("type"):
            detail["type"] = str(page_type or "").strip()
        if not detail.get("id"):
            detail["id"] = str(node_id or "").strip()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail) from exc


def _load_graph(graph_file: Path) -> nx.DiGraph:
    try:
        graph = nx.read_graphml(graph_file)
        from graph_building.retired_builtins import drop_retired_builtins

        drop_retired_builtins(graph)
        return graph
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Graph not found") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Graph parse error: {exc}",
        ) from exc


def _is_patient_context_index(page_type: str, node_id: str) -> bool:
    kind = str(page_type or "").strip().lower().replace("-", "_")
    ident = str(node_id or "").strip() or "index"
    return kind in {"patient_context", "patient context"} and ident == "index"


def _session_evidence(case_session: Any) -> list[dict[str, Any]]:
    from app.config import settings
    from app.patient_context_evidence import load_patient_context_evidence

    try:
        return load_patient_context_evidence(
            graph_path=str(getattr(case_session, "graph_path", "") or ""),
            patient_id=str(getattr(case_session, "patient_id", "") or ""),
            signal_id=str(getattr(case_session, "signal_id", "") or ""),
            signal_root=settings.signal_root_resolved,
            uploaded_root=settings.uploaded_signal_root_resolved,
        )
    except Exception:
        return []


def _session_mapping(case_session: Any) -> list[dict[str, Any]]:
    from app.patient_assignment_cache import load_assignment_cache

    cached = load_assignment_cache(
        str(getattr(case_session, "graph_path", "") or ""),
        str(getattr(case_session, "patient_id", "") or ""),
        str(getattr(case_session, "signal_id", "") or ""),
    )
    rows = cached.get("assignments") if isinstance(cached, dict) else None
    if isinstance(rows, list):
        return [dict(item) for item in rows if isinstance(item, dict)]
    fields: list[dict[str, Any]] = []
    values = getattr(case_session, "patient_values", None)
    if isinstance(values, dict):
        for key, value in values.items():
            name = str(key or "").strip()
            if name:
                fields.append({"node_name": name, "value": value, "quotes": []})
    return fields


def _session_context_error(case_session: Any) -> str:
    from app.case_session import format_context_error_line

    row = getattr(case_session, "stages", {}).get("context") or {}
    detail = row.get("detail") if isinstance(row, dict) else None
    error = ""
    notice = getattr(case_session, "model_unreachable_notice", None)
    if isinstance(detail, dict):
        error = str(detail.get("error") or "").strip()
        if detail.get("model_unreachable_notice"):
            notice = detail.get("model_unreachable_notice")
    if error:
        return error
    return format_context_error_line(notice=notice)


def _run_dir(run: str) -> Path:
    from app.reasoning_service import _run_dir_for_path

    return _run_dir_for_path(run)
