import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Body, HTTPException, Query, status

from app.book_diff import compute_book_diff_cached
from app.book_service import (
    get_book_payload,
    section_history_for_graph,
)
from app.graph_sources import graph_sources
from app.config import settings
from app.exceptions import log_and_raise_http
from app.active_kb import (
    delete_knowledge_base,
    resolve_active_kb,
    save_active_kb,
)
from app.graph_service import (
    list_graphs,
    load_and_normalize_graph,
    validate_graph_path,
)
from app.models import (
    BookDiffRequest,
    ActiveKbUpdate,
)
from app.source_service import get_sources_payload
from ecgpipeline.llm_settings import (
    CatalogFetchError,
    fetch_model_catalog,
    get_source_vision_model,
    list_vision_models,
    save_llm_settings,
    set_source_vision_model,
    settings_status,
)

router = APIRouter()


@router.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/api/graphs")
def get_graphs() -> dict[str, list[str]]:
    return {"graphs": list_graphs(settings.graph_root_resolved)}


@router.get("/api/active-kb")
def get_active_kb() -> dict[str, str]:
    try:
        return resolve_active_kb(settings.graph_root_resolved)
    except Exception as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/active-kb",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load active KB: {exc}",
        )


@router.post("/api/active-kb")
def post_active_kb(payload: ActiveKbUpdate = Body(...)) -> dict[str, str]:
    try:
        return save_active_kb(payload.path, settings.graph_root_resolved)
    except HTTPException:
        raise
    except Exception as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/active-kb",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save active KB: {exc}",
        )


@router.delete("/api/graphs")
def delete_graph(
    path: str = Query(..., description="Path relative to GRAPH_ROOT"),
) -> dict[str, Any]:
    from app.tree_delete import TreeBusy

    try:
        return delete_knowledge_base(path, settings.graph_root_resolved)
    except (HTTPException, TreeBusy):
        raise
    except Exception as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/graphs",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete knowledge base: {exc}",
        )


@router.get("/api/graphs/stamp")
def get_graph_stamp(path: str = Query(..., description="Path relative to GRAPH_ROOT")) -> dict[str, str]:
    from app.kb_identity import kb_hash_for_graph, scripts_hash_for_graph

    graph_path = validate_graph_path(path, settings.graph_root_resolved)
    return {
        "kb_hash": kb_hash_for_graph(graph_path),
        "scripts_hash": scripts_hash_for_graph(graph_path),
    }


@router.get("/api/graph")
def get_graph(
    path: str | None = Query(None, description="Path relative to GRAPH_ROOT")
):
    if not path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No graph path provided. Pass ?path=...",
        )
    effective_path = path

    graph_path = validate_graph_path(effective_path, settings.graph_root_resolved)
    return load_and_normalize_graph(graph_path, effective_path)


@router.get("/api/llm-settings")
def get_llm_settings() -> dict:
    return settings_status()


@router.put("/api/llm-settings")
def put_llm_settings(payload: dict = Body(...)) -> dict:
    try:
        save_llm_settings(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return settings_status()


@router.post("/api/llm-models")
def post_llm_models(payload: dict | None = Body(default=None)) -> dict:
    body = payload if isinstance(payload, dict) else {}
    try:
        return fetch_model_catalog(
            provider=body.get("provider"),
            base_url=body.get("base_url"),
            api_key=body.get("api_key"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CatalogFetchError as exc:
        raise HTTPException(status_code=502, detail=exc.payload) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/api/llm-vision-models")
def get_llm_vision_models(refresh: bool = Query(False)) -> dict:
    """Image models for source_vision.

    OpenRouter uses the public catalog. The local provider uses the saved
    ``local_base`` and key, plus an optional capability probe. Offline returns
    the last list for that same source, never the other provider's cache.
    """
    return list_vision_models(refresh=refresh)


@router.get("/api/llm-settings/source-vision")
def get_llm_source_vision() -> dict:
    return get_source_vision_model()


@router.put("/api/llm-settings/source-vision")
def put_llm_source_vision(payload: dict = Body(...)) -> dict:
    model = payload.get("model") if isinstance(payload, dict) else None
    if model is not None and not isinstance(model, str):
        raise HTTPException(status_code=400, detail="model must be a string ('' = default model).")
    try:
        return set_source_vision_model(model or "")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/sources")
def get_sources(ids: str = Query(..., description="Comma-separated source ids")):
    cleaned = [token.strip() for token in ids.split(",") if token.strip()]
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No source ids provided"
        )
    try:
        return get_sources_payload(
            cleaned,
            settings.documents_root_resolved,
        )
    except HTTPException:
        raise
    except Exception as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/sources",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected source error: {exc}",
        )


@router.post("/api/book/diff")
async def post_book_diff(request: BookDiffRequest):
    try:
        return await asyncio.to_thread(
            compute_book_diff_cached,
            settings.documents_root_resolved,
            request.file_name,
            request.left_version,
            request.right_version,
            request.section_keys,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/book/diff",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected book diff error: {exc}",
        )


@router.get("/api/book")
def get_book(
    path: str | None = Query(None, description="Graph path relative to GRAPH_ROOT"),
    scope: Literal["graph", "all"] = Query(
        "graph",
        description="'graph': only sources/editions the graph was built from; 'all': whole corpus",
    ),
):
    try:
        return get_book_payload(
            settings.documents_root_resolved,
            "book_documents.jsonl",
            settings.graph_root_resolved,
            None,
            graph_relative_path=path,
            scope=scope,
        )
    except HTTPException:
        raise
    except Exception as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/book",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected book error: {exc}",
        )


@router.get("/api/graph/sources")
def get_graph_sources(
    path: str = Query(..., description="Graph path relative to GRAPH_ROOT"),
):
    """Sources and editions a graph and its fork ancestors were built from."""
    return graph_sources(
        path,
        settings.graph_root_resolved,
        settings.documents_root_resolved,
    ).to_json()


@router.get("/api/graph/section-history")
def get_graph_section_history(
    path: str = Query(..., description="Graph path relative to GRAPH_ROOT"),
    source: str | None = Query(None, description="Only sections of this source"),
    version: str | None = Query(None, description="Only sections of this edition, e.g. V2"),
):
    """Section history (node interactions) per section, optionally for one edition."""
    graph_root = settings.graph_root_resolved
    graph_file = validate_graph_path(path, graph_root)
    history = section_history_for_graph(graph_file, graph_root, source=source, version=version)
    return {
        "graph_path": path,
        "source": source,
        "version": version,
        "sections": {
            source_id: [message.model_dump() for message in messages]
            for source_id, messages in history.items()
        },
    }
