from fastapi import APIRouter, Body, Query

from app.builder_service import (
    abandon_builder_run,
    builder_book,
    builder_graph_stats,
    builder_history,
    builder_memory,
    builder_turn_context,
    builder_run_events,
    builder_run_status,
    compare_builder_graphs,
    match_builder_diagnoses,
    list_builder_agents,
    list_builder_runs,
    continue_builder_run,
    fork_builder_run,
    start_builder_run,
    stop_builder_run,
)

router = APIRouter()


@router.get("/api/builder/agents")
def builder_agents() -> dict:
    return list_builder_agents()


@router.get("/api/builder/runs")
def builder_runs() -> dict:
    return list_builder_runs()


@router.post("/api/builder/runs")
def builder_start(payload: dict = Body(...)) -> dict:
    return start_builder_run(
        str(payload.get("agent") or ""),
        fork_from=str(payload.get("fork_from") or ""),
        continue_from=str(payload.get("continue_from") or ""),
        graph_path=str(payload.get("graph_path") or ""),
        sources=payload.get("sources"),
        user_prompt=str(payload.get("user_prompt") or payload.get("prompt") or ""),
        source_notes=payload.get("source_notes"),
    )


@router.post("/api/builder/runs/fork")
def builder_fork(payload: dict = Body(...)) -> dict:
    return fork_builder_run(
        graph_path=str(payload.get("graph_path") or payload.get("fork_from") or ""),
        agent=str(payload.get("agent") or ""),
        sources=payload.get("sources"),
        user_prompt=str(payload.get("user_prompt") or payload.get("prompt") or ""),
        source_notes=payload.get("source_notes"),
    )


@router.post("/api/builder/runs/{run_id}/continue")
def builder_continue(run_id: str, payload: dict | None = Body(default=None)) -> dict:
    body = payload or {}
    return continue_builder_run(
        run_id,
        agent=str(body.get("agent") or ""),
        sources=body.get("sources"),
        user_prompt=str(body.get("user_prompt") or body.get("prompt") or ""),
        source_notes=body.get("source_notes"),
    )


@router.get("/api/builder/runs/{run_id}")
def builder_run(run_id: str) -> dict:
    return builder_run_status(run_id)


@router.post("/api/builder/runs/{run_id}/stop")
async def builder_stop(run_id: str, payload: dict | None = Body(default=None)) -> dict:
    body = payload or {}
    return stop_builder_run(run_id, str(body.get("mode") or "end_of_turn"))


@router.post("/api/builder/runs/{run_id}/abandon")
def builder_abandon(run_id: str) -> dict:
    return abandon_builder_run(run_id)


@router.get("/api/builder/graph-stats")
def builder_stats(path: str = "empty") -> dict:
    return builder_graph_stats(path)


@router.get("/api/builder/book")
def builder_selected_book(
    path: str = Query(..., description="Run id or graph path relative to runs/"),
) -> dict:
    return builder_book(path)


@router.get("/api/builder/history")
def builder_history_window(
    path: str,
    checkpoint: int = 0,
    from_turn: int = 0,
    to_turn: int = 100,
) -> dict:
    return builder_history(path, checkpoint, from_turn, to_turn)


@router.get("/api/builder/turn-context")
def builder_turn_context_view(
    path: str,
    checkpoint: int = 0,
    turn: int = 0,
) -> dict:
    return builder_turn_context(path, checkpoint, turn)


@router.get("/api/builder/memory")
def builder_memory_view(path: str) -> dict:
    return builder_memory(path)


@router.get("/api/builder/runs/{run_id}/events")
async def builder_events(run_id: str):
    return await builder_run_events(run_id)


@router.post("/api/builder/compare")
def builder_compare(payload: dict = Body(...)) -> dict:
    return compare_builder_graphs(str(payload.get("path_a") or ""), str(payload.get("path_b") or ""))


@router.post("/api/builder/compare/match")
def builder_compare_match(payload: dict = Body(...)) -> dict:
    from fastapi import HTTPException

    from app.evaluation_cost import CostLimitInvalid, validate_cost_limit

    if "cost_limit_usd" in payload and payload.get("cost_limit_usd") is not None:
        try:
            limit = validate_cost_limit(payload.get("cost_limit_usd"))
        except CostLimitInvalid as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    else:
        limit = None
    return match_builder_diagnoses(
        str(payload.get("path_a") or ""),
        str(payload.get("path_b") or ""),
        cost_limit_usd=limit,
        matcher=str(payload.get("matcher") or "earlier"),
    )
