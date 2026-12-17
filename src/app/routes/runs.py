from fastapi import APIRouter, Query

from run_records.reader import DEFAULT_CALL_PAGE_SIZE, MAX_CALL_PAGE_SIZE

router = APIRouter()


@router.get("/api/runs")
def inspector_runs(source: str | None = Query(default=None)) -> dict:
    from app.inspector_service import list_inspector_runs

    return list_inspector_runs(source=source)


@router.get("/api/runs/{run_id:path}/tree")
def inspector_tree(run_id: str) -> dict:
    from app.inspector_service import inspector_run_tree

    return inspector_run_tree(run_id)


@router.get("/api/runs/{run_id:path}/agents/{agent_id:path}/calls")
def inspector_calls(
    run_id: str,
    agent_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(DEFAULT_CALL_PAGE_SIZE, ge=1, le=MAX_CALL_PAGE_SIZE),
) -> dict:
    from app.inspector_service import inspector_agent_calls

    return inspector_agent_calls(run_id, agent_id, offset=offset, limit=limit)
