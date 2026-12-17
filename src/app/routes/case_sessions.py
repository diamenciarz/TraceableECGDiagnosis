from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.config import settings
from app.models import CaseSessionRequest, CaseSessionRunRequest, MappingReviewPicksBody


class PatientDraftBody(BaseModel):
    values: dict[str, Any] | None = None
    labs: list[dict[str, Any]] | None = None
    remove_labs: list[str] | None = None


class UpdateReportBody(BaseModel):
    expect_rev: int | None = None


router = APIRouter()


@router.post("/api/case-sessions")
def post_case_session(request: CaseSessionRequest):
    from app.case_session import start_case_session

    from reasoning.context_tabs import builtin_context_tabs_fn

    session = start_case_session(
        patient_id=request.patient_id,
        signal_id=request.signal_id,
        graph_path=request.graph_path,
        graph_root=settings.graph_root_resolved,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        delineation_strategy=request.delineation_strategy,
        window_start_sample=request.window_start_sample,
        window_end_sample=request.window_end_sample,
        patient_values=request.patient_values,
        context_tabs_fn=builtin_context_tabs_fn,
        synchronous=False,
    )
    return session.public_state()


@router.get("/api/case-sessions/{session_id}")
def get_case_session_state(session_id: str):
    from app.case_session import get_case_session

    return get_case_session(session_id).public_state()


@router.get("/api/case-sessions/{session_id}/evaluation")
def get_case_session_evaluation(session_id: str):
    from app.case_session import get_case_session

    payload = get_case_session(session_id).session_evaluation()
    if not payload:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session evaluation not ready")
    return payload


@router.get("/api/case-sessions/{session_id}/events")
async def get_case_session_events(session_id: str, since: int = Query(0)):
    from app.case_session import get_case_session, iter_case_events

    get_case_session(session_id)
    return StreamingResponse(
        iter_case_events(session_id, since=since),
        media_type="text/event-stream",
    )


@router.post("/api/case-sessions/{session_id}/run")
def post_case_session_run(session_id: str, body: CaseSessionRunRequest | None = None):
    from app.case_session import get_case_session

    agent = body.agent if body is not None else None
    cost_limit_usd = body.cost_limit_usd if body is not None else None
    return get_case_session(session_id).request_run(agent=agent, cost_limit_usd=cost_limit_usd)


@router.get("/api/case-sessions/{session_id}/mapping-review")
def get_case_session_mapping_review(session_id: str):
    from app.case_session import get_case_session

    return get_case_session(session_id).mapping_review_payload()


@router.put("/api/case-sessions/{session_id}/mapping-review/draft")
def put_case_session_mapping_review_draft(session_id: str, body: MappingReviewPicksBody):
    from app.case_session import get_case_session

    return get_case_session(session_id).save_mapping_draft(body.picks or [])


@router.post("/api/case-sessions/{session_id}/mapping-review/accept")
def post_case_session_mapping_review_accept(
    session_id: str,
    body: MappingReviewPicksBody | None = None,
):
    from app.case_session import get_case_session

    picks = None if body is None else body.picks
    return get_case_session(session_id).accept_mapping_review(picks)


@router.put("/api/case-sessions/{session_id}/patient-values/draft")
def put_case_session_patient_draft(session_id: str, body: PatientDraftBody):
    from app.case_session import get_case_session

    return get_case_session(session_id).save_patient_draft(body.values, body.labs, body.remove_labs)


@router.get("/api/case-sessions/{session_id}/patient-values")
def get_case_session_patient_values(session_id: str):
    from app.case_session import get_case_session

    return get_case_session(session_id).patient_values_state()


@router.post("/api/case-sessions/{session_id}/update-report")
def post_case_session_update_report(session_id: str, body: UpdateReportBody | None = None):
    from app.case_session import REPORT_UPDATE_COST_LIMIT_DETAIL, get_case_session
    from app.reasoning_service import llm_for_reasoning_run
    from graph_building.cost import CostLimitReached

    session = get_case_session(session_id)
    session.require_run_agent()  # 409 before any budget, draft or model is touched
    llm, _name = llm_for_reasoning_run()
    try:
        return session.update_report(llm, expect_rev=None if body is None else body.expect_rev)
    except CostLimitReached as exc:
        raise HTTPException(status_code=409, detail=REPORT_UPDATE_COST_LIMIT_DETAIL) from exc
