from fastapi import APIRouter, Query, status
from fastapi.responses import JSONResponse

from app.config import settings
from app.graph_service import validate_graph_path
from app.models import (
    PatientAssignmentCacheRequest,
    PatientAssignmentRequest,
)
from app.patient_assignment import (
    assign_patient_nodes,
    get_cached_patient_assignments,
    put_cached_patient_assignments,
)
from symptom_detection.rule_cache import list_rule_cache_signals
from app.signal_service import clear_patient_rule_cache

router = APIRouter()


@router.get("/api/diagnosis/assign-patient")
def get_assign_patient(graph_path: str, patient_id: str, signal_id: str):
    return get_cached_patient_assignments(
        settings.graph_root_resolved,
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        graph_path,
        patient_id,
        signal_id,
    )


@router.put("/api/diagnosis/assign-patient")
def put_assign_patient(request: PatientAssignmentCacheRequest):
    return put_cached_patient_assignments(
        settings.graph_root_resolved,
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        request.graph_path,
        request.patient_id,
        request.signal_id,
        [row.model_dump() for row in request.assignments],
    )


@router.get("/api/diagnosis/rule-cache")
def get_rule_cache_signals(graph_path: str, patient_id: str):
    validate_graph_path(graph_path, settings.graph_root_resolved)
    return {"signal_ids": list_rule_cache_signals(graph_path, patient_id)}


@router.post("/api/diagnosis/rule-cache/clear")
def post_clear_rule_cache(
    graph_path: str = Query(...),
    patient_id: str = Query(...),
    signal_id: str = Query(...),
):
    return clear_patient_rule_cache(
        signal_id=signal_id,
        graph_relative_path=graph_path,
        patient_id=patient_id,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        graph_root=settings.graph_root_resolved,
    )


@router.post("/api/diagnosis/assign-patient")
def post_assign_patient(request: PatientAssignmentRequest):
    from ecgpipeline.llm_settings import ModelUnreachable

    try:
        return assign_patient_nodes(
            settings.graph_root_resolved,
            settings.signal_root_resolved,
            settings.uploaded_signal_root_resolved,
            request.graph_path,
            request.patient_id,
            request.signal_id,
            cost_limit_usd=request.cost_limit_usd,
        )
    except ModelUnreachable as exc:
        notice = exc.notice()
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "model_unreachable",
                "detail": notice["message"],
                **notice,
            },
        )
