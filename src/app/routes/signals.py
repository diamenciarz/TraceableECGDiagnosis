from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from app.config import settings
from app.exceptions import log_and_raise_http
from app.models import (
    SignalDelineateRequest,
    SignalEvaluationRequest,
    SignalReasonAppliedRequest,
)
from app.patients import upload_patient_signal
from app.analysis_job import analysis_status
from app.signal_service import (
    delineate_signal_window,
    evaluate_signal_against_graph,
    list_signals,
    load_cached_rule_context,
    load_signal,
    reset_signal_caches,
    serialize_signal_payload,
    set_reasoning_applied,
)

router = APIRouter()


@router.get("/api/signals")
def get_signals():
    return list_signals(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
    )


@router.get("/api/delineation/strategies")
def get_delineation_strategies() -> dict[str, object]:
    from symptom_detection.delineation_runtime import strategy_catalog

    return strategy_catalog()


@router.get("/api/signal")
def get_signal(
    signal_id: str = Query(..., description="Signal identifier from /api/signals"),
    graph_path: str | None = Query(None, description="Active graph path for cached rule ranges"),
    delineation_strategy: str | None = Query(None, description="Delineation strategy for the cache file"),
):
    loaded = load_signal(
        signal_id=signal_id,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
    )
    cached_ranges, diagnosis_timeline = load_cached_rule_context(
        signal_id=signal_id,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        graph_relative_path=graph_path,
        graph_root=settings.graph_root_resolved,
        delineation_strategy=delineation_strategy,
    )
    return serialize_signal_payload(
        loaded,
        cached_ranges=cached_ranges,
        diagnosis_timeline=diagnosis_timeline,
    )


@router.post("/api/signals/reset-cache")
def post_signal_reset_cache(
    signal_id: str = Query(..., description="Signal identifier from /api/signals"),
):
    return reset_signal_caches(
        signal_id=signal_id,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
    )


@router.post("/api/signals/upload")
async def post_signal_upload(
    patient_id: str = Query(..., description="Patient that will own the recording"),
    file: UploadFile = File(..., description="ECG matrix .npy"),
    metadata: UploadFile = File(
        ...,
        description="Companion .json with keys fs and channels (same stem as .npy)",
    ),
    context: UploadFile | None = File(default=None, description="Optional signal context document"),
):
    payload = await file.read()
    metadata_payload = await metadata.read()
    context_payload = await context.read() if context is not None else None
    return upload_patient_signal(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        file.filename or "",
        payload,
        metadata.filename or "",
        metadata_payload,
        context.filename if context is not None else None,
        context_payload,
    )


@router.post("/api/signals/reason/applied")
def post_signal_reason_applied(request: SignalReasonAppliedRequest):
    return set_reasoning_applied(
        signal_id=request.signal_id,
        graph_relative_path=request.graph_path,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        graph_root=settings.graph_root_resolved,
        applied=request.applied,
        delineation_strategy=request.delineation_strategy,
    )


@router.post("/api/signals/delineate")
def post_signal_delineate(request: SignalDelineateRequest):
    try:
        return delineate_signal_window(
            signal_id=request.signal_id,
            signal_root=settings.signal_root_resolved,
            uploaded_root=settings.uploaded_signal_root_resolved,
            delineation_strategy=request.delineation_strategy,
            window_start_sample=request.window_start_sample,
            window_end_sample=request.window_end_sample,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/signals/delineate",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Delineation error: {exc}",
            extra_context={"signal_id": request.signal_id},
        )


@router.get("/api/signals/{signal_id:path}/analysis")
def get_signal_analysis(
    signal_id: str,
    graph_path: str | None = Query(None, description="Active graph path for rule-cache completeness"),
    delineation_strategy: str | None = Query(None, description="Delineation strategy for the cache file"),
):
    """Covered ranges and whether whole-recording analysis is finished."""
    return analysis_status(
        signal_id=signal_id,
        graph_relative_path=graph_path,
        delineation_strategy=delineation_strategy,
        graph_root=settings.graph_root_resolved,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
    )


@router.post("/api/signals/evaluate")
def post_signal_evaluation(request: SignalEvaluationRequest):
    try:
        return evaluate_signal_against_graph(
            graph_relative_path=request.graph_path,
            signal_id=request.signal_id,
            graph_root=settings.graph_root_resolved,
            signal_root=settings.signal_root_resolved,
            uploaded_root=settings.uploaded_signal_root_resolved,
            delineation_strategy=request.delineation_strategy,
            window_start_sample=request.window_start_sample,
            window_end_sample=request.window_end_sample,
            reasoning_agent=bool(request.reasoning_agent),
            patient_values=request.patient_values,
            accept_session=bool(request.accept_session),
            app_reasoning_cache=True,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        log_and_raise_http(
            exc=exc,
            endpoint="/api/signals/evaluate",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Evaluation error: {exc}",
            extra_context={
                "graph_path": request.graph_path,
                "signal_id": request.signal_id,
            },
        )
    except Exception as exc:
        # Returning a structured HTTPException ensures FastAPI's CORS middleware
        # attaches Access-Control-Allow-Origin even on unexpected failures.
        log_and_raise_http(
            exc=exc,
            endpoint="/api/signals/evaluate",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected evaluation error: {exc}",
            extra_context={
                "graph_path": request.graph_path,
                "signal_id": request.signal_id,
            },
        )
