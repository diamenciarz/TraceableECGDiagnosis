from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse

from app.config import settings
from app.models import (
    LiveChunkRequest,
    LiveDeviceRequest,
    LiveReasoningAutoRequest,
    LiveReplayRequest,
    LiveRunRequest,
)
from app.live_session import (
    chunk_array,
    get_live_session,
    iter_live_events,
    start_device_session,
    start_replay_session,
)

router = APIRouter()


@router.post("/api/live/replay")
def post_live_replay(request: LiveReplayRequest):
    session = start_replay_session(
        request.record,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        graph_root=settings.graph_root_resolved,
        speed=request.speed,
        chunk_seconds=request.chunk_seconds,
        window_seconds=request.window_seconds,
        reasoning_interval_seconds=request.reasoning_interval_seconds,
        token_cap=request.token_cap,
        plot_mode=request.plot_mode,
        graph_path=request.graph_path,
        strategy=request.delineation_strategy,
        patient_id=request.patient_id,
        reasoning_auto=request.reasoning_auto,
        plot_interval_seconds=request.plot_interval_seconds,
    )
    return session.public_state()


@router.post("/api/live/device")
def post_live_device(request: LiveDeviceRequest):
    session = start_device_session(
        sampling_rate=request.fs,
        channels=request.channels,
        chunk_seconds=request.chunk_seconds,
        window_seconds=request.window_seconds,
        reasoning_interval_seconds=request.reasoning_interval_seconds,
        token_cap=request.token_cap,
        plot_mode=request.plot_mode,
        graph_path=request.graph_path,
        strategy=request.delineation_strategy,
        patient_id=request.patient_id,
        signal_root=settings.signal_root_resolved,
        graph_root=settings.graph_root_resolved,
        reasoning_auto=request.reasoning_auto,
        plot_interval_seconds=request.plot_interval_seconds,
    )
    return session.public_state()


@router.get("/api/live/{session_id}")
def get_live(session_id: str):
    return get_live_session(session_id).public_state()


@router.post("/api/live/{session_id}/stop")
def post_live_stop(session_id: str):
    return get_live_session(session_id).stop()


@router.post("/api/live/{session_id}/chunks")
def post_live_chunk(session_id: str, request: LiveChunkRequest):
    session = get_live_session(session_id)
    chunk = chunk_array(session.channels, data=request.data, samples=request.samples)
    return session.append(chunk)


@router.post("/api/live/{session_id}/run")
def post_live_run(session_id: str, body: LiveRunRequest | None = None):
    cost_limit_usd = body.cost_limit_usd if body is not None else None
    return get_live_session(session_id).request_reasoning(cost_limit_usd=cost_limit_usd)


@router.post("/api/live/{session_id}/reasoning-auto")
def post_live_reasoning_auto(session_id: str, request: LiveReasoningAutoRequest):
    return get_live_session(session_id).set_reasoning_auto(request.enabled)


@router.get("/api/live/{session_id}/events")
async def get_live_events(session_id: str, since: int = Query(0)):
    get_live_session(session_id)
    return StreamingResponse(
        iter_live_events(session_id, since=since),
        media_type="text/event-stream",
    )
