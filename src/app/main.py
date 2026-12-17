import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from delineation.errors import DelineatorRefusal
from app.tree_delete import TreeBusy
from app.builder_service import (
    reclaim_orphaned_builder_runs,
    shutdown_builder_runs,
    start_builder_worker_background,
)
from app.config import settings
from app.error_logging import write_error_log
from app.routes import (
    builder,
    case_sessions,
    diagnosis,
    evaluation,
    extractor,
    graphs,
    live,
    patients,
    preferences,
    reasoning,
    runs,
    signals,
    wiki,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from symptom_detection.delineation_runtime import reject_removed_delineation_env

    from app.app_bind import bind_app_layer

    reject_removed_delineation_env()
    bind_app_layer()
    reclaim_orphaned_builder_runs()
    try:
        from app.startup_sweep import sweep_on_startup

        sweep_on_startup()
    except Exception:
        logger.exception("startup sweep failed; the app will still serve")
    start_builder_worker_background()
    try:
        yield
    finally:
        shutdown_builder_runs()


app = FastAPI(title="Graph Viewer API", version="0.1.0", lifespan=lifespan)


@app.exception_handler(DelineatorRefusal)
async def delineator_refusal_handler(_request: Request, exc: DelineatorRefusal) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=exc.as_dict())


@app.exception_handler(TreeBusy)
async def tree_busy_handler(_request: Request, exc: TreeBusy) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all that logs uncaught exceptions before returning a response."""
    try:
        write_error_log(
            exc=exc,
            endpoint=str(request.url.path),
            request=request,
        )
    except Exception:
        # Logging must never prevent a response from being returned.
        pass

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"Unexpected server error: {exc}"},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(graphs.router)
app.include_router(signals.router)
app.include_router(patients.router)
app.include_router(diagnosis.router)
app.include_router(case_sessions.router)
app.include_router(live.router)
app.include_router(extractor.router)
app.include_router(builder.router)
app.include_router(reasoning.router)
app.include_router(runs.router)
app.include_router(wiki.router)
app.include_router(evaluation.router)
app.include_router(preferences.router)
