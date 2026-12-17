from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse

from app.config import settings
from app.active_kb import active_kb_info
from app.models import (
    EvaluationCompareArmsRequest,
    EvaluationCompareKbRequest,
    EvaluationRunRequest,
    EvaluationSetupAccept,
    MappingReviewPicksBody,
    SplitProposeRequest,
    SplitResolveRequest,
    SplitSaveRequest,
)

router = APIRouter()


def _evaluation_response(func):
    try:
        return func()
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/api/evaluation/datasets")
def evaluation_datasets() -> dict:
    from app.evaluation_service import list_datasets

    return list_datasets()


@router.get("/api/evaluation/coverage")
def evaluation_coverage(
    kb: str = Query(""),
    datasets: str = Query(""),
) -> dict:
    from app.evaluation_service import list_evaluation_coverage

    names = [item.strip() for item in str(datasets or "").split(",") if item.strip()]
    return _evaluation_response(lambda: list_evaluation_coverage(kb, names))


@router.post("/api/evaluation/datasets")
async def evaluation_datasets_upload(file: UploadFile = File(..., description="Dataset zip")) -> JSONResponse:
    from app.evaluation_service import upload_dataset_zip
    from evaluation.dataset_import import DatasetImportError
    from ecgpipeline.paths import DATASETS_ROOT

    payload = await file.read()
    try:
        body = upload_dataset_zip(
            payload,
            file.filename or "dataset.zip",
            datasets_root=DATASETS_ROOT,
            max_upload_mb=settings.datasets_max_upload_mb,
        )
    except DatasetImportError as exc:
        return JSONResponse(status_code=exc.status, content=exc.as_json())
    return JSONResponse(status_code=status.HTTP_201_CREATED, content=body)


@router.get("/api/evaluation/tests")
def evaluation_tests() -> dict:
    from app.evaluation_service import list_tests

    return list_tests()


@router.get("/api/evaluation/cells")
def evaluation_cells(delineator: str = "", agent: str = "") -> dict:
    del agent
    from app.evaluation_job import list_cells

    info = active_kb_info()
    return _evaluation_response(lambda: list_cells(kb=info["kb"], delineator=delineator or None))


@router.post("/api/evaluation/plan")
def evaluation_plan(request: EvaluationRunRequest) -> dict:
    from app.evaluation_job import parse_cells, plan_request, map_legacy_request

    def _plan() -> dict:
        if request.cells is not None:
            cells = parse_cells([item.model_dump() for item in request.cells])
        else:
            cells = map_legacy_request(list(request.tests), reasoning=bool(request.reasoning))
        info = active_kb_info()
        return plan_request(
            cells,
            kb=info["kb"],
            setup_id=request.setup_id,
            delineator=request.delineator,
        )

    return _evaluation_response(_plan)


@router.get("/api/evaluation/runs")
def evaluation_runs(kb: str = "", kb_hash: str = "") -> dict:
    from app.evaluation_job import list_public_evaluations

    path = kb.strip()
    ident = kb_hash.strip()
    if not path and not ident:
        ident = active_kb_info()["kb_hash"]
    return _evaluation_response(
        lambda: list_public_evaluations(path or None, kb_hash=ident or None)
    )


@router.post("/api/evaluation/compare-arms")
def evaluation_compare_arms(request: EvaluationCompareArmsRequest) -> dict:
    from app.evaluation_job import compare_arms_public

    return _evaluation_response(lambda: compare_arms_public(list(request.setup_ids), request.out_dir))


@router.post("/api/evaluation/compare-kb")
def evaluation_compare_kb(request: EvaluationCompareKbRequest) -> dict:
    from app.evaluation_job import compare_kb_public

    return _evaluation_response(lambda: compare_kb_public(request.left, request.right, request.out_dir))


@router.get("/api/evaluation/runs/show")
def evaluation_show(folder: str = Query(...)) -> dict:
    from app.evaluation_job import show_public_evaluation

    return _evaluation_response(lambda: show_public_evaluation(folder))


@router.get("/api/evaluation/runs/test")
def evaluation_run_test(folder: str = Query(...), signal_id: str = Query(...)) -> dict:
    from app.evaluation_job import evaluation_test_payload

    return _evaluation_response(lambda: evaluation_test_payload(folder, signal_id))


@router.get("/api/evaluation/judge")
def evaluation_judge(folder: str = Query(...)) -> dict:
    from app.reasoning_judge import list_judges

    return _evaluation_response(lambda: list_judges(folder))


@router.post("/api/evaluation/runs", response_model=None)
def evaluation_start(request: EvaluationRunRequest) -> dict | JSONResponse:
    from app.evaluation_job import jobs_are_sync, map_legacy_request, parse_cells, start_job

    def _run() -> dict:
        if request.cells is not None:
            cells = parse_cells([item.model_dump() for item in request.cells])
        else:
            cells = map_legacy_request(list(request.tests), reasoning=bool(request.reasoning))
        info = active_kb_info()
        warning = None
        if request.kb:
            if info["kb"] and request.kb not in {info["kb"], ""}:
                warning = f"RunRequest.kb {request.kb!r} ignored; using active KB {info['kb']}"
        return start_job(
            cells,
            setup_id=request.setup_id,
            delineator=request.delineator,
            cost_limit_usd=request.cost_limit_usd,
            splits=request.splits,
            kb_warning=warning,
            kb=info["kb"] or None,
            fallback_kb_hash=info["kb_hash"] or None,
            background=not jobs_are_sync(),
            rerun_of=request.rerun_of,
        )

    payload = _evaluation_response(_run)
    if isinstance(payload, dict) and payload.get("status") == "running" and "tests" not in payload:
        return JSONResponse(payload, status_code=status.HTTP_202_ACCEPTED)
    return payload


@router.get("/api/evaluation/agents")
def evaluation_agents() -> dict:
    from app.evaluation_agents import list_agents

    return list_agents()


@router.get("/api/evaluation/setup")
def evaluation_get_setup() -> dict:
    from app.evaluation_job import get_setup

    info = active_kb_info()
    return _evaluation_response(lambda: get_setup(kb=info["kb"]))


@router.put("/api/evaluation/setup")
def evaluation_put_setup(request: EvaluationSetupAccept) -> dict:
    from app.evaluation_job import put_setup

    info = active_kb_info()
    return _evaluation_response(
        lambda: put_setup(
            request.agents,
            kb=info["kb"],
            delineator=request.delineator,
            reasoning=request.reasoning,
            preclose_enabled=request.preclose_enabled,
            dataset_namespace=request.dataset_namespace,
            cohort_record_ids=list(request.cohort_record_ids),
            execution_profile=request.execution_profile,
            split_id=request.split_id,
            split_fingerprint=request.split_fingerprint,
        )
    )


@router.get("/api/evaluation/cost")
def evaluation_cost() -> dict:
    from app.evaluation_job import active_kb_cost

    info = active_kb_info()
    return _evaluation_response(lambda: active_kb_cost(kb=info["kb"]))


@router.get("/api/evaluation/records/context")
def evaluation_record_context(signal_id: str = Query(...)) -> dict:
    from app.evaluation_job import record_context

    return _evaluation_response(lambda: record_context(signal_id))


@router.get("/api/evaluation/datasets/{dataset}/splits")
def evaluation_list_splits(dataset: str) -> dict:
    from app.evaluation_service import list_dataset_splits

    return _evaluation_response(lambda: list_dataset_splits(dataset))


@router.post("/api/evaluation/datasets/{dataset}/splits/propose")
def evaluation_propose_split(dataset: str, request: SplitProposeRequest) -> dict:
    from app.evaluation_service import propose_dataset_split

    return _evaluation_response(
        lambda: propose_dataset_split(dataset, request.column, list(request.held_out_values))
    )


@router.post("/api/evaluation/datasets/{dataset}/splits")
def evaluation_save_split(dataset: str, request: SplitSaveRequest) -> JSONResponse:
    from app.evaluation_service import save_dataset_split

    payload = _evaluation_response(
        lambda: save_dataset_split(
            dataset,
            list(request.tune),
            list(request.held_out),
            made_from=request.made_from,
            note=request.note,
        )
    )
    status_code = (
        status.HTTP_200_OK if payload.get("created") is False else status.HTTP_201_CREATED
    )
    return JSONResponse({"version": payload["version"]}, status_code=status_code)


@router.post("/api/evaluation/splits/resolve")
def evaluation_resolve_splits(request: SplitResolveRequest) -> dict:
    from app.evaluation_service import resolve_dataset_splits

    return _evaluation_response(lambda: resolve_dataset_splits(request.splits))


def _review_call(func):
    """Review routes are free: no budget, no model call. A host error carries its status."""
    from app.evaluation_review import ReviewHostError, ReviewPickError

    try:
        return func()
    except ReviewPickError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except ReviewHostError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/api/evaluation/reviews")
def evaluation_reviews(setup_id: str = Query("")) -> dict:
    from app.evaluation_review import states_for_setup

    info = active_kb_info()
    return _review_call(lambda: states_for_setup(setup_id or None, kb=info["kb"]))


@router.get("/api/evaluation/review")
def evaluation_review(setup_id: str = Query(""), signal_id: str = Query(...)) -> dict:
    from app.evaluation_review import state_for_record

    info = active_kb_info()
    return _review_call(lambda: state_for_record(setup_id or None, signal_id, kb=info["kb"]))


@router.put("/api/evaluation/review/draft")
def evaluation_review_draft(
    body: MappingReviewPicksBody,
    setup_id: str = Query(""),
    signal_id: str = Query(...),
) -> dict:
    from app.evaluation_review import save_draft_for_record

    info = active_kb_info()
    return _review_call(
        lambda: save_draft_for_record(setup_id or None, signal_id, body.picks or [], kb=info["kb"])
    )


@router.post("/api/evaluation/review/accept")
def evaluation_review_accept(
    body: MappingReviewPicksBody | None = None,
    setup_id: str = Query(""),
    signal_id: str = Query(...),
) -> dict:
    from app.evaluation_review import accept_for_record

    info = active_kb_info()
    picks = None if body is None else body.picks
    return _review_call(lambda: accept_for_record(setup_id or None, signal_id, picks, kb=info["kb"]))
