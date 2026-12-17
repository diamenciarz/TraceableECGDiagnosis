from fastapi import APIRouter, Body, File, Query, UploadFile

from app.extractor_service import (
    extractor_original_file,
    edit_package_prompt,
    get_agent_prompt,
    get_package_documents,
    get_raw_source,
    get_source_docx,
    get_extractor_source,
    list_extractor_sources,
    put_agent_prompt,
    put_raw_source,
    put_source_docx,
    rebuild_generated_documents,
    reset_package_agent_prompt,
    raw_regenerate_status,
    start_raw_regenerate,
    cancel_raw_regenerate,
    create_package_version,
    delete_package_version,
    rename_package_version,
    version_cost,
    version_usage,
    run_events,
    run_status,
    start_run,
    stop_run,
    upload_extractor_source,
)

router = APIRouter()


@router.get("/api/extractor/sources")
def extractor_sources() -> dict:
    return list_extractor_sources()


@router.get("/api/extractor/sources/{name}")
def extractor_source(name: str) -> dict:
    return get_extractor_source(name)


@router.post("/api/extractor/upload")
async def extractor_upload(file: UploadFile = File(...)) -> dict:
    return await upload_extractor_source(file)


@router.get("/api/extractor/sources/{name}/versions/{version}/usage")
def extractor_version_usage(name: str, version: str) -> dict:
    return version_usage(name, version)


@router.get("/api/extractor/sources/{name}/versions/{version}/cost")
def extractor_version_cost(name: str, version: str) -> dict:
    return version_cost(name, version)


@router.post("/api/extractor/sources/{name}/versions/{version}/rename")
def extractor_version_rename(name: str, version: str, payload: dict = Body(...)) -> dict:
    return rename_package_version(name, version, str(payload.get("label") or ""))


@router.delete("/api/extractor/sources/{name}/versions/{version}")
def extractor_version_delete(name: str, version: str) -> dict:
    return delete_package_version(name, version)


@router.post("/api/extractor/sources/{name}/versions")
def extractor_version_create(name: str, payload: dict = Body(...)) -> dict:
    return create_package_version(
        name,
        str(payload.get("mode") or "empty"),
        payload.get("copy_from"),
        payload.get("name") or payload.get("version"),
    )


@router.get("/api/extractor/sources/{name}/file")
def extractor_file(name: str):
    return extractor_original_file(name)


@router.get("/api/extractor/sources/{name}/raw")
def extractor_raw_get(name: str, version: str | None = Query(default=None)) -> dict:
    return get_raw_source(name, version)


@router.put("/api/extractor/sources/{name}/raw")
def extractor_raw_put(name: str, payload: dict = Body(...)) -> dict:
    return put_raw_source(name, str(payload.get("text") or ""), payload.get("version"))


@router.get("/api/extractor/sources/{name}/documents")
def extractor_documents(name: str, version: str | None = Query(default=None)) -> dict:
    return get_package_documents(name, version)


@router.get("/api/extractor/sources/{name}/source")
def extractor_source_docx_get(name: str, version: str | None = Query(default=None)) -> dict:
    return get_source_docx(name, version)


@router.put("/api/extractor/sources/{name}/source")
def extractor_source_docx_put(name: str, payload: dict = Body(...)) -> dict:
    return put_source_docx(name, str(payload.get("text") or ""), payload.get("version"))


@router.post("/api/extractor/sources/{name}/rebuild")
def extractor_rebuild(name: str, payload: dict | None = Body(default=None)) -> dict:
    version = None if payload is None else payload.get("version")
    return rebuild_generated_documents(name, version)


@router.post("/api/extractor/sources/{name}/raw/regenerate")
def extractor_raw_regenerate(name: str, payload: dict | None = Body(default=None)) -> dict:
    version = None if payload is None else payload.get("version")
    return start_raw_regenerate(name, version)


@router.get("/api/extractor/raw-jobs/{job_id}")
def extractor_raw_job(job_id: str) -> dict:
    return raw_regenerate_status(job_id)


@router.post("/api/extractor/raw-jobs/{job_id}/cancel")
def extractor_raw_job_cancel(job_id: str) -> dict:
    return cancel_raw_regenerate(job_id)


@router.get("/api/extractor/sources/{name}/prompt")
def extractor_prompt_get(
    name: str,
    version: str | None = Query(default=None),
    filename: str | None = Query(default=None),
    path: str | None = Query(default=None),
) -> dict:
    return get_agent_prompt(name, version, path or filename)


@router.put("/api/extractor/sources/{name}/prompt")
def extractor_prompt_put(name: str, payload: dict = Body(...)) -> dict:
    return put_agent_prompt(
        name,
        str(payload.get("text") or ""),
        payload.get("version"),
        payload.get("path") or payload.get("filename"),
    )


@router.post("/api/extractor/sources/{name}/prompt/reset")
def extractor_prompt_reset(name: str, payload: dict | None = Body(default=None)) -> dict:
    body = payload or {}
    return reset_package_agent_prompt(
        name,
        body.get("version"),
        body.get("path") or body.get("filename"),
    )


@router.post("/api/extractor/sources/{name}/prompt/edit")
def extractor_prompt_edit(name: str, payload: dict = Body(...)) -> dict:
    return edit_package_prompt(
        name,
        str(payload.get("message") or payload.get("content") or ""),
        payload.get("version"),
        payload.get("path") or payload.get("filename"),
    )


@router.post("/api/extractor/sources/{name}/runs")
def extractor_start(name: str, payload: dict | None = Body(default=None)) -> dict:
    body = payload or {}
    return start_run(name, body.get("version"), body.get("mode"))


@router.post("/api/extractor/runs/{run_id}/stop")
def extractor_stop(run_id: str) -> dict:
    return stop_run(run_id)


@router.get("/api/extractor/runs/{run_id}")
def extractor_run(run_id: str) -> dict:
    return run_status(run_id)


@router.get("/api/extractor/runs/{run_id}/events")
async def extractor_run_events(run_id: str):
    return await run_events(run_id)
