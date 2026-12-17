"""HTTP helpers for the Extract Sources overlay."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from ecgpipeline.paths import LITERATURE_ROOT
from literature.extractor.cost import cost_summary, load_cost_series
from literature.extractor.store import (
    list_sources,
    load_agent_prompt,
    load_agent_tree_texts,
    save_agent_tree_texts,
    package_payload,
    reset_agent_prompt,
    save_agent_prompt,
    save_upload,
)
from app.literature import load_jsonl
from app.models import BookFile, BookSection, BookSectionMetadata
from literature.packages import latest_version_dir, original_file, original_format, version_dirs

SOURCE_DOCX = Path("source.docx")
RAW_SOURCE_DOCX = Path("raw_source.docx")


def _docx_io():
    from literature.extractor import docx_io

    return docx_io


def _raw_jobs():
    from literature.extractor import raw_jobs

    return raw_jobs


def _versions():
    from literature.extractor import versions

    return versions


def _package(name: str) -> Path:
    path = LITERATURE_ROOT / name
    if not path.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown source {name!r}")
    return path


def list_extractor_sources() -> dict:
    return {"sources": list_sources(LITERATURE_ROOT)}


def get_extractor_source(name: str) -> dict:
    return package_payload(_package(name))


async def upload_extractor_source(file: UploadFile) -> dict:
    filename = file.filename or "upload.pdf"
    data = await file.read()
    try:
        package = save_upload(LITERATURE_ROOT, filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return package_payload(package)


def _version_dir(package: Path, version: str | None) -> Path:
    if version:
        path = package / "generated_documents" / version
        if not path.is_dir():
            raise HTTPException(status_code=404, detail=f"Unknown version {version}")
        return path
    latest = latest_version_dir(package)
    if latest is None:
        raise HTTPException(status_code=404, detail="No generated versions yet")
    return latest


def get_raw_source(name: str, version: str | None = None) -> JSONResponse:
    docx_io = _docx_io()
    package = _package(name)
    version_dir = _version_dir(package, version)
    path = docx_io.resolve_raw_source_path(version_dir)
    exists = path.is_file()
    payload = {
        "version": version_dir.name,
        "exists": exists and docx_io.raw_source_has_text(path),
        "text": docx_io.read_docx_plain_text(path) if exists else "",
    }
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


def get_package_documents(name: str, version: str | None = None) -> dict:
    """Load this package's generated jsonl without going through /api/book."""
    package = _package(name)
    dirs = version_dirs(package)
    if not dirs:
        return {"documents": []}
    chosen = _version_dir(package, version)
    sections_by_version: dict[str, list[BookSection]] = {}
    for directory in dirs:
        jsonl = directory / "book_documents.jsonl"
        rows = load_jsonl(jsonl, name, directory.name)
        sections_by_version[directory.name] = [
            BookSection(
                metadata=BookSectionMetadata(
                    index=int(row["metadata"].get("index", 0)),
                    heading_level=int(row["metadata"].get("heading_level", 1) or 1),
                    title=str(row["metadata"].get("title", "Untitled")),
                    start_page=row["metadata"].get("start_page"),
                    heading_path=str(row["metadata"].get("heading_path", "")),
                    chunk_type=str(row["metadata"].get("chunk_type", "")),
                    source_id=str(row["metadata"].get("source_id", "")),
                    file_name=name,
                    version=directory.name,
                    virtual_path=f"data/{name}",
                ),
                page_content=str(row.get("page_content", "")),
            )
            for row in rows
        ]
    file_sections = sections_by_version.get(chosen.name, [])
    document = BookFile(
        file_name=name,
        version=chosen.name,
        virtual_path=f"data/{name}",
        versions=[directory.name for directory in dirs],
        sections=file_sections,
        sections_by_version=sections_by_version,
        original_format=original_format(package),
    )
    return {"documents": [document.model_dump()]}


def put_raw_source(name: str, text: str, version: str | None = None) -> dict:
    package = _package(name)
    version_dir = _version_dir(package, version)
    path = version_dir / RAW_SOURCE_DOCX
    try:
        _docx_io().write_docx(path, text or "")
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_423_LOCKED,
            detail=str(exc) or "The file is open in another program.",
        ) from exc
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {"version": version_dir.name, "saved": True}


def get_source_docx(name: str, version: str | None = None) -> dict:
    package = _package(name)
    version_dir = _version_dir(package, version)
    path = version_dir / SOURCE_DOCX
    exists = path.is_file()
    return {
        "version": version_dir.name,
        "exists": exists,
        "text": _docx_io().read_docx_plain_text(path) if exists else "",
    }


def put_source_docx(name: str, text: str, version: str | None = None) -> dict:
    package = _package(name)
    version_dir = _version_dir(package, version)
    path = version_dir / SOURCE_DOCX
    try:
        _docx_io().write_docx(path, text or "")
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_423_LOCKED,
            detail=str(exc) or "The file is open in another program.",
        ) from exc
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {"version": version_dir.name, "saved": True}


def rebuild_generated_documents(name: str, version: str | None = None) -> dict:
    package = _package(name)
    version_dir = _version_dir(package, version)
    if not (version_dir / SOURCE_DOCX).is_file():
        raise HTTPException(status_code=404, detail="source.docx is missing")
    if not (version_dir / "interface.py").is_file():
        raise HTTPException(status_code=404, detail="interface.py is missing")
    from literature.pipeline import build_version

    result = build_version(version_dir)
    return {
        "version": result.version,
        "n_documents": result.n_documents,
        "n_book_documents": result.n_book_documents,
    }


def start_raw_regenerate(name: str, version: str | None = None) -> dict:
    package = _package(name)
    original = original_file(package)
    if original is None:
        raise HTTPException(status_code=404, detail="No original PDF or text file")
    version_dir = _version_dir(package, version)
    return _raw_jobs().start_job(original=original, version_dir=version_dir)


def raw_regenerate_status(job_id: str) -> dict:
    job = _raw_jobs().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown regenerate job")
    return job


def cancel_raw_regenerate(job_id: str) -> dict:
    job = _raw_jobs().cancel_job(job_id)
    if job.get("status") == "unknown":
        raise HTTPException(status_code=404, detail="Unknown regenerate job")
    return job


def version_usage(name: str, version: str) -> dict:
    _package(name)
    version_ops = _versions()
    graphs = version_ops.find_version_usage(name, version)
    block = version_ops.usage_block(name, version)
    return {
        "used": bool(graphs),
        "graphs": graphs,
        "message": None if not block else block["message"],
    }


def rename_package_version(name: str, version: str, label: str) -> dict:
    package = _package(name)
    try:
        dest = _versions().rename_version(package, version, label)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"{exc} already exists") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"name": name, "version": dest, **package_payload(package)}


def delete_package_version(name: str, version: str) -> dict:
    package = _package(name)
    try:
        _versions().delete_version(package, version)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return package_payload(package)


def create_package_version(
    name: str,
    mode: str,
    copy_from: str | None = None,
    dest_name: str | None = None,
) -> dict:
    package = _package(name)
    try:
        dest = _versions().create_version(
            package,
            mode=mode,
            copy_from=copy_from,
            dest_name=dest_name,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = package_payload(package)
    payload["created_version"] = dest
    return payload


def extractor_original_file(name: str) -> FileResponse:
    original = original_file(_package(name))
    if original is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No original file")
    media = "application/pdf" if original.suffix.lower() == ".pdf" else "text/plain; charset=utf-8"
    return FileResponse(
        original,
        media_type=media,
        filename=original.name,
        content_disposition_type="inline",
    )


def _prompt_or_http(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def get_agent_prompt(name: str, version: str | None = None, filename: str | None = None) -> dict:
    return _prompt_or_http(load_agent_prompt, _package(name), version, filename)


def put_agent_prompt(
    name: str,
    text: str,
    version: str | None = None,
    filename: str | None = None,
) -> dict:
    return _prompt_or_http(save_agent_prompt, _package(name), text, version, filename)


def reset_package_agent_prompt(
    name: str,
    version: str | None = None,
    filename: str | None = None,
) -> dict:
    return _prompt_or_http(reset_agent_prompt, _package(name), version, filename)


def edit_package_prompt(
    name: str,
    message: str,
    version: str | None = None,
    filename: str | None = None,
) -> dict:
    text = (message or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty message")
    package = _package(name)
    files = _prompt_or_http(load_agent_tree_texts, package, version)
    from literature.extractor.agent import edit_agent_files

    updates, deletions = edit_agent_files(files, text, selected_path=filename)
    if not updates and not deletions:
        return _prompt_or_http(load_agent_prompt, package, version, filename)
    _prompt_or_http(save_agent_tree_texts, package, updates, version, deletions)
    return _prompt_or_http(load_agent_prompt, package, version, filename)


def start_run(name: str, version: str | None = None, mode: str | None = None) -> dict:
    from literature.extractor.runs import RawSourceRequired, TocRequired, start_extraction_run

    package = _package(name)
    try:
        return start_extraction_run(package, version, mode or "extract")
    except RawSourceRequired as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TocRequired as exc:
        raise HTTPException(status_code=409, detail={"code": "toc_required", "message": str(exc)}) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def stop_run(run_id: str) -> dict:
    from literature.extractor.runs import stop_extraction_run

    payload = stop_extraction_run(run_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Unknown run")
    return payload


def version_cost(name: str, version: str | None = None) -> dict:
    package = _package(name)
    version_dir = _version_dir(package, version)
    series = load_cost_series(version_dir / "extraction" / "cost.jsonl")
    return {"version": version_dir.name, **cost_summary(series)}


def run_status(run_id: str) -> dict:
    from literature.extractor.runs import get_run

    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Unknown run")
    version_dir = Path(run["version_dir"])
    series = load_cost_series(version_dir / "extraction" / "cost.jsonl")
    return {
        "id": run["id"],
        "package": run["package"],
        "version": run["version"],
        "status": run["status"],
        "mode": run.get("mode") or "extract",
        "progress": run.get("progress") or {},
        "error": run.get("error"),
        "events": run.get("events") or [],
        "cost": cost_summary(series),
    }


async def run_events(run_id: str) -> StreamingResponse:
    from literature.extractor.runs import get_run

    if get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="Unknown run")

    async def gen():
        seen = 0
        while True:
            run = get_run(run_id)
            if run is None:
                break
            events = run.get("events") or []
            while seen < len(events):
                yield f"data: {json.dumps(events[seen], ensure_ascii=False)}\n\n"
                seen += 1
            if run.get("status") in {"completed", "failed", "cancelled"}:
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(gen(), media_type="text/event-stream")
