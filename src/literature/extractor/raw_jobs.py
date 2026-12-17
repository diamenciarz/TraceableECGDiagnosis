"""Background pdfplumber dumps for raw_source.docx, cancellable per job."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

from literature.extractor.docx_io import RAW_SOURCE_DOCX
from literature.extractor.pdf import write_raw_from_original

_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def get_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        return {
            "id": job["id"],
            "status": job["status"],
            "version": job["version"],
            "text": job.get("text"),
            "error": job.get("error"),
            "exists": job.get("exists", False),
        }


def cancel_job(job_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return {"id": job_id, "status": "unknown"}
        job["cancel"].set()
        if job["status"] == "running":
            job["status"] = "cancelling"
        return {
            "id": job["id"],
            "status": job["status"],
            "version": job["version"],
        }


def start_job(*, original: Path, version_dir: Path) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    cancel = threading.Event()
    record: dict[str, Any] = {
        "id": job_id,
        "status": "running",
        "version": version_dir.name,
        "text": None,
        "error": None,
        "exists": False,
        "cancel": cancel,
    }
    with _LOCK:
        _JOBS[job_id] = record

    def worker() -> None:
        dest = version_dir / RAW_SOURCE_DOCX
        try:
            text = write_raw_from_original(original, dest, cancelled=cancel.is_set)
            if cancel.is_set() or text is None:
                with _LOCK:
                    record["status"] = "cancelled"
                    record["text"] = None
                return
            with _LOCK:
                record["status"] = "completed"
                record["text"] = text
                record["exists"] = True
        except Exception as exc:
            with _LOCK:
                record["status"] = "failed"
                record["error"] = str(exc)

    threading.Thread(target=worker, name=f"raw-regen-{job_id}", daemon=True).start()
    return {"id": job_id, "status": "running", "version": version_dir.name}
