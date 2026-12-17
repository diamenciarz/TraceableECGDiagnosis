"""In-process extraction runs with SSE-friendly event logs."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from literature.extractor.agent import (
    ExtractionAborted,
    extraction_outline,
    run_extraction,
    run_table_of_contents,
)
from literature.extractor.docx_io import raw_source_has_text, resolve_raw_source_path
from literature.extractor.store import load_extraction_prompt, resolve_version_dir

_LOCK = threading.Lock()
_RUNS: dict[str, dict[str, Any]] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_run(run_id: str) -> dict[str, Any] | None:
    with _LOCK:
        run = _RUNS.get(run_id)
        if run is None:
            return None
        return {key: value for key, value in run.items() if key != "cancel"}


def _append_event(run: dict[str, Any], event: dict[str, Any]) -> None:
    payload = {"at": _now(), **event}
    run["events"].append(payload)
    log_path = Path(run["version_dir"]) / "extraction" / "events.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    progress = run.setdefault("progress", {})
    if event.get("type") == "progress":
        progress.update(
            {
                "phase": event.get("phase"),
                "pages_done": event.get("pages_done"),
                "pages_total": event.get("pages_total"),
            }
        )
    if event.get("type") == "cost" and event.get("usd_cumulative") is not None:
        progress["usd_cumulative"] = event.get("usd_cumulative")
        (Path(run["version_dir"]) / "extraction" / "progress.json").write_text(
            json.dumps(progress, indent=2),
            encoding="utf-8",
        )


class ExtractionCancelled(Exception):
    """Raised when the user stops an in-flight extraction."""


class RawSourceRequired(Exception):
    """Raised when extraction cannot start because raw_source.docx is missing."""


class TocRequired(Exception):
    """Raised when Start extraction has no heading skeleton in source.docx."""


def start_extraction_run(
    package_dir: Path,
    version: str | None = None,
    mode: str = "extract",
) -> dict[str, Any]:
    version_dir = resolve_version_dir(package_dir, version)
    raw_path = resolve_raw_source_path(version_dir)
    if not raw_path.is_file() or not raw_source_has_text(raw_path):
        raise RawSourceRequired(
            "raw_source.docx is missing or empty. Generate or add it in the Raw Source panel "
            "before starting extraction. You can edit that dump first (for example "
            "delete chapters) so the agent only reads what is left."
        )
    run_mode = "toc" if str(mode or "").strip().lower() in {"toc", "plan", "outline"} else "extract"
    if run_mode == "extract" and not extraction_outline(version_dir):
        raise TocRequired(
            "source.docx has no section headings. Click Table of Contents first, "
            "or add # / ## headings by hand in Generated Documents."
        )
    run_id = uuid.uuid4().hex[:12]
    cancel = threading.Event()
    record = {
        "id": run_id,
        "package": package_dir.name,
        "version": version_dir.name,
        "version_dir": str(version_dir),
        "status": "running",
        "mode": run_mode,
        "events": [],
        "progress": {},
        "error": None,
        "cancel": cancel,
    }
    with _LOCK:
        _RUNS[run_id] = record

    def worker() -> None:
        try:
            def on_event(event: dict[str, Any]) -> None:
                if cancel.is_set():
                    raise ExtractionCancelled()
                with _LOCK:
                    _append_event(record, event)

            if cancel.is_set():
                raise ExtractionCancelled()
            if run_mode == "toc":
                result = run_table_of_contents(
                    package_dir=package_dir,
                    version_dir=version_dir,
                    instructions=load_extraction_prompt(package_dir, version_dir.name, "plan"),
                    on_event=on_event,
                    cancelled=cancel.is_set,
                )
            else:
                result = run_extraction(
                    package_dir=package_dir,
                    version_dir=version_dir,
                    instructions=load_extraction_prompt(package_dir, version_dir.name, "transcribe"),
                    on_event=on_event,
                    cancelled=cancel.is_set,
                )
            with _LOCK:
                if cancel.is_set():
                    record["status"] = "cancelled"
                    _append_event(record, {"type": "status", "status": "cancelled"})
                else:
                    record["status"] = "completed"
                    record["result"] = result
                    _append_event(record, {"type": "status", "status": "completed"})
        except (ExtractionCancelled, ExtractionAborted):
            with _LOCK:
                record["status"] = "cancelled"
                _append_event(record, {"type": "status", "status": "cancelled"})
        except Exception as exc:
            with _LOCK:
                if cancel.is_set():
                    record["status"] = "cancelled"
                    _append_event(record, {"type": "status", "status": "cancelled"})
                else:
                    record["status"] = "failed"
                    record["error"] = str(exc)
                    _append_event(record, {"type": "error", "message": str(exc)})

    threading.Thread(target=worker, name=f"extract-{run_id}", daemon=True).start()
    return {
        "id": run_id,
        "package": package_dir.name,
        "version": version_dir.name,
        "status": "running",
        "mode": run_mode,
    }


def stop_extraction_run(run_id: str) -> dict[str, Any] | None:
    with _LOCK:
        record = _RUNS.get(run_id)
        if record is None:
            return None
        cancel = record.get("cancel")
        if isinstance(cancel, threading.Event):
            cancel.set()
        if record.get("status") == "running":
            record["status"] = "cancelling"
            _append_event(record, {"type": "status", "status": "cancelling"})
        return {
            "id": record["id"],
            "package": record["package"],
            "version": record["version"],
            "status": record["status"],
        }
