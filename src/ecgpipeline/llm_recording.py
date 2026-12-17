"""Per-attempt model I/O recording on the shared paid seam.

The file is gzip-compressed JSONL (one gzip member per line) at
``recording.jsonl``. Headers are never stored. ``body_b64`` is the exact
bytes httpx sent.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ecgpipeline.atomic_io import append_bytes
from ecgpipeline.paid_attempt import (
    AttemptInfo,
    attempt_not_sent,
    current_sent_request,
    observe_attempts,
)
from ecgpipeline.store_writer import blocking_file_lock

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_SEND_INDEX: dict[str, int] = {}
_SEND_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
        return lock


def _gzip_member(line: bytes) -> bytes:
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as handle:
        handle.write(line)
    return buffer.getvalue()


def append_recording_line(path: Path, payload: dict[str, Any]) -> None:
    """One JSON line, gzip-compressed, under the path lock and the OS file lock."""
    target = Path(path)
    line = (json.dumps(payload, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    member = _gzip_member(line)
    with _lock_for(target):
        with blocking_file_lock(target.with_name(target.name + ".lock")):
            append_bytes(target, member)


def _gunzip_members(raw: bytes) -> bytes:
    """Read a concatenation of gzip members. One member is one JSON line."""
    buffer = io.BytesIO(raw)
    parts: list[bytes] = []
    while buffer.tell() < len(raw):
        if buffer.read(1) == b"":
            break
        buffer.seek(-1, io.SEEK_CUR)
        try:
            handle = gzip.GzipFile(fileobj=buffer, mode="rb")
            parts.append(handle.read())
            handle.close()
        except (EOFError, gzip.BadGzipFile, OSError):
            break
    return b"".join(parts)


def read_recording(path: Path) -> list[dict[str, Any]]:
    """Decompress concatenated gzip members back into JSON objects."""
    target = Path(path)
    if not target.is_file():
        return []
    raw = target.read_bytes()
    if not raw:
        return []
    text = _gunzip_members(raw).decode("utf-8")
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if isinstance(item, dict):
            rows.append(item)
    return rows


class _Recorder:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _write(self, payload: dict[str, Any]) -> None:
        try:
            append_recording_line(self.path, payload)
        except Exception:
            return

    def on_request(self, info: AttemptInfo) -> None:
        self._write(
            {
                "kind": "request",
                "run_id": info.invoke_id,
                "worker_id": info.worker_id,
                "invoke_id": info.invoke_id,
                "attempt_index": info.attempt_index,
                "attempt_id": info.attempt_id,
                "use_case": info.use_case,
                "model": info.model,
                "payload": info.payload,
            }
        )

    def on_sent(self, info: AttemptInfo) -> None:
        request = current_sent_request()
        with _SEND_GUARD:
            send_index = _SEND_INDEX.get(info.attempt_id, 0) + 1
            _SEND_INDEX[info.attempt_id] = send_index
        body_b64 = None
        body_sha = None
        unavailable = None
        method = ""
        url = ""
        try:
            if request is not None:
                method = str(getattr(request, "method", "") or "")
                url = str(getattr(request, "url", "") or "")
                content = request.content
                if isinstance(content, str):
                    raw = content.encode("utf-8")
                else:
                    raw = bytes(content or b"")
                body_b64 = base64.b64encode(raw).decode("ascii")
                body_sha = hashlib.sha256(raw).hexdigest()
        except Exception as exc:
            body_b64 = None
            body_sha = None
            unavailable = type(exc).__name__
        row: dict[str, Any] = {
            "kind": "sent",
            "worker_id": info.worker_id,
            "attempt_id": info.attempt_id,
            "send_index": send_index,
            "method": method,
            "url": url,
            "body_sha256": body_sha,
            "body_b64": body_b64,
        }
        if unavailable:
            row["body_unavailable"] = unavailable
        self._write(row)

    def on_result(self, info: AttemptInfo, response: Any, usage: dict[str, Any]) -> None:
        message = _first_message(response)
        self._write(
            {
                "kind": "response",
                "worker_id": info.worker_id,
                "attempt_id": info.attempt_id,
                "content": _message_content(message),
                "tool_calls": list(getattr(message, "tool_calls", None) or []),
                "response_metadata": dict(getattr(message, "response_metadata", None) or {}),
                "usage": dict(usage or {}),
            }
        )

    def on_error(self, info: AttemptInfo, exc: BaseException) -> None:
        hooked = info.attempt_id in _SEND_INDEX
        sent = bool(hooked) and not attempt_not_sent(exc)
        self._write(
            {
                "kind": "error",
                "worker_id": info.worker_id,
                "attempt_id": info.attempt_id,
                "error_class": type(exc).__name__,
                "message": str(exc),
                "sent": sent,
            }
        )


def _first_message(response: Any) -> Any:
    generations = getattr(response, "generations", None) or []
    for gen_list in generations:
        for gen in gen_list:
            message = getattr(gen, "message", None)
            if message is not None:
                return message
    return response


def _message_content(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return str(content or "")


@contextmanager
def record_model_io(path: Path) -> Iterator[Path]:
    """Install the recorder for this scope. Observes only; it does not call the model."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    recorder = _Recorder(target)
    with observe_attempts(recorder):
        yield target


__all__ = [
    "append_recording_line",
    "read_recording",
    "record_model_io",
]
