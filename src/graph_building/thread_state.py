"""Persist and restore the LangChain message thread for a builder run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.load import dumpd, load as load_lc
from langchain_core.messages import BaseMessage

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.file_queue import file_access
from graph_building.paths import MESSAGES_FILENAME


def messages_path(run_path: Path) -> Path:
    return Path(run_path) / MESSAGES_FILENAME


def save_messages(run_path: Path, messages: list[Any]) -> Path | None:
    """Dump LangChain messages so a later continue can resume the same thread."""
    serializable: list[Any] = []
    for message in messages:
        if not isinstance(message, BaseMessage):
            return None
        if str(getattr(message, "type", "") or "").lower() in {"remove", "remover"}:
            continue
        if getattr(message, "type", "") == "tool" and getattr(message, "artifact", None) is not None:
            # The true body of a pointered result is for the run log, not for the thread file.
            message = message.model_copy(update={"artifact": None})
        serializable.append(dumpd(message))
    if not serializable:
        return None
    path = messages_path(run_path)
    replace_text(path, json.dumps(serializable, ensure_ascii=False) + "\n")
    return path


def load_messages(run_path: Path) -> list[BaseMessage] | None:
    path = messages_path(run_path)
    with file_access(path):
        if not path.is_file():
            return None
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, list) or not payload:
        return None
    messages: list[BaseMessage] = []
    for item in payload:
        loaded = load_lc(item, allowed_objects="messages")
        if not isinstance(loaded, BaseMessage):
            return None
        messages.append(loaded)
    return messages


def has_resumable_thread(run_path: Path) -> bool:
    return messages_path(run_path).is_file() and bool(load_messages(run_path))
