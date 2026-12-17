"""What the lead model was actually sent on each turn.

``RunCostCallback.on_chat_model_start`` sees the final request messages, after
offload, clearing, reset and the state message. One row per request goes to
``context_requests.jsonl``. Rows stay small: tool results and thoughts are
only listed by call id (their text is in the lead's step record). Text is kept
for what the log cannot supply: system and task messages, the state message,
handoff notices, and cleared or offloaded placeholders. Each text is written
once per process and found again by its hash.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Iterable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agent_harness.context_clear import is_cleared_stub
from graph_building.context_offload import is_offloaded
from graph_building.paths import CONTEXT_REQUESTS_FILENAME


_APPEND_LOCK = threading.Lock()


def _text(message: BaseMessage) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
        return "\n".join(part for part in parts if part)
    return str(content or "")


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:16]


def _call_ids(message: AIMessage) -> list[str]:
    ids = []
    for call in message.tool_calls or []:
        value = call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
        if value:
            ids.append(str(value))
    return ids


def request_entries(
    messages: Iterable[BaseMessage],
    seen: set[str],
) -> list[dict[str, Any]]:
    """One compact entry per request message. `seen` holds hashes already written."""
    entries: list[dict[str, Any]] = []
    for message in messages:
        text = _text(message)
        digest = _digest(text)
        entry: dict[str, Any] = {"n": len(text), "h": digest}
        keep_text = False
        if isinstance(message, ToolMessage):
            entry["r"] = "tool"
            entry["id"] = str(getattr(message, "tool_call_id", "") or "")
            entry["name"] = str(getattr(message, "name", "") or "")
            keep_text = is_cleared_stub(text) or is_offloaded(message)
            if keep_text:
                entry["stub"] = True
        elif isinstance(message, AIMessage):
            entry["r"] = "ai"
            ids = _call_ids(message)
            entry["ids"] = ids
            keep_text = not ids
        elif isinstance(message, SystemMessage):
            entry["r"] = "system"
            keep_text = True
        else:
            entry["r"] = "human"
            keep_text = True
        if getattr(message, "id", None) and entry["r"] in {"system", "human"}:
            entry["mid"] = str(message.id)
        if keep_text and digest not in seen:
            entry["t"] = text
            seen.add(digest)
        entries.append(entry)
    return entries


def record_request(
    run_path: Path,
    *,
    checkpoint: int,
    turn: int,
    messages: Iterable[BaseMessage],
    seen: set[str],
) -> None:
    row = {
        "checkpoint_index": int(checkpoint),
        "turn": int(turn),
        "messages": request_entries(messages, seen),
    }
    line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
    path = Path(run_path) / CONTEXT_REQUESTS_FILENAME
    with _APPEND_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)


def load_request(
    run_dir: Path | str,
    checkpoint: int,
    turn: int,
) -> tuple[list[dict[str, Any]], dict[str, str]] | None:
    """Entries of the last request recorded for the turn, and every text by hash."""
    path = Path(run_dir) / CONTEXT_REQUESTS_FILENAME
    if not path.is_file():
        return None
    texts: dict[str, str] = {}
    found: list[dict[str, Any]] | None = None
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            entries = [item for item in row.get("messages") or [] if isinstance(item, dict)]
            for item in entries:
                if "t" in item and "h" in item:
                    texts[str(item["h"])] = str(item["t"])
            if row.get("checkpoint_index") == checkpoint and row.get("turn") == turn:
                found = entries
    if found is None:
        return None
    return found, texts
