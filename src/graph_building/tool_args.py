"""Full copies of tool-call arguments that the high-mark clear cut from the lead's context.

At a clear, the arguments of every completed call older than the kept pairs are
replaced by a short stub that keeps the tool name, the call id, the size they were
cut from, and how to read them back. The original is appended to
``tool_args.jsonl`` first, one line per call, and ``read_tool_args`` returns it
byte for byte. Nothing here runs on an ordinary turn.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from agent_harness.context_clear import (
    CLEARED_STUB_PREFIX,
    as_call,
    complete_tool_pairs,
    latest_turn_pair_ids,
    result_text,
)
from ecgpipeline.atomic_io import append_text, read_text_locked
from graph_building.context_editing import TREE_WRITE_TOOLS, tree_write_committed
from graph_building.context_offload import ARGS_CUT_KEY, call_args_offloaded
from graph_building.paths import TOOL_ARGS_FILENAME

_CUT_FROM = "arguments cut from "


def _result_committed(name: str, text: str) -> bool:
    """A committed write, also after the clear replaced its result with a one-line stub."""
    prefix = f"{CLEARED_STUB_PREFIX}{name} result: "
    body = str(text or "").strip()
    if body.startswith(prefix):
        body = body[len(prefix) :]
    return tree_write_committed(body)


def serialise_args(args: Any) -> str:
    """The stored form of a call's arguments: the string itself, else JSON text."""
    if isinstance(args, str):
        return args
    return json.dumps(args, ensure_ascii=False)


def args_cut_stub(name: str, call_id: str, chars: int) -> dict[str, str]:
    """Stand-in arguments: tool, call id, original size, and how to read them."""
    return {
        ARGS_CUT_KEY: (
            f"{name} call {call_id}: {_CUT_FROM}{int(chars)} characters. "
            f"read_tool_args with call_id {call_id} returns the full arguments."
        )
    }


def args_cut_chars(args: Any) -> int | None:
    """Size recorded in a stub, or None when ``args`` is not one."""
    if not isinstance(args, Mapping):
        return None
    text = args.get(ARGS_CUT_KEY)
    if not isinstance(text, str) or _CUT_FROM not in text:
        return None
    tail = text.split(_CUT_FROM, 1)[1].split(" ", 1)[0]
    return int(tail) if tail.isdigit() else None


class ToolArgsArchive:
    """``tool_args.jsonl`` of one run: append at the clear, read on request."""

    def __init__(self, run_path: Path) -> None:
        self.path = Path(run_path) / TOOL_ARGS_FILENAME

    def _rows(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        # Rows end at "\n" only: json.dumps(ensure_ascii=False) leaves U+2028, U+2029 and U+0085
        # raw inside a string, and str.splitlines() would cut a row at each of them.
        return [json.loads(line) for line in read_text_locked(self.path).split("\n") if line.strip()]

    def stored_ids(self) -> set[str]:
        return {str(row.get("call_id") or "") for row in self._rows()}

    def append(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """One line per call: call_id, name, chars, args. Written before any stub is placed."""
        known = self.stored_ids()
        for row in rows:
            call_id = str(row["call_id"])
            if call_id in known:
                continue
            known.add(call_id)
            append_text(
                self.path,
                json.dumps(
                    {
                        "call_id": call_id,
                        "name": str(row["name"]),
                        "chars": int(row["chars"]),
                        "args": str(row["args"]),
                    },
                    ensure_ascii=False,
                ),
            )

    def read(self, call_id: str) -> str | None:
        """The stored arguments text for one call id, or None when it is not stored."""
        wanted = str(call_id)
        for row in self._rows():
            if str(row.get("call_id") or "") == wanted:
                return str(row.get("args"))
        return None


def shorten_old_call_args(
    messages: Sequence[BaseMessage],
    *,
    keep_pairs: int,
    archive: ToolArgsArchive,
) -> tuple[list[BaseMessage], list[str]]:
    """Cut the arguments of every completed call older than the kept pairs.

    Kept pairs are the newest turn's calls and the last ``keep_pairs`` completed
    calls. A ``propose_tree`` call is cut only when its result is committed; a
    call is cut only when the stub is smaller than its arguments. The originals
    are appended to the archive before any stub is placed.
    """
    pairs = complete_tool_pairs(messages)
    keep = max(0, int(keep_pairs))
    kept = set(latest_turn_pair_ids(messages)) | {cid for cid, _ in (pairs[-keep:] if keep else [])}
    names = dict(pairs)
    planned: dict[str, dict[str, Any]] = {}
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            payload = as_call(call)
            call_id = str(payload.get("id") or "")
            if not call_id or call_id in kept or call_id in planned or call_id not in names:
                continue
            args = payload.get("args")
            if call_args_offloaded(args):
                continue
            name = names[call_id]
            if name in TREE_WRITE_TOOLS and not _result_committed(name, result_text(messages, call_id)):
                continue
            text = serialise_args(args)
            stub = args_cut_stub(name, call_id, len(text))
            if len(json.dumps(stub, ensure_ascii=False)) >= len(text):
                continue
            planned[call_id] = {"call_id": call_id, "name": name, "chars": len(text), "args": text, "stub": stub}
    if not planned:
        return list(messages), []
    archive.append(list(planned.values()))
    out: list[BaseMessage] = []
    for message in messages:
        if not isinstance(message, AIMessage) or not (message.tool_calls or []):
            out.append(message)
            continue
        calls: list[dict[str, Any]] = []
        touched = False
        for call in message.tool_calls:
            payload = as_call(call)
            row = planned.get(str(payload.get("id") or ""))
            if row is None:
                calls.append(payload)
                continue
            updated = dict(payload)
            updated["args"] = row["stub"]
            calls.append(updated)
            touched = True
        out.append(message.model_copy(update={"tool_calls": calls}) if touched else message)
    return out, list(planned)
