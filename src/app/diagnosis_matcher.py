"""LLM review of greedy diagnosis pre-pairs.

Exact name matches never reach the model. The model sees the remaining
pre-pairs best first, plus leftovers, and records one-to-one decisions with
the Compare diagnoses model (``diagnosis_matching``). Tests replace
``invoke_diagnosis_matcher``.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from graph_building.repeatability import diagnosis_match_packet

_API_KEY_MESSAGE = "Set API_KEY before matching diagnoses."
_FAILED_MESSAGE = "Diagnosis matching failed."
# One round per open diagnosis, with a spare, and a hard stop.
_MIN_ROUNDS = 4
_MAX_ROUNDS = 40


class MatchBook:
    """One-to-one decisions. A reused diagnosis is rejected, not overwritten."""

    def __init__(self, ids_a: list[str], ids_b: list[str]) -> None:
        self.ids_a = set(ids_a)
        self.ids_b = set(ids_b)
        self.order_a = list(ids_a)
        self.order_b = list(ids_b)
        self.used_a: set[str] = set()
        self.used_b: set[str] = set()
        self.pairs: list[dict[str, str]] = []

    def complete(self) -> bool:
        return self.used_a == self.ids_a and self.used_b == self.ids_b

    def record(self, action: str, diagnosis_a: str, diagnosis_b: str, reason: str) -> str:
        kind = str(action or "").strip().lower()
        left = str(diagnosis_a or "").strip()
        right = str(diagnosis_b or "").strip()
        why = str(reason or "").strip()
        if kind == "pair":
            return self._pair(left, right, why)
        if kind == "unmatch":
            return self._unmatch(left, right)
        return _tool_result(False, "action must be pair or unmatch.")

    def decisions(self) -> dict[str, Any]:
        paired_a = {row["a"] for row in self.pairs}
        paired_b = {row["b"] for row in self.pairs}
        return {
            "pairs": list(self.pairs),
            "unmatched_a": [item for item in self.order_a if item not in paired_a],
            "unmatched_b": [item for item in self.order_b if item not in paired_b],
        }

    def _pair(self, left: str, right: str, reason: str) -> str:
        if not left or not right:
            return _tool_result(False, "A pair needs both diagnoses.")
        if not reason:
            return _tool_result(False, "A pair needs a reason.")
        if left not in self.ids_a or right not in self.ids_b:
            return _tool_result(False, "Unknown diagnosis id.")
        reused = _reused(left, right, self._paired_a(), self._paired_b())
        if reused:
            return _tool_result(False, f"Already paired: {reused}. Matching is one-to-one.")
        decided = _reused(left, right, self.used_a, self.used_b)
        if decided:
            return _tool_result(False, f"Already decided: {decided}.")
        self.used_a.add(left)
        self.used_b.add(right)
        self.pairs.append({"a": left, "b": right, "reason": reason})
        return _tool_result(True, "")

    def _unmatch(self, left: str, right: str) -> str:
        if bool(left) == bool(right):
            return _tool_result(False, "An unmatch names one diagnosis.")
        if left:
            if left not in self.ids_a:
                return _tool_result(False, "Unknown diagnosis id.")
            if left in self._paired_a():
                return _tool_result(False, f"Already paired: {left}. Matching is one-to-one.")
            if left in self.used_a:
                return _tool_result(False, f"Already decided: {left}.")
            self.used_a.add(left)
            return _tool_result(True, "")
        if right not in self.ids_b:
            return _tool_result(False, "Unknown diagnosis id.")
        if right in self._paired_b():
            return _tool_result(False, f"Already paired: {right}. Matching is one-to-one.")
        if right in self.used_b:
            return _tool_result(False, f"Already decided: {right}.")
        self.used_b.add(right)
        return _tool_result(True, "")

    def _paired_a(self) -> set[str]:
        return {row["a"] for row in self.pairs}

    def _paired_b(self) -> set[str]:
        return {row["b"] for row in self.pairs}


def _reused(left: str, right: str, used_a: set[str], used_b: set[str]) -> str:
    if left in used_a:
        return left
    if right in used_b:
        return right
    return ""


def _tool_result(ok: bool, error: str) -> str:
    if ok:
        return json.dumps({"ok": True})
    return json.dumps({"ok": False, "error": error})


def _record_tool(book: MatchBook):
    @tool
    def record_match(action: str, diagnosis_a: str = "", diagnosis_b: str = "", reason: str = "") -> str:
        """Record one diagnosis decision.

        action is "pair" or "unmatch".
        A pair needs diagnosis_a, diagnosis_b, and a reason, and it is rejected
        when either diagnosis is already paired. An unmatch names exactly one
        diagnosis. Anything never recorded stays unmatched.
        """
        return book.record(action, diagnosis_a, diagnosis_b, reason)

    return record_match


def _round_limit(open_count: int) -> int:
    return min(_MAX_ROUNDS, max(_MIN_ROUNDS, int(open_count) + 1))


def _prompt(packet: dict[str, Any]) -> str:
    lines = [
        "You match diagnoses from two knowledge bases that were built from the same literature.",
        "Proposed pairs are listed best first. Pairs further down the list are weaker.",
        "You decide which pairs to keep, which to switch, and which to cut.",
        "Each proposed pair includes both diagnoses' descriptions and the quotes they cite.",
        "Diagnoses with no proposed partner are listed after the pairs.",
        "Diagnoses that already match are omitted. Do not invent ids.",
        "Use only the descriptions and quotes below.",
        "",
        "Call record_match once for every decision:",
        '- action "pair" records that two diagnoses are the same diagnosis. Give both ids and a short reason.',
        '- action "unmatch" records that one diagnosis has no counterpart. Give that one id.',
        "Matching is one-to-one. The tool rejects a pair that reuses a diagnosis already paired.",
        "Anything you never address stays unmatched.",
        "",
        "Proposed pairs, best first:",
    ]
    candidates = packet.get("candidates") or []
    if not candidates:
        lines.append("(none)")
    for index, row in enumerate(candidates, start=1):
        lines.append(f"{index}.")
        lines.extend(_detail_lines("A", row.get("a_detail") or {}))
        lines.extend(_detail_lines("B", row.get("b_detail") or {}))
    lines.append("")
    lines.append("Unpaired diagnoses on side A:")
    lines.extend(_detail_block(packet.get("leftover_a") or []))
    lines.append("")
    lines.append("Unpaired diagnoses on side B:")
    lines.extend(_detail_block(packet.get("leftover_b") or []))
    return "\n".join(lines)


def _detail_block(rows: list[Any]) -> list[str]:
    if not rows:
        return ["(none)"]
    lines: list[str] = []
    for row in rows:
        if isinstance(row, dict):
            lines.extend(_detail_lines("-", row))
    return lines or ["(none)"]


def _detail_lines(side: str, detail: dict[str, Any]) -> list[str]:
    quotes = detail.get("quotes") if isinstance(detail.get("quotes"), list) else []
    shown = "; ".join(str(item) for item in quotes if str(item).strip()) or "(none)"
    return [
        f"  {side} id: {detail.get('id') or ''}",
        f"  {side} name: {detail.get('name') or ''}",
        f"  {side} description: {detail.get('description') or ''}",
        f"  {side} quotes: {shown}",
    ]


def _call_parts(call: Any) -> tuple[str, dict[str, Any], str]:
    if isinstance(call, dict):
        name = str(call.get("name") or "")
        args = call.get("args") or {}
        call_id = str(call.get("id") or name or "record_match")
    else:
        name = str(getattr(call, "name", "") or "")
        args = getattr(call, "args", {}) or {}
        call_id = str(getattr(call, "id", "") or name or "record_match")
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            parsed = {}
        args = parsed
    if not isinstance(args, dict):
        args = {}
    return name, args, call_id


def invoke_diagnosis_matcher(
    prompt: str,
    record_tool: Any,
    *,
    max_rounds: int = _MIN_ROUNDS,
    done: Any = None,
) -> None:
    """Drive the Compare diagnoses model. Tests replace this function."""
    from ecgpipeline.llm_settings import chat_openai, connection_for

    conn = connection_for("diagnosis_matching")
    if conn.openrouter and not conn.api_key:
        raise RuntimeError(_API_KEY_MESSAGE)
    llm = chat_openai("diagnosis_matching", timeout=120, max_retries=2)
    bound = llm.bind_tools([record_tool])
    messages: list[Any] = [HumanMessage(content=prompt)]
    limit = max(_MIN_ROUNDS, int(max_rounds))
    for _ in range(limit):
        response = bound.invoke(messages)
        messages.append(response)
        calls = list(getattr(response, "tool_calls", None) or [])
        if not calls:
            return
        for call in calls:
            name, args, call_id = _call_parts(call)
            if name != "record_match":
                output = _tool_result(False, "Unknown tool. Use record_match.")
            else:
                try:
                    output = record_tool.invoke(args)
                except Exception as exc:
                    output = _tool_result(False, str(exc)[:240])
            messages.append(ToolMessage(content=str(output), tool_call_id=call_id))
        if callable(done) and done():
            return


def run_diagnosis_matcher(graph_a: Any, graph_b: Any) -> dict[str, Any]:
    """Review pre-pairs. Returns pairs plus every diagnosis the model left unmatched."""
    packet = diagnosis_match_packet(graph_a, graph_b)
    ids_a = [str(item.get("id") or "") for item in packet["open_a"] if item.get("id")]
    ids_b = [str(item.get("id") or "") for item in packet["open_b"] if item.get("id")]
    book = MatchBook(ids_a, ids_b)
    if book.complete():
        return book.decisions()
    record_tool = _record_tool(book)
    invoke_diagnosis_matcher(
        _prompt(packet),
        record_tool,
        max_rounds=_round_limit(len(ids_a) + len(ids_b)),
        done=book.complete,
    )
    return book.decisions()


def match_saved(path_a: str, path_b: str) -> dict[str, Any]:
    """Run the matcher on two GraphML files and replace their saved decisions."""
    from graph_building.graph_saving import load_graphml

    from app.diagnosis_match_cache import save_match_cache

    try:
        decisions = run_diagnosis_matcher(load_graphml(path_a), load_graphml(path_b))
    except RuntimeError as exc:
        if str(exc) == _API_KEY_MESSAGE:
            raise
        raise RuntimeError(_FAILED_MESSAGE) from None
    except Exception:
        raise RuntimeError(_FAILED_MESSAGE) from None
    save_match_cache(path_a, path_b, decisions)
    return {
        "pairs": decisions["pairs"],
        "unmatched_a": decisions["unmatched_a"],
        "unmatched_b": decisions["unmatched_b"],
    }
