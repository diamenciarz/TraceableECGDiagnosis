"""OpenRouter ``usage.cost`` helpers shared by extraction and knowledge-base building."""

from __future__ import annotations

import contextvars
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.jsonl import read_jsonl_dicts
from run_records.money import row_cost_usd, set_row_cost_usd

# The job's cost hook (graph_building.cost.EvaluationCostHook), kept at layer 0 so
# the retry path can reach it without importing upward.
EVALUATION_COST_HOOK: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "graph_building_evaluation_cost_hook",
    default=None,
)


def as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def is_list_price_estimate(row: dict[str, Any]) -> bool:
    """True for token×rate rows. Provider ``usage.cost`` and token-only rows stay."""
    if row.get("usd_source") == "provider":
        return False
    if "input_usd_per_million" in row or "output_usd_per_million" in row:
        return True
    return row_cost_usd(row) is not None


def provider_usd(row: dict[str, Any]) -> float | None:
    """Dollar charge reported by the provider. List-price estimates are not a charge."""
    if row.get("usd_source") != "provider":
        return None
    return row_cost_usd(row)


def provider_total(rows: list[dict[str, Any]]) -> float | None:
    charges = [provider_usd(row) for row in rows]
    found = [item for item in charges if item is not None]
    if not found:
        return None
    return round(sum(found), 8)


def with_provider_usd(row: dict[str, Any], usd: float | None) -> dict[str, Any]:
    if usd is not None:
        set_row_cost_usd(row, float(usd))
        row["usd_source"] = "provider"
    return row


def token_totals(rows: list[dict[str, Any]]) -> tuple[int, int]:
    prompt = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    completion = sum(int(row.get("completion_tokens") or 0) for row in rows)
    return prompt, completion


def charges_known(rows: list[dict[str, Any]]) -> bool:
    """True when at least one row carries a provider dollar charge."""
    return any(provider_usd(row) is not None for row in rows)


def _empty_cost() -> dict[str, Any]:
    """Cost-panel payload when a run has no charge series yet."""
    return {
        "points": [],
        "cost_known": False,
        "total_usd": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "by_category": {},
        "tools": [],
        "files": [],
        "lead_usd": None,
        "subagents_usd": None,
        "lead_prompt_tokens": 0,
        "lead_cached_tokens": 0,
        "lead_cache_write_tokens": 0,
        "lead_cache_hit_rate": None,
        "lead_completion_tokens": 0,
        "subagents_prompt_tokens": 0,
        "subagents_completion_tokens": 0,
        "by_turn_subagents": [],
    }


empty_cost = _empty_cost


def _merge_usage_dict(usage: dict[str, Any], nested: Any) -> None:
    if isinstance(nested, dict):
        usage.update(nested)


def _merge_message_usage(usage: dict[str, Any], message: Any) -> None:
    if message is None:
        return
    meta = getattr(message, "usage_metadata", None) or {}
    if isinstance(meta, dict):
        usage.update({key: value for key, value in meta.items() if value is not None})
    resp_meta = getattr(message, "response_metadata", None) or {}
    if isinstance(resp_meta, dict):
        _merge_usage_dict(usage, resp_meta.get("token_usage") or resp_meta.get("usage"))


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
    return None


def _cache_token_counts(usage: dict[str, Any]) -> tuple[int, int]:
    """Cache reads and cache writes. ``prompt_tokens_details`` wins over message metadata."""
    cached: int | None = None
    written: int | None = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        if "cached_tokens" in details:
            cached = _optional_int(details.get("cached_tokens"))
        if "cache_write_tokens" in details:
            written = _optional_int(details.get("cache_write_tokens"))
    input_details = usage.get("input_token_details")
    if isinstance(input_details, dict):
        if cached is None and "cache_read" in input_details:
            cached = _optional_int(input_details.get("cache_read"))
        if written is None and "cache_creation" in input_details:
            written = _optional_int(input_details.get("cache_creation"))
    return max(0, cached or 0), max(0, written or 0)


def usage_from_response(response: Any) -> dict[str, Any]:
    """Read token counts and OpenRouter ``usage.cost`` from a chat response."""
    usage: dict[str, Any] = {}
    if isinstance(response, dict):
        raw = response.get("raw")
        if raw is not None:
            return usage_from_response(raw)
        _merge_usage_dict(usage, response.get("token_usage") or response.get("usage"))
    llm_output = getattr(response, "llm_output", None) or {}
    if isinstance(llm_output, dict):
        _merge_usage_dict(usage, llm_output.get("token_usage") or llm_output.get("usage"))
    _merge_message_usage(usage, response)
    generations = getattr(response, "generations", None) or []
    for gen_list in generations:
        for gen in gen_list:
            _merge_message_usage(usage, getattr(gen, "message", None))
    prompt = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    completion = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    reasoning = int(
        usage.get("reasoning")
        or usage.get("reasoning_tokens")
        or usage.get("output_reasoning_tokens")
        or 0
    )
    details = usage.get("output_token_details")
    if isinstance(details, dict):
        reasoning = int(details.get("reasoning") or details.get("reasoning_tokens") or reasoning)
    cached, cache_write = _cache_token_counts(usage)
    return {
        "prompt": prompt,
        "completion": completion,
        "reasoning": reasoning,
        "cached": cached,
        "cache_write": cache_write,
        "cost": as_float(usage.get("cost")),
    }


def response_text(response: Any) -> str:
    """The text of one model response: an AI message, a chat result or a chat completion payload."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        raw = response.get("raw")
        if raw is not None:
            return response_text(raw)
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0] if isinstance(choices[0], dict) else {}
            return response_text(first.get("message") or first.get("text") or "")
        return response_text(response.get("content") or response.get("text") or "")
    generations = getattr(response, "generations", None)
    if generations:
        first = generations[0]
        first = first[0] if isinstance(first, (list, tuple)) and first else first
        message = getattr(first, "message", None)
        return response_text(message if message is not None else getattr(first, "text", ""))
    content = getattr(response, "content", None)
    if isinstance(content, list):
        return "".join(
            str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in content
        )
    if content is not None:
        return str(content)
    return str(getattr(response, "text", "") or "")


def response_text_sha256(text: str) -> str:
    """SHA-256 (hex) of a response's text; the tie-breaker for copy detection (STA-470)."""
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _provider_reasoning(message: Any) -> tuple[str, Any]:
    """Reasoning text and ``reasoning_details`` the provider returned on one choice message."""
    if not isinstance(message, dict):
        return "", None
    details = message.get("reasoning_details")
    text = ""
    for key in ("reasoning", "reasoning_content"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            text = value
            break
    if not text and isinstance(details, list):
        pieces = []
        for item in details:
            if isinstance(item, dict):
                value = item.get("text") or item.get("summary")
                if isinstance(value, str) and value.strip():
                    pieces.append(value)
        text = "\n".join(pieces)
    return text, details if isinstance(details, list) and details else None


def attach_provider_reasoning(result: Any, response: Any) -> Any:
    """Copy OpenRouter ``reasoning`` / ``reasoning_details`` onto the stored AI message.

    LangChain's OpenAI adapter drops those fields, so the billed ``reasoning_tokens``
    had no text behind them. The text goes to ``additional_kwargs["reasoning_content"]``
    (and ``reasoning_details`` when present), which ``work/steps/<id>/messages.jsonl``
    persists. Nothing is invented: a response without the fields leaves the message as is.
    """
    if isinstance(response, dict):
        payload = response
    else:
        dump = getattr(response, "model_dump", None)
        payload = dump(warnings=False) if callable(dump) else {}
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list):
        return result
    for generation, choice in zip(getattr(result, "generations", None) or [], choices):
        message = getattr(generation, "message", None)
        if message is None or not isinstance(choice, dict):
            continue
        text, details = _provider_reasoning(choice.get("message"))
        if text:
            message.additional_kwargs["reasoning_content"] = text
        if details is not None:
            message.additional_kwargs["reasoning_details"] = details
    return result


def apply_cost_cumulatives(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total = 0.0
    prompt_total = 0
    completion_total = 0
    for row in rows:
        prompt_total += int(row.get("prompt_tokens") or 0)
        completion_total += int(row.get("completion_tokens") or 0)
        row["prompt_tokens_cumulative"] = prompt_total
        row["completion_tokens_cumulative"] = completion_total
        usd = provider_usd(row)
        if usd is None:
            row.pop("cost_usd", None)
            row.pop("usd", None)
            row["usd_cumulative"] = None
        else:
            total += usd
            set_row_cost_usd(row, round(usd, 8))
            row["usd_cumulative"] = round(total, 8)
    return rows


def append_jsonl_row(path: Path, row: dict[str, Any], *, create_parent: bool = True) -> dict[str, Any]:
    from ecgpipeline.atomic_io import append_text

    payload = {"at": datetime.now(timezone.utc).isoformat(), **row}
    append_text(path, json.dumps(payload, ensure_ascii=False), create_parent=create_parent)
    return payload
