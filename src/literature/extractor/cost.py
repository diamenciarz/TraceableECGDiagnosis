"""Per-LLM-call token/USD logging for extraction runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ecgpipeline.llm_cost import (
    append_jsonl_row,
    apply_cost_cumulatives,
    charges_known,
    is_list_price_estimate,
    provider_total,
    read_jsonl_dicts,
    token_totals,
    usage_from_response,
    with_provider_usd,
)

__all__ = [
    "append_cost",
    "cost_summary",
    "load_cost_series",
    "reset_cost_log",
    "usage_from_response",
]


def append_cost(
    path: Path,
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    phase: str = "",
    usd: float | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": model,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "phase": phase,
    }
    with_provider_usd(row, usd)
    return append_jsonl_row(path, row)


def load_cost_series(path: Path) -> list[dict[str, Any]]:
    rows = [row for row in read_jsonl_dicts(path) if not is_list_price_estimate(row)]
    return apply_cost_cumulatives(rows)


def cost_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens, completion_tokens = token_totals(rows)
    return {
        "points": rows,
        "cost_known": charges_known(rows),
        "total_usd": provider_total(rows),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def reset_cost_log(path: Path, *, keep_toc: bool) -> None:
    """Drop leftover list-price / prior-extract rows. TOC starts a new obtaining log."""
    if not path.is_file():
        return
    if not keep_toc:
        path.unlink()
        return
    kept: list[dict[str, Any]] = []
    for row in read_jsonl_dicts(path):
        if is_list_price_estimate(row):
            continue
        phase = str(row.get("phase") or "")
        if phase == "outline" or phase.startswith("plan"):
            kept.append({key: value for key, value in row.items() if not str(key).endswith("_cumulative")})
    if not kept:
        path.unlink()
        return
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept),
        encoding="utf-8",
    )
