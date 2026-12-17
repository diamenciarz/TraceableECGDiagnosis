"""Shared LangChain middleware for V3/V4 agents."""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    SummarizationMiddleware,
)


def extraction_middleware(llm: Any, trigger_tokens: int = 80_000) -> list[Any]:
    """Context editing + summarization. Does not compress memory.json.

    Raise ``trigger_tokens`` on long Grok runs so prefix cache is not
    invalidated by rewriting earlier messages.
    """
    return [
        ContextEditingMiddleware(
            edits=[ClearToolUsesEdit(trigger=trigger_tokens, keep=6)],
        ),
        SummarizationMiddleware(
            model=llm,
            trigger=("tokens", trigger_tokens),
            keep=("messages", 20),
        ),
    ]
