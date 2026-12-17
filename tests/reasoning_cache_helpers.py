"""Build reasoning-cache entries the way the production writers do (STA-423).

A saved entry carries the agent it ran under and the inputs it was keyed by.
Tests that save an entry directly use this instead of a blank
``ReasoningCacheEntry``, which the writer now refuses.
"""

from __future__ import annotations

from typing import Any

from app.reasoning_cache import ReasoningCacheEntry, current_reasoning_inputs, reasoning_cache_identity


def keyed_entry(
    signal_id: str,
    graph_path: str,
    *,
    agent: str = "V10",
    strategy: str | None = None,
    **fields: Any,
) -> ReasoningCacheEntry:
    """An entry with the agent, graph, signal and current inputs for (agent, strategy)."""
    chosen_agent, chosen_strategy = reasoning_cache_identity(agent, strategy)
    entry = ReasoningCacheEntry(**fields)
    entry.agent_version = chosen_agent
    entry.graph_path = graph_path
    entry.signal_id = signal_id
    entry.inputs = current_reasoning_inputs(
        signal_id, graph_path, agent_version=chosen_agent, strategy=chosen_strategy
    )
    return entry
