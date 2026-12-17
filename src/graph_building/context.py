"""Context compression helpers for orchestrators and sub-agent histories."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from graph_building.run_state import MEMORY_STORE, mutate_store, store_payload


def _token_heuristic(text: str) -> int:
    """Very rough token estimate (4 chars/token)."""
    return max(1, len(text) // 4)


def summarize_subagent_history(
    history: Sequence[Mapping[str, Any]],
    max_tokens: int = 1500,
    llm_summarize_fn: Any | None = None,
) -> str:
    """Compress a sub-agent message/tool history into a brief for the orchestrator.

    If `llm_summarize_fn` is provided, it is called with a prompt string and should
    return a summary string. Otherwise a deterministic truncation/extraction is used.
    """
    if not history:
        return "No sub-agent history."

    # Build a compact transcript
    lines: list[str] = []
    for turn in history:
        role = turn.get("role", turn.get("type", "unknown"))
        content = turn.get("content") or turn.get("result") or turn.get("observation") or ""
        tool_calls = turn.get("tool_calls") or turn.get("actions")
        if tool_calls:
            for tc in tool_calls:
                name = tc.get("name") or tc.get("tool", "tool")
                args = tc.get("args") or tc.get("arguments", {})
                lines.append(f"[{role}] {name}({args}) -> {content}")
        else:
            lines.append(f"[{role}] {content}")

    transcript = "\n".join(lines)

    if llm_summarize_fn is None:
        # Deterministic fallback: keep first and last portions, drop the middle.
        tokens = _token_heuristic(transcript)
        if tokens <= max_tokens:
            return transcript

        budget = max_tokens // 2
        front = transcript[: budget * 4]
        back = transcript[-(budget * 4) :]
        return (
            f"[Sub-agent history truncated from ~{tokens} tokens]\n"
            f"--- start ---\n{front}\n"
            f"... ({len(transcript) - len(front) - len(back)} chars omitted) ...\n"
            f"--- end ---\n{back}"
        )

    prompt = (
        "Summarize the following sub-agent execution history for an orchestrator. "
        "Keep only: what the sub-agent was asked to do, the key facts or decisions it produced, "
        "and any errors or open questions. Be concise.\n\n"
        f"{transcript}"
    )
    return str(llm_summarize_fn(prompt))


def summarize_memory_category(
    memory_file: Path,
    category: str,
    max_notes: int = 20,
    llm_summarize_fn: Any | None = None,
) -> str:
    """Return a compressed version of a memory category.

    If `llm_summarize_fn` is provided, it receives the concatenated notes and should
    return a summary. Otherwise the most recent `max_notes` are returned.
    """
    run_dir = Path(memory_file).parent if Path(memory_file).name == "memory.json" else Path(memory_file)
    data = store_payload(run_dir, MEMORY_STORE)
    rows = [r for r in data.get("memory", []) if r.get("category") == category]
    if not rows:
        return f"No notes in category '{category}'."

    rows.sort(key=lambda r: r.get("timestamp", ""))
    selected = rows[-max_notes:]
    text = "\n".join(f"- {r.get('note', '')}" for r in selected)

    if llm_summarize_fn is None or len(selected) <= 3:
        return text

    prompt = (
        f"Summarize the following notes from memory category '{category}' into a short, "
        "actionable brief. Preserve specific facts, names, and numerical thresholds.\n\n"
        f"{text}"
    )
    return str(llm_summarize_fn(prompt))


def compress_memory_category(
    memory_file: Path,
    category: str,
    llm_compress_fn: Any,
) -> str:
    """Replace a memory category with a compressed summary produced by `llm_compress_fn`."""
    run_dir = Path(memory_file).parent if Path(memory_file).name == "memory.json" else Path(memory_file)
    data = store_payload(run_dir, MEMORY_STORE)
    rows = [r for r in data.get("memory", []) if r.get("category") == category]
    if not rows:
        return f"No notes in category '{category}'."

    text = "\n".join(f"- {r.get('note', '')}" for r in rows)
    prompt = (
        f"Compress the following memory category '{category}' into the shortest possible "
        "set of bullet points that preserves all unique facts. Output only the bullet points.\n\n"
        f"{text}"
    )
    summary = str(llm_compress_fn(prompt))

    from datetime import datetime, timezone

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "note": f"[COMPRESSED]\n{summary}",
    }

    def apply(current: dict[str, Any]) -> dict[str, Any]:
        kept = [r for r in current.get("memory", []) if r.get("category") != category]
        kept.append(entry)
        return {**current, "memory": kept}

    mutate_store(run_dir, MEMORY_STORE, apply, label="memory")
    return summary
