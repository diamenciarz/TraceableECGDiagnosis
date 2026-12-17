"""Builder injections for the V7 shared context middleware."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence, Set
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage

from agent_harness.context import ClosedWork, HandoffPolicy, context_editing_kwargs
from agent_harness.context_clear import (
    FINDING_RESULT_TOOLS,
    cleared_tool_stub,
    extract_section_findings,
    message_text,
)
from graph_building.context_editing import TREE_WRITE_TOOLS
from graph_building.context_offload import (
    context_status_line,
    last_context_usage,
    operator_context_cap,
    agent_context_window,
)
from graph_building.cost import merge_cache_turn_log, set_cache_turn_log
from graph_building.progress import atrack_tool_call, track_tool_call
from graph_building.run_state import commit_point
from graph_building.paths import SKILLS_DIR
from graph_building.section_ledger import (
    ASK_KINDS,
    HANDOFF_LINE_LIMIT,
    LedgerError,
    last_graph_write_line,
    latest_handoff,
    load_ledger,
    render_handoff,
    render_ledger_view,
    render_open_work,
    undecided_finding_ids_by_section,
    write_handoff,
)
from graph_building.paths import SOURCE_SELECTION_FILENAME
from graph_building.source_selection import load_source_selection
from graph_building.sources import file_name_from_source, parse_source_id
from graph_building.tool_args import ToolArgsArchive, shorten_old_call_args
from graph_building.skill_index import (
    gated_tool_names,
    load_skill_catalog,
    load_unlocked_tools,
    model_facing_tools,
    skill_slug,
    unlocked_name_set,
)
from graph_building.tools import load_memory_entries, render_memory_text
from graph_building.unused_nodes import (
    all_sections_closed,
    build_section_index_from_documents,
    build_section_index_from_ledger,
    format_status_unused_line,
    open_section_count,
)


def _as_text(content: Any) -> str:
    return message_text(content)


class BuilderHandoffPolicy:
    """Code-written ledger handoff. V7 does not wait for write_handoff."""

    def __init__(self, run_path: Path) -> None:
        self.run_path = Path(run_path)

    def write(self) -> None:
        write_builder_handoff(self.run_path)


LEANING_LIMIT = 8


def _selection_order(run_path: Path) -> list[str]:
    """Source file names in the run's selection order."""
    selection = load_source_selection(Path(run_path) / SOURCE_SELECTION_FILENAME)
    names: list[str] = []
    for row in selection.rows:
        if row.name not in names:
            names.append(row.name)
    return names


def _section_sort_key(section_id: str) -> tuple[str, str, int, str]:
    parsed = parse_source_id(section_id)
    if parsed is None:
        return (section_id, "", 0, section_id)
    return (parsed[0], parsed[1], parsed[2], section_id)


def _source_name(section_id: str) -> str:
    return file_name_from_source(section_id) or section_id.split("/", 1)[0]


def ordered_open_sections(
    sections: Mapping[str, Any], undecided: Mapping[str, Any], selection: Sequence[str]
) -> list[str]:
    """Open section ids: in_progress with undecided findings, other in_progress, pending.

    Within a tier, sources alternate in selection order; ids keep natural index order.
    """
    tiers: tuple[list[str], list[str], list[str]] = ([], [], [])
    for section_id, entry in sections.items():
        sid = str(section_id).strip()
        if not sid or not isinstance(entry, dict):
            continue
        status = str(entry.get("status") or "")
        if status == "in_progress":
            tiers[0 if undecided.get(sid) else 1].append(sid)
        elif status == "pending":
            tiers[2].append(sid)
    rank = {name: index for index, name in enumerate(selection)}
    ordered: list[str] = []
    for tier in tiers:
        by_source: dict[str, list[str]] = {}
        for sid in sorted(tier, key=_section_sort_key):
            by_source.setdefault(_source_name(sid), []).append(sid)
        names = sorted(by_source, key=lambda name: (rank.get(name, len(rank)), name))
        queues = [by_source[name] for name in names]
        for position in range(max((len(queue) for queue in queues), default=0)):
            ordered.extend(queue[position] for queue in queues if position < len(queue))
    return ordered


def _plan_line(open_ids: Sequence[str], selection: Sequence[str]) -> str:
    counts: dict[str, int] = {}
    for sid in open_ids:
        counts[_source_name(sid)] = counts.get(_source_name(sid), 0) + 1
    rank = {name: index for index, name in enumerate(selection)}
    parts = [
        f"{name} {counts[name]}"
        for name in sorted(counts, key=lambda name: (rank.get(name, len(rank)), name))
    ]
    plan = f"Continue from the section ledger ({len(open_ids)} open)."
    for count in range(len(parts), 0, -1):
        text = f"{plan} Open by source: {', '.join(parts[:count])}."
        if len(text) <= HANDOFF_LINE_LIMIT:
            return text
    return plan


def _leanings(open_ids: Sequence[str]) -> list[str]:
    """First id of each source (in order), then fill remaining slots in order."""
    picked: list[str] = []
    seen_sources: set[str] = set()
    for sid in open_ids:
        source = _source_name(sid)
        if source not in seen_sources and len(picked) < LEANING_LIMIT:
            seen_sources.add(source)
            picked.append(sid)
    for sid in open_ids:
        if len(picked) >= LEANING_LIMIT:
            break
        if sid not in picked:
            picked.append(sid)
    return picked


def write_builder_handoff(run_path: Path) -> str:
    """Persist a code-written hand-off from the section ledger."""
    try:
        ledger = load_ledger(run_path)
    except LedgerError:
        ledger = {"sections": {}}
    sections = ledger.get("sections") if isinstance(ledger.get("sections"), dict) else {}
    selection = _selection_order(run_path)
    open_ids = ordered_open_sections(sections, undecided_finding_ids_by_section(run_path), selection)
    if open_ids:
        plan = _plan_line(open_ids, selection)
        next_step = f"Work {open_ids[0]}."
        leanings = _leanings(open_ids)
    else:
        plan = "Open sections are closed. Validate and save."
        next_step = "validate_graph, then save_graph."
        leanings = ["none"]
    return write_handoff(run_path, plan, next_step, leanings)


class BuilderStatePanel:
    """Trailing builder state, skill gating, cache log."""

    def __init__(
        self,
        run_path: Path,
        *,
        graph: Any = None,
        documents: Sequence[Any] | None = None,
        file_status: dict[str, dict[str, Any]] | None = None,
        memory_file: Path | None = None,
        context_length: int | None = None,
        context_cap_path: Path | None = None,
        context_cap_key: str | None = None,
        package_skills_dir: Path | None = None,
        prefix_skills: Sequence[str] | None = None,
        run_skills_dir: Path | None = None,
        inject_status: bool = True,
        inject_memory: bool = True,
    ) -> None:
        self.run_path = Path(run_path)
        self.graph = graph
        self.documents = list(documents or [])
        self.file_status = file_status
        self.memory_file = Path(memory_file) if memory_file is not None else self.run_path / "memory.json"
        self.context_length = int(context_length) if context_length else None
        self.context_cap_path = Path(context_cap_path) if context_cap_path is not None else None
        self.context_cap_key = str(context_cap_key) if context_cap_key else None
        self.package_skills_dir = Path(package_skills_dir) if package_skills_dir is not None else None
        self.prefix_skills = tuple(
            skill_slug(item) for item in (prefix_skills or []) if str(item).strip()
        )
        self.run_skills_dir = (
            Path(run_skills_dir) if run_skills_dir is not None else Path(self.run_path) / SKILLS_DIR
        )
        self.inject_status = bool(inject_status)
        self.inject_memory = bool(inject_memory)
        self._turn_hint = 0
        self._last_prompt_tokens: int | None = None

    def set_turn_hint(self, turn: int, *, prompt_tokens: int | None = None) -> None:
        self._turn_hint = int(turn)
        if prompt_tokens is not None:
            self._last_prompt_tokens = int(prompt_tokens)

    def window_numbers(self) -> tuple[int | None, int | None, bool]:
        prompt, stored = last_context_usage(self.run_path)
        model_window = stored or self.context_length
        cap = operator_context_cap(self.context_cap_path, key=self.context_cap_key or "builder_context_tokens")
        window, capped = agent_context_window(model_window, cap)
        if prompt is not None:
            self._last_prompt_tokens = prompt
        return prompt, window, capped

    def _memory_block(self) -> str:
        if not self.inject_memory:
            return ""
        return render_memory_text(load_memory_entries(self.memory_file)).strip()

    def _tasks_line(self) -> str:
        from graph_building.context_offload import ContextOffloadMiddleware

        helper = ContextOffloadMiddleware(
            self.run_path,
            inject_status=True,
            graph=self.graph,
            documents=self.documents,
            file_status=self.file_status,
        )
        return helper._tasks_line()

    def _graph_line(self) -> str:
        graph = getattr(self.graph, "G", None)
        if graph is None:
            return ""
        return f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges."

    def _draft_line(self) -> str:
        from graph_building.tree_write import draft_status_line

        return draft_status_line(self.run_path, self.graph)

    def _unused_nodes_line(self) -> str:
        if not self.inject_status:
            return ""
        try:
            ledger = load_ledger(self.run_path)
            section_index = build_section_index_from_ledger(ledger)
            section_index.update(build_section_index_from_documents(self.documents))
            return format_status_unused_line(
                self.graph,
                open_sections=open_section_count(ledger),
                all_sections_done=all_sections_closed(ledger),
                section_index=section_index,
            )
        except LedgerError:
            return ""

    def parts(self, messages: Sequence[BaseMessage] | None = None) -> list[str]:
        parts: list[str] = []
        prompt, window, _capped = self.window_numbers()
        status = context_status_line(prompt, window)
        if status:
            parts.append(status)
        if messages:
            from agent_harness.context_clear import open_section_result_tokens

            open_tokens = open_section_result_tokens(messages)
            if open_tokens:
                parts.append(f"Open-section results: {open_tokens} tokens.")
        if self.inject_status:
            tasks = self._tasks_line()
            if tasks:
                parts.append(tasks)
            graph = self._graph_line()
            if graph:
                parts.append(graph)
            unused = self._unused_nodes_line()
            if unused:
                parts.append(unused)
        draft = self._draft_line()
        if draft:
            parts.append(draft)
        write_line = last_graph_write_line(self.run_path)
        if write_line:
            parts.append(write_line)
        view = render_ledger_view(self.run_path)
        if view == "No sections.":
            parts.append("Ledger: none.")
        elif view.startswith("Ledger:"):
            parts.append(view)
        else:
            parts.append("Ledger:\n" + view)
        memory = self._memory_block()
        if memory:
            parts.append(memory)
        work = render_open_work(self.run_path, graph=self.graph)
        if work:
            parts.append(work)
        latest = latest_handoff(self.run_path)
        if latest is not None:
            parts.append(render_handoff(latest))
        return [part for part in parts if str(part).strip()]

    def place_prefix(
        self, messages: list[BaseMessage]
    ) -> tuple[list[BaseMessage], bool]:
        return messages, False

    def reset_prefix(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        del messages
        return []

    def model_facing_tools(self, tools: Sequence[Any] | None) -> list[Any]:
        if self.package_skills_dir is None and not self.run_skills_dir.is_dir():
            catalog: dict[str, dict[str, Any]] = {}
        else:
            catalog = load_skill_catalog(self.package_skills_dir, self.run_skills_dir)
        gated = gated_tool_names(catalog)
        if not gated:
            return list(tools or [])
        unlocked = unlocked_name_set(
            load_unlocked_tools(self.run_path),
            catalog,
            prefix_skills=self.prefix_skills,
        )
        return model_facing_tools(tools, gated=gated, unlocked=unlocked)

    def publish_cache_log(self, payload: dict[str, Any]) -> None:
        set_cache_turn_log(payload)

    def merge_request_size(self, estimates: dict[str, int]) -> None:
        merge_cache_turn_log({"estimated_tokens": estimates})


class BuilderCommittedWrites:
    """Tool-call tracking plus the clear-time argument cut. Nothing here runs per turn."""

    names = TREE_WRITE_TOOLS
    stubs_in_any_clear_batch = False

    def __init__(self, run_path: Path) -> None:
        self.run_path = Path(run_path)
        self.archive = ToolArgsArchive(self.run_path)

    def wrap(self, request: Any, handler: Any) -> Any:
        def run(req: Any) -> Any:
            return commit_point(self.run_path, handler(req))

        return track_tool_call(request, run, run_path=self.run_path)

    async def awrap(self, request: Any, handler: Any) -> Any:
        async def run(req: Any) -> Any:
            return commit_point(self.run_path, await handler(req))

        return await atrack_tool_call(request, run, run_path=self.run_path)

    def at_clear(
        self, messages: list[BaseMessage], *, keep_pairs: int
    ) -> tuple[list[BaseMessage], list[str]]:
        return shorten_old_call_args(messages, keep_pairs=keep_pairs, archive=self.archive)


def _builder_closed_ids(run_path: Path) -> set[str]:
    try:
        ledger = load_ledger(run_path)
    except LedgerError:
        return set()
    sections = ledger.get("sections") if isinstance(ledger.get("sections"), dict) else {}
    closed: set[str] = set()
    for section_id, entry in sections.items():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("status") or "") in {"done", "failed"}:
            ident = str(section_id).strip()
            if ident:
                closed.add(ident)
    return closed


def _builder_turns_per_closed(run_path: Path) -> list[int]:
    try:
        ledger = load_ledger(run_path)
    except LedgerError:
        return []
    sections = ledger.get("sections") if isinstance(ledger.get("sections"), dict) else {}
    turns: list[int] = []
    for entry in sections.values():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("status") or "") not in {"done", "failed"}:
            continue
        try:
            n = int(entry.get("ask_count") or 0)
        except (TypeError, ValueError):
            n = 0
        visits = entry.get("visits")
        if n <= 0 and isinstance(visits, list):
            n = sum(
                1
                for visit in visits
                if isinstance(visit, dict) and str(visit.get("kind") or "") in ASK_KINDS
            )
        if n > 0:
            turns.append(n)
    return turns


def _builder_open_count(run_path: Path) -> int:
    try:
        return open_section_count(load_ledger(run_path))
    except LedgerError:
        return 0


def _builder_covers(
    content: str,
    closed: Set[str],
    *,
    tool_name: str = "",
    args: Mapping[str, Any] | None = None,
) -> bool:
    del tool_name, args
    section_ids = {
        section_id
        for section_id, _ids in extract_section_findings(content)
        if section_id
    }
    return bool(section_ids) and section_ids <= set(closed)


def builder_closed_work(run_path: Path) -> ClosedWork:
    root = Path(run_path)
    return ClosedWork(
        closed_ids=lambda: _builder_closed_ids(root),
        open_count=lambda: _builder_open_count(root),
        turns_per_closed=lambda: _builder_turns_per_closed(root),
        stub_renderer=cleared_tool_stub,
        covers=_builder_covers,
        result_tools=FINDING_RESULT_TOOLS,
    )


def builder_handoff_policy(run_path: Path) -> HandoffPolicy:
    return BuilderHandoffPolicy(run_path)


def builder_context_kwargs(config: Mapping[str, Any] | None) -> dict[str, Any]:
    return context_editing_kwargs(config)
