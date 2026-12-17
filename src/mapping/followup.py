"""Fresh ``ask_worker`` follow-up: earlier answer + question + span windows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage

from agent_harness.context import ContextEditingMiddleware, context_editing_kwargs
from agent_harness.context_clear import assemble_cache_markers, message_text
from agent_harness.errors import WorkerErrorAction, WorkerErrorPolicy
from agent_harness.prompt_cache import enable_worker_tail_cache, prompt_cache_isolated
from agent_harness.tool_contracts import ToolContract
from agent_harness.worker_pool import WorkerPoolStopped
from agent_harness.worker_stream import stream_worker_messages
from ecgpipeline.step_records import append_messages, step_id_for
from mapping.merge import MergeResult
from mapping.quotes import document_id_of
from mapping.spec import MAPPING_WORKER_SPEC, WORKER_NODES_ID, WORKER_SYSTEM_ID
from mapping.state_panel import MappingCommittedWrites, MappingHandoff, MappingStatePanel
from mapping.store import ExtractionStore
from mapping.tools import make_read_document_tool, mapping_tool_contract
from mapping.worker import mapping_closed_work, render_node_list
from run_records.context import bound_agent
from symptom_detection.rule_cache import safe_component

WORKER_FOLLOWUP_TASK_ID = "mapping-worker-followup-task"


def parse_worker_document_id(worker_id: str) -> str:
    text = str(worker_id or "").strip()
    prefix = f"{MAPPING_WORKER_SPEC.name}:"
    if text.startswith(prefix):
        return text[len(prefix) :].strip()
    return text


def document_ids_of(row: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    spans = row.get("spans") if isinstance(row.get("spans"), list) else []
    for span in spans:
        if isinstance(span, dict):
            doc_id = str(span.get("doc_id") or "").strip()
            if doc_id:
                found.add(doc_id)
    extra = str(row.get("document_id") or "").strip()
    if extra:
        found.add(extra)
    return found


def spans_for_document(merged: MergeResult, document_id: str) -> list[dict[str, Any]]:
    wanted = str(document_id or "").strip()
    spans: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    rows: list[Mapping[str, Any]] = []
    for conflict in merged.conflicts:
        rows.extend(item for item in (conflict.get("candidates") or []) if isinstance(item, dict))
    rows.extend(item for item in merged.notes if isinstance(item, dict))
    for row in rows:
        if wanted not in document_ids_of(row):
            continue
        for span in row.get("spans") or []:
            if not isinstance(span, dict):
                continue
            key = (
                str(span.get("doc_id") or ""),
                int(span.get("start") or 0),
                int(span.get("end") or 0),
            )
            if key in seen or key[2] <= key[1]:
                continue
            seen.add(key)
            spans.append({"doc_id": key[0], "start": key[1], "end": key[2]})
    return spans


def surrounding_text(
    documents: Sequence[dict[str, Any]],
    spans: Sequence[dict[str, Any]],
    *,
    window_chars: int,
) -> str:
    """Text around quoted spans only. Never the whole document."""
    width = max(1, int(window_chars))
    by_doc = {document_id_of(item): item for item in documents}
    grouped: dict[str, list[tuple[int, int]]] = {}
    for span in spans:
        doc_id = str(span.get("doc_id") or "").strip()
        start = int(span.get("start") or 0)
        end = int(span.get("end") or 0)
        if not doc_id or end <= start:
            continue
        text = str((by_doc.get(doc_id) or {}).get("text") or "")
        lo = max(0, start - width)
        hi = min(len(text), end + width)
        grouped.setdefault(doc_id, []).append((lo, hi))
    parts: list[str] = []
    for doc_id in sorted(grouped):
        merged = _merge_windows(grouped[doc_id])
        text = str((by_doc.get(doc_id) or {}).get("text") or "")
        name = str((by_doc.get(doc_id) or {}).get("name") or doc_id)
        for lo, hi in merged:
            parts.append(f"Around quotes in {name} [{lo}:{hi}]:\n{text[lo:hi]}")
    return "\n\n".join(parts)


def format_earlier_answer(merged: MergeResult, document_id: str) -> str:
    wanted = str(document_id or "").strip()
    lines = ["Earlier extraction for this document:"]
    any_row = False
    for conflict in merged.conflicts:
        for row in conflict.get("candidates") or []:
            if not isinstance(row, dict) or wanted not in document_ids_of(row):
                continue
            any_row = True
            subject = str(row.get("subject_key") or "")
            display = str(row.get("node_name") or subject)
            polarity = str(row.get("polarity") or "")
            date = str(row.get("measured_date") or "").strip()
            unit = str(row.get("unit") or "").strip()
            extra = ""
            if date:
                extra += f" measured_date={date}"
            if unit:
                extra += f" unit={unit}"
            lines.append(
                f"- {subject} (display {display}) value={row.get('value')!r} "
                f"polarity={polarity}{extra}"
            )
            quotes = row.get("quotes") if isinstance(row.get("quotes"), list) else []
            for quote in quotes:
                text = str(quote or "").strip()
                if text:
                    lines.append(f"  quote: {text}")
    for note in merged.notes:
        if not isinstance(note, dict) or wanted not in document_ids_of(note):
            continue
        any_row = True
        note_id = str(note.get("note_id") or "")
        lines.append(f"- note {note_id}: {note.get('text')}")
        quotes = note.get("quotes") if isinstance(note.get("quotes"), list) else []
        for quote in quotes:
            text = str(quote or "").strip()
            if text:
                lines.append(f"  quote: {text}")
    if not any_row:
        lines.append("(none)")
    return "\n".join(lines)


def run_followup_worker(
    *,
    document: dict[str, Any],
    nodes: list[dict[str, Any]],
    merged: MergeResult,
    question: str,
    llm: Any,
    page_chars: int,
    model: str,
    prompt_version: str,
    agent_path: Path,
    run_path: Path,
    config: Mapping[str, Any] | None,
    error_policy: WorkerErrorPolicy | None,
    context_length: int | None,
) -> str:
    """Fresh follow-up call. Does not read or write the extraction cache."""
    del model
    store = ExtractionStore(document, nodes)
    cfg = dict(config or {})
    tools = [make_read_document_tool(store, page_chars=page_chars)]
    ToolContract.apply(tools, mapping_tool_contract())
    panel = MappingStatePanel(store, context_length=context_length)
    middleware = ContextEditingMiddleware(
        run_path,
        handoff=MappingHandoff(),
        state_panel=panel,
        committed_writes=MappingCommittedWrites(),
        closed_work=mapping_closed_work(),
        context_length=context_length,
        **context_editing_kwargs(cfg),
    )
    spec = MAPPING_WORKER_SPEC
    system_text = spec.system_prompt_text(agent_path)
    prefix = [
        SystemMessage(content=system_text, id=spec.prompt.system_id or WORKER_SYSTEM_ID),
        HumanMessage(content=render_node_list(nodes), id=WORKER_NODES_ID),
    ]
    around = surrounding_text(
        [document],
        spans_for_document(merged, store.document_id),
        window_chars=page_chars,
    )
    around_block = around or "(no quoted spans for this document)"
    task = HumanMessage(
        content=(
            "Follow-up from the mapping lead. This is a new call, not a resumed transcript.\n\n"
            f"{format_earlier_answer(merged, store.document_id)}\n\n"
            f"Question:\n{question}\n\n"
            "Text around the quoted spans (not the whole document). "
            "Use read_document to page further if this is not enough:\n"
            f"{around_block}"
        ),
        id=WORKER_FOLLOWUP_TASK_ID,
    )
    worker_id = spec.worker_id(store.document_id)
    policy = error_policy or WorkerErrorPolicy.on_client(llm) or WorkerErrorPolicy()
    run_path.mkdir(parents=True, exist_ok=True)
    try:
        middleware.set_request_overhead(message_text(prefix[0].content), tools)
        agent = create_agent(llm, tools, system_prompt=prefix[0], middleware=[middleware])
        incoming = [*prefix[1:], task]
        with bound_agent(
            run_path,
            agent_id=f"{worker_id}:followup",
            parent_id="mapping-lead",
            role=spec.role,
        ):
            if prompt_cache_isolated(llm):
                enable_worker_tail_cache(assemble_cache_markers, prefix=prefix)
            step_id = step_id_for(f"{worker_id}:followup", role=spec.role, run_dir=run_path)
            append_messages(run_path, step_id, prefix[0])
            thread = stream_worker_messages(
                agent,
                incoming,
                run_path=run_path,
                step_dir=run_path,
                step_id=step_id,
                skip_system=True,
                stream_config={"recursion_limit": int(cfg.get("recursion_limit") or 80)},
            )
    except Exception as exc:
        if _is_stop_exception(exc):
            raise
        action = policy.classify(exc)
        if action is WorkerErrorAction.ABORT_RUN:
            policy.abort(run_path, exc)
        return f"Error: follow-up failed ({type(exc).__name__})."
    return _answer_from_thread(thread)


def followup_run_path(lead_run: Path, worker_id: str) -> Path:
    return Path(lead_run) / "followups" / safe_component(worker_id)


def _answer_from_thread(thread: Sequence[Any]) -> str:
    for message in reversed(list(thread)):
        if str(getattr(message, "type", "") or "").lower() != "ai":
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = str(getattr(message, "content", "") or "").strip()
        if text:
            return text
    return ""


def _merge_windows(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not windows:
        return []
    ordered = sorted(windows)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _is_stop_exception(exc: BaseException) -> bool:
    if isinstance(exc, WorkerPoolStopped):
        return True
    names = {item.__name__ for item in type(exc).__mro__}
    return bool(names & {"RunStopped", "CostLimitReached", "PriceUnknown", "UnscopedPaidCall"})
