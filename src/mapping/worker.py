"""Run one mapping worker for one document."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage

from agent_harness.context import ClosedWork, ContextEditingMiddleware, context_editing_kwargs
from agent_harness.context_clear import assemble_cache_markers, cleared_tool_stub, message_text
from agent_harness.errors import WorkerErrorAction, WorkerErrorPolicy
from agent_harness.prompt_cache import enable_worker_tail_cache, prompt_cache_isolated
from agent_harness.tool_contracts import ToolContract
from agent_harness.worker_pool import WorkerPool, WorkerPoolStopped
from agent_harness.worker_spec import WorkerSpec
from agent_harness.worker_stream import stream_worker_messages
from ecgpipeline.step_records import append_messages, mark_finished, mark_started, step_id_for, write_record
from mapping.cache import MappingExtractionCache, document_sha256, extraction_cache_key, nodes_hash_for
from mapping import paths as mapping_paths
from mapping.paging import page_count
from mapping.paths import AGENT_NAME, package_dir
from mapping.spec import (
    MAPPING_WORKER_SPEC,
    WORKER_NODES_ID,
    WORKER_SYSTEM_ID,
    WORKER_TASK_ID,
)
from mapping.state_panel import MappingCommittedWrites, MappingHandoff, MappingStatePanel
from mapping.store import ExtractionStore
from mapping.tools import make_mapping_tools, mapping_tool_contract
from mapping.types import STATUS_FAILED, STATUS_READ, DocumentResult
from run_records.context import bound_agent
from symptom_detection.rule_cache import safe_component

_ABORT_FLAG_ATTR = "_mapping_abort_flag"


def attach_batch_abort(pool: WorkerPool, flag: threading.Event) -> None:
    setattr(pool, _ABORT_FLAG_ATTR, flag)


def clear_batch_abort(pool: WorkerPool) -> None:
    if hasattr(pool, _ABORT_FLAG_ATTR):
        delattr(pool, _ABORT_FLAG_ATTR)


def render_node_list(nodes: list[dict[str, Any]]) -> str:
    lines = ["Patient nodes:"]
    for node in nodes:
        node_id = str(node.get("node_name") or "")
        subject = str(node.get("subject_key") or node_id)
        kind = str(node.get("datatype") or "")
        label = str(node.get("label") or node_id)
        extra = ""
        allowed = node.get("allowed_values")
        if allowed:
            extra = f" allowed={list(allowed)}"
        key_bit = "" if subject == node_id else f" subject_key={subject}"
        desc = str(node.get("description") or "").strip()
        desc_bit = f" — {desc}" if desc else ""
        proc_bit = " procedure-conditioned" if node.get("depends_on_procedure") else ""
        lines.append(f"- {node_id} ({label}) {kind}{key_bit}{extra}{proc_bit}{desc_bit}")
    return "\n".join(lines)


def mapping_closed_work() -> ClosedWork:
    return ClosedWork(
        closed_ids=lambda: set(),
        open_count=lambda: 0,
        turns_per_closed=lambda: (),
        stub_renderer=lambda name, content, **kwargs: cleared_tool_stub(name, content),
        covers=lambda content, closed, **kwargs: False,
        result_tools=frozenset({"read_document"}),
    )


def run_document_worker(
    document: dict[str, Any],
    nodes: list[dict[str, Any]],
    llm: Any,
    *,
    page_chars: int,
    model: str,
    prompt_version: str = AGENT_NAME,
    patient_id: str = "",
    cache: MappingExtractionCache | None = None,
    cache_key: str | None = None,
    spec: WorkerSpec = MAPPING_WORKER_SPEC,
    agent_path: Path | None = None,
    run_root: Path | None = None,
    config: Mapping[str, Any] | None = None,
    error_policy: WorkerErrorPolicy | None = None,
    context_length: int | None = None,
    cost_callback_factory: Any | None = None,
    kb_nodes: list[dict[str, Any]] | None = None,
    proposal_links: bool = False,
) -> DocumentResult:
    """Page through ``document`` with one worker and return its extraction."""
    store = ExtractionStore(document, nodes)
    key = cache_key or extraction_cache_key(
        document_sha256_hex=document_sha256(str(document.get("text") or "")),
        nodes_hash=nodes_hash_for(nodes),
        prompt_version=prompt_version,
        model=model,
    )
    cache_store = cache or MappingExtractionCache()
    runs = Path(run_root) if run_root is not None else mapping_paths.RUNS_DIR
    run_path = runs / safe_component(patient_id or "patient") / safe_component(store.document_id)
    hit = cache_store.get(key)
    if hit is not None:
        # A cache hit is still a step: one started / finished pair, no model call.
        hit_step_id = step_id_for(spec.worker_id(store.document_id), role=spec.role, run_dir=run_path)
        mark_started(run_path, hit_step_id, document=store.document_name, cache_hit=True, cache_key=key)
        mark_finished(
            run_path,
            hit_step_id,
            status="ok",
            cache_hit=True,
            n_candidates=len(hit.candidates),
            n_notes=len(hit.notes),
        )
        return hit

    cfg = dict(config or {})
    agent_dir = Path(agent_path) if agent_path is not None else package_dir(prompt_version)
    run_path.mkdir(parents=True, exist_ok=True)
    from mapping.cost import attach_mapping_cost

    attach_mapping_cost(llm, cost_callback_factory, run_path, model, context_length)

    tools = list(
        make_mapping_tools(
            store,
            page_chars=page_chars,
            kb_nodes=kb_nodes,
            proposal_links=proposal_links,
        )
    )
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
    system_text = spec.system_prompt_text(agent_dir)
    prefix = [
        SystemMessage(content=system_text, id=spec.prompt.system_id or WORKER_SYSTEM_ID),
        HumanMessage(content=render_node_list(nodes), id=WORKER_NODES_ID),
    ]
    if proposal_links:
        task_text = (
            f"Extract every diagnosis-relevant fact from document {store.document_name}. "
            "Page through it with read_document. Patient-node fits go to submit_value. "
            "Everything else relevant is a free-text item via submit_context_note. "
            "search_nodes proposes knowledge-base ids. Unknown ids stay on the item."
        )
    else:
        task_text = (
            f"Extract Patient-node values from document {store.document_name}. "
            "Page through it with read_document and record values with submit_value."
        )
    task = HumanMessage(content=task_text, id=WORKER_TASK_ID)
    max_nudges = max(0, int(cfg.get("unread_page_nudges", 2)))
    stream_config = {"recursion_limit": int(cfg.get("recursion_limit") or 80)}
    thread: list[Any] = []
    nudges = 0
    total = 1
    worker_id = spec.worker_id(store.document_id)
    policy = error_policy or WorkerErrorPolicy.on_client(llm) or WorkerErrorPolicy()
    step_id = step_id_for(worker_id, role=spec.role, run_dir=run_path)
    mark_started(run_path, step_id, document=store.document_name, cache_hit=False, cache_key=key)
    try:
        middleware.set_request_overhead(message_text(prefix[0].content), tools)
        agent = create_agent(llm, tools, system_prompt=prefix[0], middleware=[middleware])
        incoming = [*prefix[1:], task]
        with bound_agent(
            run_path,
            agent_id=worker_id,
            parent_id="mapping",
            role=spec.role,
        ):
            if prompt_cache_isolated(llm):
                enable_worker_tail_cache(assemble_cache_markers, prefix=prefix)
            append_messages(run_path, step_id, prefix[0])
            thread = stream_worker_messages(
                agent,
                incoming,
                run_path=run_path,
                step_dir=run_path,
                step_id=step_id,
                skip_system=True,
                stream_config=stream_config,
            )
            # A loop that ended is not a document that was read: every page
            # must have been served by read_document.
            total = page_count(str(document.get("text") or ""), page_chars)
            nudges = 0
            while store.unread_pages(total) and nudges < max_nudges:
                nudges += 1
                thread = stream_worker_messages(
                    agent,
                    [*thread, HumanMessage(content=_unread_nudge(store, total), id=f"unread-page-nudge-{nudges}")],
                    run_path=run_path,
                    step_dir=run_path,
                    step_id=step_id,
                    skip_system=True,
                    stream_config=stream_config,
                )
    except Exception as exc:
        write_record(run_path, step_id, "error", error=f"{type(exc).__name__}: {exc}")
        mark_finished(run_path, step_id, status="error", error=type(exc).__name__)
        if _is_stop_exception(exc):
            raise
        action = policy.classify(exc)
        if action is WorkerErrorAction.ABORT_RUN:
            _trip_batch_abort()
            policy.abort(run_path, exc)
        return _failed_result(
            store,
            cache_key=key,
            patient_id=patient_id,
            run_path=run_path,
            panel=panel,
            error=type(exc).__name__,
        )

    unread = store.unread_pages(total)
    if unread:
        failed = _failed_result(
            store,
            cache_key=key,
            patient_id=patient_id,
            run_path=run_path,
            panel=panel,
            error=f"document_not_read: {store.document_name} pages {unread}",
        )
        _persist_worker_steps(run_path, step_id, store, failed, nudges=nudges, total=total)
        write_record(run_path, step_id, "error", error=failed.error, where="unread_pages")
        mark_finished(run_path, step_id, status="failed", error=failed.error, cache_hit=False)
        return failed

    result = DocumentResult(
        document_id=store.document_id,
        document_name=store.document_name,
        status=STATUS_READ,
        candidates=list(store.candidates),
        rejections=list(store.rejections),
        notes=list(store.notes),
        records=store.records,
        cache_key=key,
        request_sizes=tuple(panel.request_sizes),
        pinned_text=store.pinned_text(),
        patient_id=patient_id,
        run_dir=str(run_path),
    )
    _persist_worker_steps(run_path, step_id, store, result, nudges=nudges, total=total)
    cache_store.put(key, result)
    mark_finished(
        run_path,
        step_id,
        status="ok",
        n_candidates=len(result.candidates),
        n_notes=len(result.notes),
        cache_hit=False,
    )
    return result


def _unread_nudge(store: ExtractionStore, total: int) -> str:
    name = store.document_name
    unread = store.unread_pages(total)
    lines = [
        f'Document "{name}" page {index} of {total} was not read. '
        f'Call read_document("{name}", {index}).'
        for index in unread
    ]
    return "\n".join(lines)


def _persist_worker_steps(
    run_path: Path,
    step_id: str,
    store: ExtractionStore,
    result: DocumentResult,
    *,
    nudges: int,
    total: int,
) -> None:
    """Record which pages the worker read in its one per-step record (item 8 owns the transcript)."""
    write_record(
        run_path,
        step_id,
        "pages",
        document=store.document_name,
        status=result.status,
        error=result.error,
        pages_total=total,
        pages_served=sorted(store.pages_served),
        nudges=nudges,
        candidates=len(store.candidates),
    )


def _trip_batch_abort() -> None:
    pool = WorkerPool.current()
    if pool is None:
        return
    flag = getattr(pool, _ABORT_FLAG_ATTR, None)
    if isinstance(flag, threading.Event):
        flag.set()
    pool.interrupt()


def _is_stop_exception(exc: BaseException) -> bool:
    if isinstance(exc, WorkerPoolStopped):
        return True
    names = {item.__name__ for item in type(exc).__mro__}
    return bool(names & {"RunStopped", "CostLimitReached", "PriceUnknown", "UnscopedPaidCall"})


def _failed_result(
    store: ExtractionStore,
    *,
    cache_key: str,
    patient_id: str,
    run_path: Path,
    panel: MappingStatePanel,
    error: str,
) -> DocumentResult:
    return DocumentResult(
        document_id=store.document_id,
        document_name=store.document_name,
        status=STATUS_FAILED,
        candidates=list(store.candidates),
        rejections=list(store.rejections),
        notes=list(store.notes),
        records=store.records,
        cache_key=cache_key,
        error=error,
        request_sizes=tuple(panel.request_sizes),
        pinned_text=store.pinned_text(),
        patient_id=patient_id,
        run_dir=str(run_path),
    )
