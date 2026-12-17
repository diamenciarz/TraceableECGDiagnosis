"""Mapping document worker as one shared WorkerSpec instance."""

from __future__ import annotations

from agent_harness.worker_spec import (
    WorkerOutput,
    WorkerPrompt,
    WorkerSpec,
    WorkerTaskMessage,
    WorkerTools,
)
from mapping.tools import make_mapping_tools
from mapping.types import DocumentResult, STATUS_READ

WORKER_SYSTEM_ID = "mapping-worker-system"
WORKER_NODES_ID = "mapping-worker-nodes"
WORKER_TASK_ID = "mapping-worker-task"


def _make_tools(*args, **kwargs):
    store = kwargs.get("store") or (args[0] if args else None)
    page_chars = kwargs.get("page_chars")
    if store is None or page_chars is None:
        return ()
    return make_mapping_tools(store, page_chars=int(page_chars))


def _parse_outcome(holder, **kwargs):
    del kwargs
    store = holder.get("store")
    if store is None:
        return None
    return DocumentResult(
        document_id=store.document_id,
        document_name=store.document_name,
        status=STATUS_READ,
        candidates=list(store.candidates),
        rejections=list(store.rejections),
        notes=list(store.notes),
        records=store.records,
        pinned_text=store.pinned_text(),
    )


MAPPING_WORKER_SPEC = WorkerSpec(
    name="document",
    prompt=WorkerPrompt(file="worker", system_id=WORKER_SYSTEM_ID),
    skills=("extract",),
    tools=WorkerTools(make_tools=_make_tools),
    output=WorkerOutput(parse_outcome=_parse_outcome),
    task_message=WorkerTaskMessage(),
    include_shared_case=False,
)
