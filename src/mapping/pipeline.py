"""Mapping batch + code merge entry point (A3). Lead (A4) runs only when needed."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_harness.errors import WorkerErrorPolicy
from agent_harness.worker_pool import WorkerPool
from mapping.batch import run_mapping_batch
from mapping.cache import MappingExtractionCache
from mapping.kb import prepare_mapping_nodes
from mapping.merge import MergeResult, merge_worker_results, needs_lead
from mapping.review import publish_review


LeadRunner = Callable[[MergeResult], Any]


def run_mapping(
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    *,
    llm_factory: Callable[[dict[str, Any]], Any],
    page_chars: int,
    model: str,
    prompt_version: str = "V2",
    patient_id: str = "",
    pool: WorkerPool | None = None,
    cache: MappingExtractionCache | None = None,
    agent_path: Path | None = None,
    run_root: Path | None = None,
    config: Mapping[str, Any] | None = None,
    error_policy: WorkerErrorPolicy | None = None,
    context_length: int | None = None,
    lead_runner: LeadRunner | None = None,
    graph: Any = None,
) -> MergeResult:
    """Run workers, merge in code, and call ``lead_runner`` only when ``needs_lead``."""
    nodes = prepare_mapping_nodes(nodes, graph)
    results = run_mapping_batch(
        documents,
        nodes,
        llm_factory=llm_factory,
        page_chars=page_chars,
        model=model,
        prompt_version=prompt_version,
        patient_id=patient_id,
        pool=pool,
        cache=cache,
        agent_path=agent_path,
        run_root=run_root,
        config=config,
        error_policy=error_policy,
        context_length=context_length,
        graph=graph,
    )
    merged = merge_worker_results(results, nodes, documents=documents, graph=graph)
    if needs_lead(merged) and lead_runner is not None:
        lead_runner(merged)
    if patient_id:
        publish_review(patient_id, merged, nodes, documents)
    return merged
