"""One mapping execution: paging workers, code merge, conditional lead.

App assignment, the normal case session, and evaluation call this entry.
The package launcher in ``data/mapping_agents/V1/run.py`` is a thin wrapper.
Budget, model factory, and review publication are injected. This module does
not import ``app``.

A worker failure does not publish a complete artifact. An empty document list
is a deterministic artifact and does not call the model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from agent_harness.errors import WorkerErrorPolicy
from mapping.batch import mapping_worker_pool, resolve_mapping_config, run_mapping_batch
from mapping.cache import MappingExtractionCache, document_sha256
from mapping.kb import prepare_mapping_nodes
from mapping.lead import make_lead_runner
from mapping.merge import MergeResult, merge_worker_results, needs_lead
from mapping.paths import AGENT_NAME, package_dir
from mapping.projection import (
    EVALUATION_PROJECTION_POLICY,
    build_mapping_artifact,
    config_digest,
    readable_context_digest,
)
from mapping.resolution_cache import MappingResolutionCache
from mapping.types import STATUS_READ


def run_mapping_agent(
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    *,
    llm_factory: Callable[[dict[str, Any]], Any],
    page_chars: int,
    model: str,
    prompt_version: str = AGENT_NAME,
    patient_id: str = "",
    cache: MappingExtractionCache | None = None,
    config: Mapping[str, Any] | None = None,
    run_root: Path | None = None,
    lead_run_root: Path | None = None,
    resolution_cache: MappingResolutionCache | None = None,
    context_length: int | None = None,
    lead_llm: Any | None = None,
    error_policy: WorkerErrorPolicy | None = None,
    graph: Any = None,
    budget_factory: Callable[[Path], Any] | None = None,
    cost_callback_factory: Callable[..., Any] | None = None,
    raise_if_stopped: Callable[..., Any] | None = None,
    raise_if_checkpoint_stop: Callable[..., Any] | None = None,
    publisher: Callable[[MergeResult], None] | None = None,
    context_fingerprint: str = "",
    publish_review_to_app: bool = False,
) -> dict[str, Any]:
    """Run the shared worker/merge/conditional-lead path and return one artifact."""
    prepared = prepare_mapping_nodes(nodes, graph)
    cfg = resolve_mapping_config(config, prompt_version=prompt_version)
    policy = error_policy or WorkerErrorPolicy.from_config(cfg) or WorkerErrorPolicy()
    fingerprint = context_fingerprint or readable_context_digest(
        documents,
        prepared,
        EVALUATION_PROJECTION_POLICY,
    )
    cfg_digest = config_digest(cfg)
    node_digest = readable_context_digest([], prepared, "nodes")
    if not documents:
        content_only = bool(cfg.get("proposal_links"))
        merged = merge_worker_results(
            [],
            prepared,
            documents=[],
            graph=graph,
            content_only=content_only,
        )
        artifact = build_mapping_artifact(
            merged,
            documents=[],
            nodes=prepared,
            version=prompt_version,
            model=model,
            config_digest=cfg_digest,
            node_projection_digest=node_digest,
            context_fingerprint=fingerprint,
            workers_complete=True,
            lead_invoked=False,
        )
        artifact["empty_input"] = True
        return artifact
    pool = mapping_worker_pool(cfg, error_policy=policy)
    lead_invoked = False
    try:
        results = run_mapping_batch(
            documents,
            prepared,
            llm_factory=llm_factory,
            page_chars=page_chars,
            model=model,
            prompt_version=prompt_version,
            patient_id=patient_id,
            pool=pool,
            cache=cache,
            agent_path=package_dir(prompt_version),
            run_root=run_root,
            config=cfg,
            error_policy=policy,
            context_length=context_length,
            graph=graph,
            cost_callback_factory=cost_callback_factory,
        )
        workers_complete = bool(results) and all(item.status == STATUS_READ for item in results)
        merged = merge_worker_results(
            results,
            prepared,
            documents=documents,
            graph=graph,
            content_only=bool(cfg.get("proposal_links")),
        )
        if workers_complete and needs_lead(merged):
            lead_invoked = True
            runner = make_lead_runner(
                documents=documents,
                nodes=prepared,
                llm_factory=llm_factory,
                page_chars=page_chars,
                model=model,
                prompt_version=prompt_version,
                patient_id=patient_id if publish_review_to_app else "",
                pool=pool,
                agent_path=package_dir(prompt_version),
                lead_run_root=lead_run_root,
                resolution_cache=resolution_cache,
                config=cfg,
                error_policy=policy,
                context_length=context_length,
                lead_llm=lead_llm,
                cost_callback_factory=cost_callback_factory,
                budget_factory=budget_factory or (lambda _path: nullcontext()),
                raise_if_stopped=raise_if_stopped,
                raise_if_checkpoint_stop=raise_if_checkpoint_stop,
                context_fingerprint=fingerprint,
                resolution_policy=EVALUATION_PROJECTION_POLICY,
            )
            runner(merged)
        elif not workers_complete:
            merged.lead_stopped_reason = "worker_failed"
        if publish_review_to_app and publisher is not None and workers_complete:
            publisher(merged)
        artifact = build_mapping_artifact(
            merged,
            documents=documents,
            nodes=prepared,
            version=prompt_version,
            model=model,
            config_digest=cfg_digest,
            node_projection_digest=node_digest,
            context_fingerprint=fingerprint,
            workers_complete=workers_complete,
            lead_invoked=lead_invoked,
        )
        artifact["document_sha256"] = [document_sha256(str(item.get("text") or "")) for item in documents]
        return artifact
    finally:
        pool.shutdown(wait=True)
