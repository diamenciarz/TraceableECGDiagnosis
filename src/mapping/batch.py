"""Start mapping workers as one code-driven batch: exactly one per document."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_harness.errors import WorkerErrorAction, WorkerErrorPolicy
from agent_harness.worker_pool import WorkerPool, WorkerPoolStopped
from mapping.cache import MappingExtractionCache, document_sha256, extraction_cache_key, nodes_hash_for
from mapping.kb import prepare_mapping_nodes, refuse_string_patient_nodes
from mapping.paths import AGENT_NAME, load_package_config
from mapping.types import DocumentResult
from mapping.worker import attach_batch_abort, clear_batch_abort, run_document_worker

LlmFactory = Callable[[dict[str, Any]], Any]


def resolve_mapping_config(
    config: Mapping[str, Any] | None,
    *,
    prompt_version: str = AGENT_NAME,
) -> dict[str, Any]:
    merged = load_package_config(prompt_version)
    if config:
        merged.update(dict(config))
    return merged


def mapping_worker_pool(
    config: Mapping[str, Any] | None,
    *,
    error_policy: WorkerErrorPolicy | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> WorkerPool:
    """Build the mapping pool from the agent ``worker_pool`` block (STA-316 helper)."""
    pool = WorkerPool.from_config(
        config,
        error_policy=error_policy,
        stop_check=stop_check,
    )
    if pool is None:
        raise RuntimeError("Mapping requires worker_pool in config.yaml")
    return pool


def run_mapping_batch(
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    *,
    llm_factory: LlmFactory,
    page_chars: int,
    model: str,
    prompt_version: str = AGENT_NAME,
    patient_id: str = "",
    pool: WorkerPool | None = None,
    cache: MappingExtractionCache | None = None,
    agent_path: Path | None = None,
    run_root: Path | None = None,
    config: Mapping[str, Any] | None = None,
    error_policy: WorkerErrorPolicy | None = None,
    context_length: int | None = None,
    graph: Any = None,
    cost_callback_factory: Callable[..., Any] | None = None,
) -> list[DocumentResult]:
    """Start one worker per document. Hits skip the model. No dispatch tool."""
    nodes = prepare_mapping_nodes(nodes, graph)
    refuse_string_patient_nodes(nodes)
    cache_store = cache or MappingExtractionCache()
    nodes_hash = nodes_hash_for(nodes)
    cfg = resolve_mapping_config(config, prompt_version=prompt_version)
    from mapping.projection import config_digest

    config_fp = config_digest(cfg)
    policy = error_policy or WorkerErrorPolicy.from_config(cfg)
    abort_flag = threading.Event()
    owned_pool = pool is None
    worker_pool = pool or mapping_worker_pool(
        cfg, error_policy=policy, stop_check=abort_flag.is_set
    )
    previous_stop = worker_pool._stop_check

    def _batch_stopped() -> bool:
        if abort_flag.is_set():
            return True
        return bool(previous_stop()) if callable(previous_stop) else False

    worker_pool._stop_check = _batch_stopped
    attach_batch_abort(worker_pool, abort_flag)
    results: list[DocumentResult | None] = [None] * len(documents)
    jobs: list[int] = []
    try:
        for index, document in enumerate(documents):
            key = extraction_cache_key(
                document_sha256_hex=document_sha256(str(document.get("text") or "")),
                nodes_hash=nodes_hash,
                prompt_version=prompt_version,
                model=model,
                config_fingerprint=config_fp,
            )
            hit = cache_store.get(key)
            if hit is not None:
                results[index] = hit
                continue
            jobs.append(index)

        from mapping.tools import kb_catalog_from_graph

        catalog = kb_catalog_from_graph(graph) if bool(cfg.get("proposal_links")) else None
        propose = bool(cfg.get("proposal_links"))
        futures = {
            index: worker_pool.submit(
                run_document_worker,
                documents[index],
                nodes,
                _bound_llm(llm_factory, documents[index], worker_pool, policy),
                page_chars=page_chars,
                model=model,
                prompt_version=prompt_version,
                patient_id=patient_id,
                cache=cache_store,
                cache_key=extraction_cache_key(
                    document_sha256_hex=document_sha256(str(documents[index].get("text") or "")),
                    nodes_hash=nodes_hash,
                    prompt_version=prompt_version,
                    model=model,
                    config_fingerprint=config_fp,
                    kb_catalog=catalog,
                ),
                agent_path=agent_path,
                run_root=run_root,
                config=cfg,
                error_policy=policy,
                context_length=context_length,
                cost_callback_factory=cost_callback_factory,
                kb_nodes=catalog,
                proposal_links=propose,
            )
            for index in jobs
        }
        abort_exc: BaseException | None = None
        stop_exc: BaseException | None = None
        for index, future in futures.items():
            try:
                results[index] = future.result()
            except WorkerPoolStopped as exc:
                stop_exc = exc
            except Exception as exc:
                if policy is not None and policy.classify(exc) is WorkerErrorAction.ABORT_RUN:
                    abort_exc = exc
                    abort_flag.set()
                    worker_pool.interrupt()
                else:
                    raise
        if abort_exc is not None:
            raise abort_exc
        if stop_exc is not None:
            raise stop_exc
    finally:
        if owned_pool:
            worker_pool.shutdown(wait=True)
        worker_pool._stop_check = previous_stop
        clear_batch_abort(worker_pool)
    missing = [index for index, item in enumerate(results) if item is None]
    if missing:
        raise RuntimeError(f"mapping batch missing results for documents {missing}")
    return [item for item in results if item is not None]


def _bound_llm(
    llm_factory: LlmFactory,
    document: dict[str, Any],
    pool: WorkerPool,
    policy: WorkerErrorPolicy | None,
) -> Any:
    llm = llm_factory(document)
    pool.bind(llm)
    if policy is not None:
        policy.bind(llm)
    return llm
