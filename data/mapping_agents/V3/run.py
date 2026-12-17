"""Mapping agent V3: paging workers, code merge, then a lead on conflicts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_harness.errors import WorkerErrorPolicy
from mapping.batch import resolve_mapping_config
from mapping.cache import MappingExtractionCache
from mapping.kb import prepare_mapping_nodes
from mapping.resolution_cache import MappingResolutionCache

AGENT_PATH = Path(__file__).resolve().parent


_V2_LEAD_HOOKS: Callable[..., dict[str, Any]] | None = None


def lead_hooks(
    config: Mapping[str, Any],
    *,
    context_length: int | None = None,
) -> dict[str, Any]:
    """Reuse Mapping V2's runtime hooks.

    Those hooks already sit on the approved layer edge. V3 does not add another.
    """
    global _V2_LEAD_HOOKS
    if _V2_LEAD_HOOKS is None:
        import importlib.util

        path = AGENT_PATH.parent / "V2" / "run.py"
        spec = importlib.util.spec_from_file_location("mapping_agent_v2_hooks", path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Mapping V2 runtime hooks are unavailable")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _V2_LEAD_HOOKS = module.lead_hooks
    return _V2_LEAD_HOOKS(config, context_length=context_length)


def run(
    documents: Sequence[dict[str, Any]],
    nodes: list[dict[str, Any]],
    *,
    llm_factory: Callable[[dict[str, Any]], Any],
    page_chars: int,
    model: str,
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
    **hook_overrides: Any,
) -> Any:
    nodes = prepare_mapping_nodes(nodes, graph)
    cfg = resolve_mapping_config(config, prompt_version="V3")
    policy = error_policy or WorkerErrorPolicy.from_config(cfg) or WorkerErrorPolicy()
    hooks = lead_hooks(cfg, context_length=context_length)
    hooks.update({key: value for key, value in hook_overrides.items() if value is not None})
    from mapping.orchestrate import run_mapping_agent

    return run_mapping_agent(
        documents,
        nodes,
        llm_factory=llm_factory,
        prompt_version="V3",
        page_chars=page_chars,
        model=model,
        patient_id=patient_id,
        cache=cache,
        config=cfg,
        run_root=run_root,
        lead_run_root=lead_run_root,
        resolution_cache=resolution_cache,
        context_length=context_length,
        lead_llm=lead_llm,
        error_policy=policy,
        graph=graph,
        budget_factory=hooks.get("budget_factory"),
        cost_callback_factory=hooks.get("cost_callback_factory"),
        raise_if_stopped=hooks.get("raise_if_stopped"),
        raise_if_checkpoint_stop=hooks.get("raise_if_checkpoint_stop"),
        publish_review_to_app=bool(patient_id),
        publisher=(lambda merged: _publish(patient_id, merged, nodes, documents)) if patient_id else None,
    )


def _publish(patient_id: str, merged: Any, nodes: list[dict[str, Any]], documents: Sequence[dict[str, Any]]) -> None:
    from mapping.review import publish_review

    publish_review(patient_id, merged, nodes, list(documents))
