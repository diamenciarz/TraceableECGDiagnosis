"""Mapping agent V2: paging workers, code merge, then a lead on conflicts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from agent_harness.errors import WorkerErrorPolicy
from mapping.batch import resolve_mapping_config
from mapping.cache import MappingExtractionCache
from mapping.kb import prepare_mapping_nodes
from mapping.resolution_cache import MappingResolutionCache

AGENT_PATH = Path(__file__).resolve().parent


def lead_hooks(
    config: Mapping[str, Any],
    *,
    context_length: int | None = None,
) -> dict[str, Any]:
    """Cost writer, budget, and cooperative stop from the shared runtime."""
    from app.evaluation_cost import job_budget
    from graph_building.control import raise_if_checkpoint_stop, raise_if_stopped
    from graph_building.cost import RunCostCallback

    limit = config.get("cost_limit_usd")

    def budget_factory(run_path: Path):
        from app.evaluation_cost import current_budget

        if current_budget() is not None:
            return nullcontext()
        if limit is None or limit == "":
            return nullcontext()
        return job_budget(float(limit), run_path=run_path)

    def cost_callback_factory(run_path: Path, model: str, logger: Any, ctx: int | None):
        width = ctx if ctx is not None else context_length
        return RunCostCallback(run_path, model, logger, context_length=width)

    return {
        "budget_factory": budget_factory,
        "cost_callback_factory": cost_callback_factory,
        "raise_if_stopped": raise_if_stopped,
        "raise_if_checkpoint_stop": raise_if_checkpoint_stop,
    }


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
    cfg = resolve_mapping_config(config)
    policy = error_policy or WorkerErrorPolicy.from_config(cfg) or WorkerErrorPolicy()
    hooks = lead_hooks(cfg, context_length=context_length)
    hooks.update({key: value for key, value in hook_overrides.items() if value is not None})
    from mapping.orchestrate import run_mapping_agent

    return run_mapping_agent(
        documents,
        nodes,
        llm_factory=llm_factory,
        prompt_version="V2",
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
