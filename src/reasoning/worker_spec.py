"""V7 reasoning worker spec: name plus six settings, replacing WorkerKind.

The generic type lives in ``agent_harness.worker_spec`` (STA-322). This module
re-exports it, subclasses so ``system_prompt_text`` still takes a package name,
and keeps the V7 id helpers. V5/V6 keep ``WorkerKind``. New behaviour is only
on the V7 path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from agent_harness.worker_spec import (
    WorkerOutput,
    WorkerPrompt,
    WorkerSpec as SharedWorkerSpec,
    WorkerTaskMessage,
    WorkerTools,
    derived_worker_id,
)

V7_AGENT = "V7"
SIGNAL_CHECK_ITEM = "signal_check"
V7_KIND_NAMES = frozenset(
    {
        "tree",
        "qualifier_eval",
        "signal_check",
        "context_tabs",
        "context_tabs_patient",
        "context_tabs_signal",
    }
)


@dataclass(frozen=True)
class WorkerSpec(SharedWorkerSpec):
    """Reasoning V7 worker kind. Same six settings as the shared type."""

    def system_prompt_text(self, agent_name: str = V7_AGENT) -> str:
        from reasoning.turn_loop import package_dir

        return SharedWorkerSpec.system_prompt_text(self, package_dir(agent_name))


def is_v7_agent(agent_name: str | None) -> bool:
    name = str(agent_name or "").strip()
    if name == V7_AGENT:
        return True
    if name.startswith("V") and name[1:].isdigit() and int(name[1:]) >= 7:
        return True
    return False


def parse_derived_worker_id(worker_id: str) -> tuple[str, str] | None:
    text = str(worker_id or "").strip()
    if ":" not in text:
        return None
    name, item = text.split(":", 1)
    if name not in V7_KIND_NAMES:
        return None
    return name, item


def worker_id_of(kind: Any, item: Any) -> str:
    if isinstance(kind, SharedWorkerSpec):
        return kind.worker_id(item)
    fn = getattr(kind, "worker_id_for", None)
    if callable(fn):
        return fn(item)
    return str(item or "").strip()


def item_from_tree_id(worker_id: str) -> str:
    parsed = parse_derived_worker_id(worker_id)
    if parsed is not None and parsed[0] == "tree":
        return parsed[1]
    return str(worker_id or "").strip()


def is_signal_check_worker_id(worker_id: str) -> bool:
    text = str(worker_id or "").strip()
    if text == SIGNAL_CHECK_ITEM:
        return True
    parsed = parse_derived_worker_id(text)
    return parsed is not None and parsed[0] == "signal_check"


def is_qualifier_worker_id(worker_id: str) -> bool:
    text = str(worker_id or "").strip()
    if text.startswith("qualifier:"):
        return True
    parsed = parse_derived_worker_id(text)
    return parsed is not None and parsed[0] == "qualifier_eval"


def is_context_tabs_worker_id(worker_id: str) -> bool:
    parsed = parse_derived_worker_id(worker_id)
    return parsed is not None and parsed[0].startswith("context_tabs")


def resolve_tree_worker_id(known_ids: Sequence[str], diagnosis: str) -> str:
    """Return the on-disk tree worker id for a diagnosis (V7 derived or V6 bare)."""
    dx_id = str(diagnosis or "").strip()
    derived = derived_worker_id("tree", dx_id)
    ids = {str(item or "").strip() for item in known_ids}
    if derived in ids:
        return derived
    return dx_id


def v7_spec_by_name(name: str) -> WorkerSpec | None:
    from reasoning.context_tabs import (
        CONTEXT_TABS_SPEC,
        CONTEXT_TABS_SPEC_PATIENT,
        CONTEXT_TABS_SPEC_SIGNAL,
    )
    from reasoning.signal_check import SIGNAL_CHECK_SPEC
    from reasoning.workers import TREE_SPEC

    specs = {
        spec.name: spec
        for spec in (
            TREE_SPEC,
            SIGNAL_CHECK_SPEC,
            CONTEXT_TABS_SPEC,
            CONTEXT_TABS_SPEC_PATIENT,
            CONTEXT_TABS_SPEC_SIGNAL,
        )
    }
    return specs.get(str(name or "").strip())


__all__ = [
    "SIGNAL_CHECK_ITEM",
    "V7_AGENT",
    "V7_KIND_NAMES",
    "WorkerOutput",
    "WorkerPrompt",
    "WorkerSpec",
    "WorkerTaskMessage",
    "WorkerTools",
    "derived_worker_id",
    "is_context_tabs_worker_id",
    "is_qualifier_worker_id",
    "is_signal_check_worker_id",
    "is_v7_agent",
    "item_from_tree_id",
    "parse_derived_worker_id",
    "resolve_tree_worker_id",
    "v7_spec_by_name",
    "worker_id_of",
]
