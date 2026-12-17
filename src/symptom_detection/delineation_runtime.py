"""One default delineator. An empty request is OpenECG. Nothing is substituted."""

from __future__ import annotations

import importlib
import inspect
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from delineation.errors import DelineatorUnavailable, DelineatorUnverified

if TYPE_CHECKING:
    from delineation.delineation_utils import IDelineator

DEFAULT_DELINEATOR = "OpenEcg"
REMOVED_ENV = "DEFAULT_DELINEATION_STRATEGY"

_INSTANCES: dict[str, IDelineator] = {}
# Construction only. delineate does not take this lock: per-call values stay
# on the stack, so two threads may delineate the same instance together.
_INSTANCES_LOCK = threading.Lock()


@dataclass(frozen=True)
class ResolvedDelineator:
    strategy: str
    identity: dict[str, str]
    status: str
    reason: str


def reject_removed_delineation_env() -> None:
    """Fail when the removed env override is set, from the shell or from ``.env``."""
    from ecgpipeline.paths import load_project_env

    load_project_env()
    if str(os.environ.get(REMOVED_ENV) or "").strip():
        raise DelineatorUnavailable(
            "DEFAULT_DELINEATION_STRATEGY was removed. Delete it from the environment and from .env. "
            "The default delineator is OpenEcg.",
            strategy=DEFAULT_DELINEATOR,
        )


def _models_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "delineation" / "delineation_models"


def _is_selectable_strategy_module(stem: str) -> bool:
    """PascalCase modules are strategies. Helpers such as ``neurokit_base`` are not."""
    if not stem or stem == "__init__" or stem.startswith("_"):
        return False
    return stem[0].isupper()


def list_available_strategy_names() -> list[str]:
    """Return selectable strategy module names under delineation_models."""
    models_dir = _models_dir()
    if not models_dir.is_dir():
        return []
    return sorted(
        path.stem
        for path in models_dir.glob("*.py")
        if _is_selectable_strategy_module(path.stem)
    )


def resolve_strategy_name(strategy_name: str | None) -> str:
    """Concrete strategy name. An empty request is the default. Unknown names raise."""
    requested = (strategy_name or "").strip()
    if requested == "neurokit":
        available = ", ".join(list_available_strategy_names()) or "(none found)"
        raise ValueError(
            f"Unknown delineation strategy {requested!r}. Choose one of: {available}."
        )
    if not requested:
        return DEFAULT_DELINEATOR
    if requested == "ground_truth":
        return "GroundTruthLudb"
    available = list_available_strategy_names()
    if requested not in available:
        available_display = ", ".join(available) if available else "(none found)"
        raise ValueError(
            f"Unknown delineation strategy {requested!r}. "
            f"Choose one of: {available_display}."
        )
    return requested


def resolve_delineator(requested: str | None) -> ResolvedDelineator:
    """Identity and status. Never substitutes another delineator."""
    from delineation.openecg_pin import current_identity, require_verified

    name = resolve_strategy_name(requested)
    try:
        identity = require_verified(name)
    except DelineatorUnverified as exc:
        try:
            ident = current_identity(name)
        except Exception:
            ident = {}
        return ResolvedDelineator(name, dict(ident or {}), "unverified", exc.reason)
    except DelineatorUnavailable as exc:
        return ResolvedDelineator(name, {}, "unavailable", exc.reason)
    return ResolvedDelineator(name, dict(identity), "ready", "")


def strategy_catalog() -> dict[str, Any]:
    """API payload: the default, plus status and reason for every selectable strategy."""
    names = list_available_strategy_names()
    rows = []
    for name in names:
        resolved = resolve_delineator(name)
        rows.append({
            "strategy": resolved.strategy,
            "status": resolved.status,
            "reason": resolved.reason,
        })
    return {
        "strategies": names,
        "default_strategy": DEFAULT_DELINEATOR,
        "statuses": rows,
    }


def _instantiate(strategy_name: str) -> IDelineator:
    from delineation.delineation_utils import IDelineator

    module = importlib.import_module(f"delineation.delineation_models.{strategy_name}")
    candidates: list[type[IDelineator]] = []
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, IDelineator) and obj is not IDelineator and obj.__module__ == module.__name__:
            candidates.append(obj)
    if not candidates:
        raise ValueError(f"No IDelineator subclass in delineation_models.{strategy_name}")
    preferred = next((cls for cls in candidates if strategy_name.lower() in cls.__name__.lower()), candidates[0])
    return preferred()


def get_delineator(strategy_name: str | None = None) -> tuple[IDelineator, str]:
    """Build a ready delineator. Any other status raises. OpenECG loads its session immediately."""
    resolved = resolve_delineator(strategy_name)
    if resolved.status == "unverified":
        raise DelineatorUnverified(resolved.reason, strategy=resolved.strategy)
    if resolved.status != "ready":
        raise DelineatorUnavailable(resolved.reason or "delineator is unavailable", strategy=resolved.strategy)
    selected = resolved.strategy
    with _INSTANCES_LOCK:
        instance = _INSTANCES.get(selected)
        if instance is None:
            instance = _instantiate(selected)
            if selected == "OpenEcg":
                from delineation.delineation_models.OpenEcg import load_openecg_model

                load_openecg_model()
            _INSTANCES[selected] = instance
        return instance, selected


def reset_delineator_cache() -> None:
    with _INSTANCES_LOCK:
        _INSTANCES.clear()
