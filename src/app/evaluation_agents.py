"""Fixed evaluation setup: agent versions and models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from app.ui_preferences import load_ui_preferences
from ecgpipeline.paths import AGENT_VERSIONS_PATH, REASONING_AGENTS_DIR

SETUP_PREF_KEY = "evaluation_setup"
AGENTS = ("patient_values", "reasoning", "judge")
AGENT_USE_CASE = {
    "patient_values": "patient_assignment",
    "reasoning": "diagnosis_reasoning",
    "judge": "reasoning_judge",
}
_REGISTRY_PATH: Path | None = None


def set_agent_versions_path(path: Path | None) -> None:
    """Tests point the registry at a fixture file."""
    global _REGISTRY_PATH
    _REGISTRY_PATH = Path(path) if path is not None else None


def agent_versions_path() -> Path:
    return _REGISTRY_PATH if _REGISTRY_PATH is not None else AGENT_VERSIONS_PATH


def load_agent_versions(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else agent_versions_path()
    if not target.is_file():
        return {}
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def registered_versions(agent: str, registry: dict[str, Any] | None = None) -> list[str]:
    data = registry if registry is not None else load_agent_versions()
    by_agent = data.get(agent) if isinstance(data, dict) else None
    names = list(by_agent.keys()) if isinstance(by_agent, dict) else []
    if agent == "reasoning":
        extra = _discover_reasoning_versions()
        for item in extra:
            if item not in names:
                names.append(item)
    return _sort_versions(names)


def _discover_reasoning_versions() -> list[str]:
    if not REASONING_AGENTS_DIR.is_dir():
        return []
    found: list[str] = []
    for child in sorted(REASONING_AGENTS_DIR.iterdir()):
        if not (child.is_dir() and child.name.startswith("V") and child.name[1:].isdigit()):
            continue
        if (child / "run.py").is_file() and (child / "config.yaml").is_file():
            found.append(child.name)
    return found


def _sort_versions(names: list[str]) -> list[str]:
    def key(name: str) -> tuple[int, str, int]:
        text = str(name)
        digits = "".join(ch for ch in text if ch.isdigit())
        number = int(digits) if digits else -1
        prefix = 0 if text[:1] in {"V", "v"} else 1
        return (prefix, text[0].lower() if text else "", number)

    return sorted(names, key=key)


def default_version(agent: str, registry: dict[str, Any] | None = None) -> str:
    data = registry if registry is not None else load_agent_versions()
    names = registered_versions(agent, data)
    pinned = ""
    if isinstance(data, dict):
        pinned = str(data.get(f"{agent}_default") or "").strip()
    if pinned and pinned in names:
        return pinned
    return names[-1] if names else ""


def models_for_agent(agent: str) -> tuple[list[str], str]:
    from app.cache_keys import connection_model_id

    use_case = AGENT_USE_CASE.get(agent, "")
    current = connection_model_id(use_case, fallback=use_case) if use_case else ""
    models = [current] if current else []
    try:
        from ecgpipeline.llm_settings import load_llm_settings

        settings = load_llm_settings()
        default = str(settings.get("default_model") or "")
        assigned = (settings.get("models") or {}).get(use_case) if use_case else ""
        for item in (assigned, default, current):
            text = str(item or "").strip()
            if text and text not in models:
                models.append(text)
    except Exception:
        pass
    if not models:
        models = [use_case or "default"]
    return models, models[0]


def list_agents() -> dict[str, Any]:
    registry = load_agent_versions()
    agents: dict[str, Any] = {}
    for agent in AGENTS:
        versions = []
        names = registered_versions(agent, registry)
        if agent == "patient_values":
            mapping_names = [item for item in names if item in {"V2", "V3"}]
            if mapping_names:
                names = mapping_names
        if agent == "reasoning":
            current = [item for item in names if item in {"V9", "V10"}]
            if current:
                names = current
        latest = default_version(agent, registry)
        for version in names:
            versions.append(
                {
                    "version": version,
                    "default": version == latest,
                }
            )
        models, default_model = models_for_agent(agent)
        agents[agent] = {
            "versions": versions,
            "models": models,
            "default_model": default_model,
        }
    return {"agents": agents}


def load_setup(kb_hash: str, preferences_path: Path | None = None) -> dict[str, Any] | None:
    prefs = load_ui_preferences(preferences_path)
    stored = prefs.get(SETUP_PREF_KEY)
    if not isinstance(stored, dict):
        return None
    row = stored.get(str(kb_hash or ""))
    return dict(row) if isinstance(row, dict) else None


def require_setup(kb_hash: str, setup_id: str | None = None) -> dict[str, Any]:
    accepted = load_setup(kb_hash)
    if accepted is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="accept a setup first",
        )
    error = guard_setup(accepted)
    if error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=error)
    if setup_id is not None and str(setup_id).strip() and str(setup_id) != str(accepted.get("setup_id") or ""):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="setup changed; reload",
        )
    return accepted


def guard_setup(setup: dict[str, Any]) -> str | None:
    from app.mapping_service import MappingVersionUnavailable, require_mapping_version

    agents = setup.get("agents") if isinstance(setup.get("agents"), dict) else {}
    registry = load_agent_versions()
    for agent in AGENTS:
        row = agents.get(agent) if isinstance(agents.get(agent), dict) else {}
        version = str(row.get("version") or "")
        if not version:
            continue
        if agent == "patient_values":
            try:
                require_mapping_version(version)
            except MappingVersionUnavailable as exc:
                return str(exc)
            continue
        by_agent = registry.get(agent) if isinstance(registry.get(agent), dict) else {}
        if version not in by_agent:
            return f"{agent} {version} is not in the registry"
    return None

