"""Skill front matter and the unlocked-tools set for a run.

The mapping from skills to the tools they bring lives only in skill-file
front matter (``when:`` and ``tools:``). A tool is in view unless some
skill lists it. ``read_skill`` unlocks that skill's tools for the rest of
the run; the set is stored in ``unlocked_tools.json``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from ecgpipeline.file_queue import file_access
from graph_building.paths import UNLOCKED_TOOLS_FILENAME
from graph_building.run_state import UNLOCKED_TOOLS_STORE, mutate_store, store_payload

_FRONT_MATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)",
    re.DOTALL,
)
_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def skill_slug(name: str) -> str:
    cleaned = _SLUG_RE.sub("-", str(name or "").strip().lower()).strip("-")
    return cleaned or "skill"


def parse_skill_document(text: str) -> tuple[dict[str, Any], str]:
    """Split YAML front matter from the skill body.

    ``when`` is one line. ``tools`` is the names that skill brings. The body
    is what the model reads.
    """
    raw = str(text or "")
    meta: dict[str, Any] = {"when": "", "tools": []}
    match = _FRONT_MATTER_RE.match(raw)
    if match is None:
        return meta, raw
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return meta, raw[match.end() :]
    if isinstance(parsed, dict):
        meta["when"] = _when_line(parsed.get("when"))
        meta["tools"] = _tool_names(parsed.get("tools"))
    return meta, raw[match.end() :]


def skill_body(text: str) -> str:
    """Skill text without front matter."""
    _meta, body = parse_skill_document(text)
    return body


def _when_line(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return text.splitlines()[0].strip()


def _tool_names(value: Any) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()

    def _add(item: Any) -> None:
        name = str(item or "").strip()
        if not name or name in seen:
            return
        seen.add(name)
        names.append(name)

    if value is None or value is False:
        return names
    if isinstance(value, str):
        for part in value.split(","):
            _add(part)
        return names
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, str) and "," in item:
                for part in item.split(","):
                    _add(part)
            else:
                _add(item)
        return names
    _add(value)
    return names


def load_skill_catalog(*folders: Path | None) -> dict[str, dict[str, Any]]:
    """Slug -> ``{when, tools}``. Later folders override earlier ones."""
    catalog: dict[str, dict[str, Any]] = {}
    for folder in folders:
        if folder is None:
            continue
        root = Path(folder)
        if not root.is_dir():
            continue
        with file_access(root):
            paths = sorted(root.glob("*.md"))
        for path in paths:
            slug = skill_slug(path.stem)
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            meta, _body = parse_skill_document(text)
            catalog[slug] = {
                "when": str(meta.get("when") or ""),
                "tools": list(meta.get("tools") or []),
            }
    from symptom_detection.ecg_script_sandbox import scripts_enabled

    if not scripts_enabled():
        catalog.pop("ecg_scripts", None)
    return catalog


def gated_tool_skills(catalog: dict[str, dict[str, Any]] | None) -> dict[str, str]:
    """Tool name -> skill slug. First skill that lists the tool wins."""
    mapping: dict[str, str] = {}
    for slug, meta in (catalog or {}).items():
        for name in meta.get("tools") or []:
            tool = str(name or "").strip()
            if tool and tool not in mapping:
                mapping[tool] = slug
    return mapping


def gated_tool_names(catalog: dict[str, dict[str, Any]] | None) -> set[str]:
    return set(gated_tool_skills(catalog))


def unlocked_tools_path(run_path: Path) -> Path:
    return Path(run_path) / UNLOCKED_TOOLS_FILENAME


def _empty_unlocked() -> dict[str, list[str]]:
    return {"skills": [], "tools": []}


def _normalize_unlocked(payload: Any) -> dict[str, list[str]]:
    skills: list[str] = []
    tools: list[str] = []
    seen_skills: set[str] = set()
    seen_tools: set[str] = set()
    if isinstance(payload, list):
        for item in payload:
            slug = skill_slug(str(item or ""))
            if slug not in seen_skills:
                seen_skills.add(slug)
                skills.append(slug)
        return {"skills": skills, "tools": tools}
    if not isinstance(payload, dict):
        return _empty_unlocked()
    for item in payload.get("skills") or []:
        slug = skill_slug(str(item or ""))
        if slug and slug not in seen_skills:
            seen_skills.add(slug)
            skills.append(slug)
    for item in payload.get("tools") or []:
        name = str(item or "").strip()
        if name and name not in seen_tools:
            seen_tools.add(name)
            tools.append(name)
    return {"skills": skills, "tools": tools}


def load_unlocked_tools(run_path: Path | None) -> dict[str, list[str]]:
    """Skills and tool names stored for this run. Missing store is empty."""
    if run_path is None:
        return _empty_unlocked()
    return _normalize_unlocked(store_payload(Path(run_path), UNLOCKED_TOOLS_STORE))


def unlock_skill(
    run_path: Path | None,
    skill_name: str,
    catalog: dict[str, dict[str, Any]] | None = None,
) -> dict[str, list[str]]:
    """Record that ``skill_name`` is loaded. Persist skills and its tools."""
    if run_path is None:
        return _empty_unlocked()
    slug = skill_slug(skill_name)
    listed = []
    if catalog is not None and slug in catalog:
        listed = list(catalog[slug].get("tools") or [])
    box: dict[str, dict[str, list[str]]] = {}

    def merge(current: Any) -> dict[str, list[str]]:
        state = _normalize_unlocked(current)
        if slug not in state["skills"]:
            state["skills"].append(slug)
        seen = set(state["tools"])
        for name in listed:
            tool = str(name or "").strip()
            if tool and tool not in seen:
                seen.add(tool)
                state["tools"].append(tool)
        box["state"] = state
        return state

    mutate_store(Path(run_path), UNLOCKED_TOOLS_STORE, merge, label="unlocked_tools")
    return box["state"]


def unlocked_name_set(
    state: dict[str, Sequence[str]] | None,
    catalog: dict[str, dict[str, Any]] | None = None,
    prefix_skills: Sequence[str] | None = None,
) -> set[str]:
    """Tool names currently unlocked, including prefix skills' tools."""
    names: set[str] = set()
    stored = state or _empty_unlocked()
    for item in stored.get("tools") or []:
        name = str(item or "").strip()
        if name:
            names.add(name)
    slugs = [skill_slug(item) for item in (stored.get("skills") or []) if str(item).strip()]
    slugs.extend(skill_slug(item) for item in (prefix_skills or []) if str(item).strip())
    for slug in slugs:
        if catalog is None:
            continue
        meta = catalog.get(slug) or {}
        for item in meta.get("tools") or []:
            name = str(item or "").strip()
            if name:
                names.add(name)
    return names


SKILL_INDEX_PLACEHOLDER = "{skill_index}"


def format_skill_index(
    catalog: dict[str, dict[str, Any]] | None,
    *,
    prefix_skills: Sequence[str] | None = None,
    on_demand_skills: Sequence[str] | None = None,
) -> str:
    """One index line per skill, from each file's ``when:`` front matter."""
    skills = catalog or {}
    prefix = [skill_slug(item) for item in (prefix_skills or []) if str(item).strip()]
    on_demand = [skill_slug(item) for item in (on_demand_skills or []) if str(item).strip()]
    prefix_set = set(prefix)
    order: list[str] = []
    seen: set[str] = set()
    for slug in (*prefix, *on_demand, *sorted(skills)):
        if slug not in skills or slug in seen:
            continue
        seen.add(slug)
        order.append(slug)
    lines: list[str] = []
    for slug in order:
        meta = skills.get(slug) or {}
        when = str(meta.get("when") or "").strip() or "When that part of the job starts."
        tools = [str(item).strip() for item in (meta.get("tools") or []) if str(item).strip()]
        if slug in prefix_set:
            where = "already in this prompt"
        elif tools:
            where = "read_skill; brings " + ", ".join(tools)
        else:
            where = "read_skill"
        lines.append(f"- {slug} — {when} ({where})")
    return "\n".join(lines)


def fill_skill_index(text: str, index: str) -> str:
    """Replace ``{skill_index}`` in the main prompt, or append a Skills section."""
    body = str(text or "")
    rendered = str(index or "").strip()
    if SKILL_INDEX_PLACEHOLDER in body:
        return body.replace(SKILL_INDEX_PLACEHOLDER, rendered)
    if not rendered:
        return body
    return body.rstrip() + "\n\n## Skills\n\n" + rendered + "\n"


def registered_tool_name(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("name") or "").strip()
    return str(getattr(item, "name", "") or "").strip()


def model_facing_tools(
    tools: Sequence[Any] | None,
    *,
    gated: Iterable[str] | None = None,
    unlocked: Iterable[str] | None = None,
) -> list[Any]:
    """Keep registration order. A gated name is hidden until unlocked."""
    hidden = {str(item).strip() for item in (gated or []) if str(item).strip()}
    open_names = {str(item).strip() for item in (unlocked or []) if str(item).strip()}
    visible: list[Any] = []
    for item in tools or []:
        name = registered_tool_name(item)
        if name and name in hidden and name not in open_names:
            continue
        visible.append(item)
    return visible
