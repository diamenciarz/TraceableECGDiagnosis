"""Load prompt and skill files for builder and reasoning agent packages."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

SKILL_FRONT_MATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)",
    re.DOTALL,
)


def load_prompt(agent_path: Path, name: str) -> str:
    """Return ``prompts/<name>.txt``, or ``""`` when the file is missing."""
    path = Path(agent_path) / "prompts" / f"{name}.txt"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def skill_body(text: str) -> str:
    """Skill text without YAML front matter. No-op when none is present."""
    raw = str(text or "")
    match = SKILL_FRONT_MATTER_RE.match(raw)
    if match is None:
        return raw
    return raw[match.end() :]


def load_skills(agent_path: Path, names: Sequence[str]) -> str:
    """Join named skill files with the ``---`` separator both copies used.

    Missing files are skipped. Front matter is stripped so V5/V7 and reasoning
    stay unchanged; V2–V4 skill files have none, so their bytes stay the same.
    """
    parts: list[str] = []
    root = Path(agent_path)
    for name in names:
        path = root / "skills" / f"{name}.md"
        if path.is_file():
            parts.append(skill_body(path.read_text(encoding="utf-8")))
    return "\n\n---\n\n".join(parts)
