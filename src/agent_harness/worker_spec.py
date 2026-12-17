"""Shared V7 worker spec: name plus six settings (STA-317 / STA-322).

Agent packages instantiate this type. Reasoning keeps a thin subclass at
``reasoning.worker_spec`` so ``system_prompt_text`` still takes a package name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

MakeTools = Callable[..., Sequence[Any]]
OwnMessage = Callable[..., Any]
PrefixBuilder = Callable[..., Sequence[Any]]
OutcomeParser = Callable[..., Any]
StartedPayload = Callable[..., Mapping[str, Any]]


@dataclass(frozen=True)
class WorkerPrompt:
    file: str
    system_id: str = ""


@dataclass(frozen=True)
class WorkerTools:
    make_tools: MakeTools = field(default=lambda *args, **kwargs: ())
    bind_result_tools: MakeTools | None = None


@dataclass(frozen=True)
class WorkerOutput:
    parse_outcome: OutcomeParser | None = None


@dataclass(frozen=True)
class WorkerTaskMessage:
    own_message: OwnMessage | None = None
    build_prefix: PrefixBuilder | None = None
    started_payload: StartedPayload | None = None


@dataclass(frozen=True)
class WorkerSpec:
    """One V7 worker kind: name and the six settings that actually differ."""

    name: str
    prompt: WorkerPrompt
    skills: tuple[str, ...]
    tools: WorkerTools
    output: WorkerOutput
    task_message: WorkerTaskMessage
    include_shared_case: bool
    before_resume: Callable[..., Mapping[str, Any]] | None = None
    after_resume: Callable[..., Mapping[str, Any] | None] | None = None

    @property
    def role(self) -> str:
        """Coarse run-log role for non-reasoning WorkerSpec callers (e.g. mapping)."""
        return "worker"

    def worker_id(self, item: Any) -> str:
        return derived_worker_id(self.name, item)

    def no_result_error(self) -> str:
        return f"{self.name} returned no result"

    def system_prompt_text(self, agent_path: Path) -> str:
        from agent_harness.prompt_loader import load_prompt, load_skills

        path = Path(agent_path)
        prompt = load_prompt(path, self.prompt.file).strip()
        skills = load_skills(path, self.skills).strip()
        parts = [part for part in (prompt, skills) if part]
        return "\n\n".join(parts).strip()


def derived_worker_id(name: str, item: Any) -> str:
    return f"{name}:{str(item or '').strip()}"


__all__ = [
    "WorkerOutput",
    "WorkerPrompt",
    "WorkerSpec",
    "WorkerTaskMessage",
    "WorkerTools",
    "derived_worker_id",
]
