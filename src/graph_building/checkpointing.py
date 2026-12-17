"""Checkpoint manager: labelled state manifests, no file copies."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from graph_building.continuation import write_continuation
from graph_building.GraphBuilder import GraphBuilder
from graph_building.run_state import (
    GRAPH_STORE,
    RunStateError,
    existing_labelled_counter,
    get_run_state,
    labelled_manifests,
    persist_run,
    state_dir,
)


def existing_checkpoint_counter(run_path: Path) -> int:
    """Highest NNNN_ prefix already used on labelled state manifests."""
    return existing_labelled_counter(Path(run_path))


class CheckpointManager:
    """Creates labelled state manifests. Nothing is copied."""

    def __init__(
        self,
        run_path: Path,
        kg_builder: GraphBuilder,
        memory_file: Path,
        skills_dir: Path | None = None,
        counter_start: int = 0,
        progress_logger: Any | None = None,
        agent_name: str = "",
    ):
        self.run_path = Path(run_path)
        self.kg_builder = kg_builder
        self.memory_file = Path(memory_file)
        self.skills_dir = Path(skills_dir) if skills_dir is not None else self.run_path / "skills"
        self.agent_name = agent_name
        self._counter = counter_start
        self._history: list[dict[str, Any]] = []
        self._progress_logger = progress_logger
        self._lock = threading.RLock()
        self._turn_label: str | None = None
        self._last_checkpoint_name: str | None = None

    def begin_model_turn(self) -> None:
        """Allow one tool checkpoint again. Called before each model reply."""
        with self._lock:
            self._turn_label = None

    def create_checkpoint_for_turn(self, label: str, note: str = "") -> tuple[Path | None, str | None]:
        """Save one snapshot for this model turn. A later call returns an error and writes nothing."""
        with self._lock:
            if self._turn_label is not None:
                return None, (
                    f"Error: this turn already saved checkpoint '{self._turn_label}'. "
                    "Keep working. Checkpoint again after the next coherent set of diagnoses."
                )
            try:
                path = self.create_checkpoint(label=label, note=note)
            except RunStateError as exc:
                return None, str(exc)
            self._turn_label = label
            return path, None

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def _slug(self, label: str) -> str:
        """Create a filesystem-safe slug from a free-text checkpoint label."""
        import re

        cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip()).strip("_")
        return cleaned or "checkpoint"

    def create_checkpoint(self, label: str, note: str = "") -> Path:
        """Persist a labelled state manifest and return its path."""
        self._counter += 1
        slug = self._slug(label)
        checkpoint_name = f"{self._counter:04d}_{slug}"
        timestamp = datetime.now(timezone.utc).isoformat()
        state = get_run_state(self.run_path)
        state.attach_graph(self.kg_builder)
        outcome = persist_run(self.run_path, label=checkpoint_name)
        if not outcome.ok:
            self._counter -= 1
            raise RunStateError(outcome.error or "labelled checkpoint save failed")
        graph_summary = self.kg_builder.get_graph_summary()
        checkpoint_manifest = {
            "checkpoint_name": checkpoint_name,
            "label": label,
            "note": note,
            "timestamp": timestamp,
            "counter": self._counter,
            "version": outcome.version,
            "files": dict(outcome.saved_files),
            "graph_summary": graph_summary,
        }
        self._history.append(checkpoint_manifest)
        self._last_checkpoint_name = checkpoint_name
        write_continuation(
            self.run_path,
            status="running",
            agent_name=self.agent_name,
            note=note or f"Checkpoint {label}",
            extra={"last_checkpoint": checkpoint_name, "state_version": outcome.version},
        )
        if self._progress_logger is not None:
            try:
                self._progress_logger.on_checkpoint(label, state_dir(self.run_path))
            except Exception:
                pass
        return state_dir(self.run_path) / f"manifest.v{outcome.version:06d}.json"

    def save_final_graph(self) -> Path:
        """Persist dirty stores, including the graph, into state/."""
        state = get_run_state(self.run_path)
        state.attach_graph(self.kg_builder)
        persist_run(self.run_path)
        return state_dir(self.run_path)

    def load_checkpoint_into_builder(self, checkpoint_name: str) -> None:
        """Reload a labelled checkpoint's graph into the current builder."""
        wanted = str(checkpoint_name or "").strip()
        for _version, label, payload in labelled_manifests(self.run_path):
            if label != wanted:
                continue
            files = payload.get("files") if isinstance(payload.get("files"), dict) else {}
            meta = files.get(GRAPH_STORE) if isinstance(files, dict) else None
            if not isinstance(meta, dict) or not meta.get("path"):
                raise FileNotFoundError(f"Checkpoint graph not found for {wanted}")
            graph_path = state_dir(self.run_path) / str(meta["path"])
            if not graph_path.is_file():
                raise FileNotFoundError(f"Checkpoint graph not found: {graph_path}")
            self.kg_builder.load_graph(graph_path)
            return
        raise FileNotFoundError(f"Checkpoint graph not found: {wanted}")
