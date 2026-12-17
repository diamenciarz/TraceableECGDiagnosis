"""Rebuild indexed context for a reasoning run from the lead's step record."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graph_building.context_requests import load_request
from ecgpipeline.step_records import execution_rows
from graph_building.cost import load_step_cost_series
from graph_building.progress import history_outline
from graph_building.turn_context import reconstruct_turn_context


def turn_context_for_run(
    run_dir: Path,
    *,
    checkpoint: int = 0,
    turn: int = 0,
) -> dict[str, Any]:
    """Same row format as the builder; reuses ``reconstruct_turn_context``."""
    folder = Path(run_dir)
    rows = execution_rows(folder)
    return reconstruct_turn_context(
        rows,
        checkpoint=int(checkpoint),
        turn=int(turn),
        cost_points=load_step_cost_series(folder),
        outline=history_outline(rows),
        request=load_request(folder, int(checkpoint), int(turn)),
    )
