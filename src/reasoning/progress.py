"""Progress logging for reasoning runs.

The lead's turn rows (system, task, tool calls and results, checkpoints) are written to
the lead's step record, ``work/steps/lead/record.jsonl`` (``ecgpipeline.step_records``),
next to its ``model_call`` rows. There is no second execution log.
"""

from __future__ import annotations

from pathlib import Path

from graph_building.progress import RunProgressLogger
from reasoning.run_state import ReasoningRunState
from run_records.log_streams import LOG_STREAM_EXECUTION


class ReasoningProgressLogger(RunProgressLogger):
    """Uses ``ReasoningRunState.logs`` instead of the builder ``RunState`` registry."""

    def __init__(
        self,
        state: ReasoningRunState,
        *,
        print_to_stdout: bool = False,
        agent_id: str = "V8",
        role: str = "lead",
    ) -> None:
        self._run_state = state
        super().__init__(
            state.run_dir,
            print_to_stdout=print_to_stdout,
            agent_id=agent_id,
            role=role,
        )

    def _steps_dir(self) -> Path:
        return self._run_state.run_dir

    def _execution_log_path(self) -> Path:
        return self._run_state.logs.path_for(LOG_STREAM_EXECUTION)

    def _run_logs(self):
        return self._run_state.logs
