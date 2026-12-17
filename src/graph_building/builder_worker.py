"""Long-lived process that imports AgentRunner once and runs overlay jobs.

The viewer API talks to this process over stdin/stdout JSON lines so each
Start Run does not pay the openai 3.x types import.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, TextIO


def _emit(payload: dict[str, Any], stream: TextIO | None = None) -> None:
    handle = stream if stream is not None else sys.stdout
    handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    handle.flush()


def _run_stub(job: dict[str, Any]) -> dict[str, Any]:
    marker = str(job.get("marker") or "").strip()
    if marker:
        path = Path(marker)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ok\n", encoding="utf-8")
    return {"summary": "stub"}


def _run_agent(job: dict[str, Any]) -> dict[str, Any]:
    from graph_building.paths import RUN_DIR
    from graph_building.runner import AgentRunner

    run_name = str(job.get("run_name") or "").strip()
    agent = str(job.get("agent") or "").strip()
    if not run_name or not agent:
        raise ValueError("job requires agent and run_name")
    run_path = RUN_DIR / run_name
    run_path.mkdir(parents=True, exist_ok=True)
    if "user_prompt" in job:
        user_prompt: str | None = str(job.get("user_prompt") or "").strip()
    else:
        user_prompt = None
    runner = AgentRunner(
        agent,
        run_name=run_name,
        fork_from=str(job.get("fork") or "").strip() or None,
        continue_from=str(job.get("continue_from") or "").strip() or None,
        user_prompt=user_prompt,
        resume_thread=bool(job.get("resume_thread")),
        source_selection=str(job.get("source_selection") or "").strip() or None,
    )
    return runner.run() or {}


def run_loop(
    *,
    stub: bool = False,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    incoming = stdin if stdin is not None else sys.stdin
    outgoing = stdout if stdout is not None else sys.stdout
    if not stub:
        _emit({"op": "loading"}, outgoing)
        from graph_building.runner import AgentRunner  # noqa: F401
    _emit({"op": "ready"}, outgoing)
    for raw in incoming:
        line = raw.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
        except json.JSONDecodeError:
            _emit({"op": "failed", "error": "invalid json job"}, outgoing)
            continue
        op = str(job.get("op") or "run").strip()
        if op == "shutdown":
            _emit({"op": "bye"}, outgoing)
            return 0
        run_name = str(job.get("run_name") or "")
        try:
            result = _run_stub(job) if stub else _run_agent(job)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _emit(
                {
                    "op": "failed",
                    "run_name": run_name,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                outgoing,
            )
            continue
        _emit({"op": "finished", "run_name": run_name, "ok": True, "result": result}, outgoing)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="builder_worker")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Skip AgentRunner; write job['marker'] and emit finished.",
    )
    args = parser.parse_args(argv)
    try:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    return run_loop(stub=bool(args.stub))


if __name__ == "__main__":
    raise SystemExit(main())
