"""STA-329: read-only reasoning run tree (Inspector B2)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from run_records.money import row_cost_usd, sum_row_cost_usd
from run_records.reader import read_run, run_as_dict

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
PATIENT_CANARY = "PATIENT_CANARY_secret_qt_interval_phrase"

V7_LEAD_USD = 0.20
V7_TREE_USD = 0.05
V7_SIGNAL_USD = 0.03
V7_TOTAL_USD = V7_LEAD_USD + V7_TREE_USD + V7_SIGNAL_USD
V6_LEAD_USD = 0.11
V6_WORKER_USD = 0.04
V5_LEAD_USD = 0.08


def _write(root: Path, relative: str, body: str | dict | list) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(body, (dict, list)):
        text = json.dumps(body, indent=2, ensure_ascii=False) + "\n"
    else:
        text = body if body.endswith("\n") else body + "\n"
    path.write_text(text, encoding="utf-8")


def _jsonl(root: Path, relative: str, rows: list[dict[str, Any]]) -> None:
    """A case B run keeps no events / execution / cost files: those rows go to ``work/steps``."""
    from ecgpipeline.worker_threads import worker_id_from_dir_name
    from tests.helpers.step_fixtures import write_cost_rows, write_lead_rows, write_worker_events

    parts = relative.split("/")
    if relative == "cost.jsonl":
        write_cost_rows(root, rows)
    elif relative == "execution_log.jsonl":
        write_lead_rows(root, rows)
    elif len(parts) == 3 and parts[0] == "workers" and parts[2] == "events.jsonl":
        write_worker_events(root, worker_id_from_dir_name(parts[1]), rows)
    else:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )


def _file_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _cost_row(
    *,
    usd: float,
    agent_id: str,
    role: str,
    turn: int,
    prompt: int,
    completion: int,
    cached: int = 0,
    money_field: str = "cost_usd",
    worker_kind: str | None = None,
    parent_id: str | None = None,
    tool_names: list[str] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "at": "2026-11-04T00:00:00+00:00",
        "model": "fake/model",
        "category": "completion",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        money_field: usd,
        "usd_source": "provider",
        "agent_id": agent_id,
        "role": role,
        "checkpoint_index": 0,
        "turn": turn,
    }
    if parent_id:
        row["parent_id"] = parent_id
    if worker_kind:
        row["worker_kind"] = worker_kind
    if tool_names:
        row["tool_names"] = tool_names
    return row


def v7_complete_folder(base: Path) -> Path:
    """Recorded V7 reasoning run under ``<kb>/<kind>/<dataset>/<name>/<agent>``."""
    run_dir = base / "kbA" / "offline" / "mitdb" / "100" / "V7"
    _write(
        run_dir,
        "continuation.json",
        {
            "schema_version": 1,
            "status": "completed",
            "agent_name": "V7",
            "note": "Run finished",
        },
    )
    _write(run_dir, "progress.json", {"percent": 100.0, "note": "completed"})
    _write(run_dir, "report.md", f"# Report\n{PATIENT_CANARY}\n")
    _write(run_dir, "report.json", {"markdown": PATIENT_CANARY, "incomplete": False})
    _write(run_dir, "case.json", {"schema_version": 1, "note": PATIENT_CANARY})
    _jsonl(
        run_dir,
        "cost.jsonl",
        [
            _cost_row(
                usd=V7_LEAD_USD,
                agent_id="V7",
                role="lead",
                turn=0,
                prompt=100,
                completion=20,
                tool_names=["inspect_rule"],
            ),
            _cost_row(
                usd=V7_TREE_USD,
                agent_id="tree:Long_QT",
                role="worker",
                worker_kind="tree",
                parent_id="V7",
                turn=0,
                prompt=40,
                completion=8,
                cached=4,
            ),
            _cost_row(
                usd=V7_SIGNAL_USD,
                agent_id="signal_check:signal_check",
                role="worker",
                parent_id="V7",
                turn=0,
                prompt=30,
                completion=6,
            ),
        ],
    )
    _jsonl(
        run_dir,
        "execution_log.jsonl",
        [
            {
                "kind": "system",
                "title": "System prompt",
                "body": PATIENT_CANARY,
                "checkpoint_index": 0,
            },
            {
                "kind": "tool_call",
                "name": "inspect_rule",
                "call_id": "call-inspect",
                "turn": 0,
                "checkpoint_index": 0,
                "body": {"id": "plain_rule", "note": PATIENT_CANARY},
            },
            {
                "kind": "tool_result",
                "name": "inspect_rule",
                "call_id": "call-inspect",
                "turn": 0,
                "checkpoint_index": 0,
                "body": PATIENT_CANARY,
            },
            {"kind": "complete", "title": "done", "checkpoint_index": 0},
        ],
    )
    _jsonl(
        run_dir,
        "run_log.jsonl",
        [
            {
                "event": "tool_call",
                "agent_id": "V7",
                "role": "lead",
                "tool": "inspect_rule",
                "call_id": "call-inspect",
                "turn": 0,
                "arguments": {"id": "plain_rule", "quote": PATIENT_CANARY},
                "result_summary": PATIENT_CANARY,
                "result_bytes": len(PATIENT_CANARY),
                "cost_usd": V7_LEAD_USD,
            }
        ],
    )
    _write(
        run_dir,
        "workers/index.json",
        {
            "workers": [
                {
                    "id": "tree:Long_QT",
                    "diagnosis": "Long_QT",
                    "state": "finished",
                    "worker_kind": "tree",
                    "prompt_tokens": 40,
                    "completion_tokens": 8,
                    "cached_tokens": 4,
                    "usd": V7_TREE_USD,
                    "cost_known": True,
                },
                {
                    "id": "signal_check:signal_check",
                    "diagnosis": "",
                    "state": "finished",
                    "role": "worker",
                    "prompt_tokens": 30,
                    "completion_tokens": 6,
                    "usd": V7_SIGNAL_USD,
                    "cost_known": True,
                },
            ],
            "wait_edges": [],
            "totals": {
                "prompt_tokens": 70,
                "completion_tokens": 14,
                "cached_tokens": 4,
                "usd": V7_TREE_USD + V7_SIGNAL_USD,
                "cost_known": True,
            },
        },
    )
    _jsonl(
        run_dir,
        "workers/tree:Long_QT/events.jsonl",
        [
            {"kind": "started", "diagnosis": "Long_QT", "wave": 0},
            {"kind": "turn", "turn": 0, "context_length": 128000, "argument": PATIENT_CANARY},
            {"kind": "result", "verdict": "present", "argument": PATIENT_CANARY},
        ],
    )
    _jsonl(
        run_dir,
        "workers/signal_check:signal_check/events.jsonl",
        [
            {"kind": "started", "wave": 0},
            {"kind": "turn", "turn": 0},
            {"kind": "result"},
        ],
    )
    _write(
        run_dir,
        "workers/tree:Long_QT/messages.jsonl",
        json.dumps({"role": "assistant", "content": PATIENT_CANARY}, ensure_ascii=False) + "\n",
    )
    return run_dir


def v6_folder(base: Path) -> Path:
    run_dir = base / "kbB" / "uploaded" / "demo" / "rec-6" / "V6"
    _write(
        run_dir,
        "continuation.json",
        {"schema_version": 1, "status": "completed", "agent_name": "V6", "note": "Run finished"},
    )
    _write(run_dir, "progress.json", {"percent": 100.0, "note": "completed"})
    _jsonl(
        run_dir,
        "cost.jsonl",
        [
            _cost_row(
                usd=V6_LEAD_USD,
                agent_id="V6",
                role="lead",
                turn=0,
                prompt=80,
                completion=10,
                money_field="usd",
            ),
            _cost_row(
                usd=V6_WORKER_USD,
                agent_id="Long_QT",
                role="worker",
                parent_id="V6",
                turn=0,
                prompt=25,
                completion=5,
                money_field="usd",
            ),
        ],
    )
    _jsonl(
        run_dir,
        "execution_log.jsonl",
        [
            {
                "kind": "tool_call",
                "name": "inspect_rule",
                "call_id": "v6-call",
                "turn": 0,
                "body": {"id": "rule-1"},
            },
            {
                "kind": "tool_result",
                "name": "inspect_rule",
                "call_id": "v6-call",
                "turn": 0,
                "body": "ok",
            },
        ],
    )
    _write(
        run_dir,
        "workers/index.json",
        {
            "workers": [
                {"id": "Long_QT", "diagnosis": "Long_QT", "state": "finished", "usd": V6_WORKER_USD}
            ],
            "totals": {"usd": V6_WORKER_USD, "cost_known": True},
        },
    )
    _jsonl(
        run_dir,
        "workers/Long_QT/events.jsonl",
        [{"kind": "started", "diagnosis": "Long_QT"}, {"kind": "result"}],
    )
    return run_dir


def v5_legacy_folder(base: Path) -> Path:
    run_dir = base / "kbC" / "offline" / "demo" / "legacy-v5"
    _write(
        run_dir,
        "continuation.json",
        {"schema_version": 1, "status": "completed", "agent_name": "V5", "note": "Run finished"},
    )
    _jsonl(
        run_dir,
        "cost.jsonl",
        [
            _cost_row(
                usd=V5_LEAD_USD,
                agent_id="V5",
                role="lead",
                turn=0,
                prompt=50,
                completion=5,
                money_field="usd",
            )
        ],
    )
    _jsonl(
        run_dir,
        "execution_log.jsonl",
        [{"kind": "complete", "title": "done", "checkpoint_index": 0}],
    )
    return run_dir


def stopped_half_written_folder(base: Path) -> Path:
    run_dir = base / "kbD" / "offline" / "mitdb" / "stopped-1" / "V7"
    _write(
        run_dir,
        "continuation.json",
        {
            "schema_version": 1,
            "status": "completed",
            "agent_name": "V7",
            "note": "cost limit reached",
            "extra": {"stop_reason": "cost limit reached"},
        },
    )
    _write(run_dir, "progress.json", {"percent": 100.0, "note": "completed"})
    _jsonl(
        run_dir,
        "cost.jsonl",
        [
            _cost_row(
                usd=0.12,
                agent_id="V7",
                role="lead",
                turn=0,
                prompt=10,
                completion=2,
            )
        ],
    )
    _jsonl(
        run_dir,
        "execution_log.jsonl",
        [
            {
                "kind": "tool_call",
                "name": "inspect_rule",
                "call_id": "open-1",
                "turn": 0,
                "body": {"id": "rule"},
            },
            {"kind": "this line is not json", "broken": True},
        ],
    )
    # Last line truncated as a half-written write.
    from ecgpipeline.step_records import execution_log_path

    path = execution_log_path(run_dir)
    path.write_text(path.read_text(encoding="utf-8") + '{"kind": "tool_resul', encoding="utf-8")
    _jsonl(
        run_dir,
        "workers/tree:STEMI/events.jsonl",
        [{"kind": "started", "diagnosis": "STEMI"}, {"kind": "turn", "turn": 0}],
    )
    return run_dir


def test_v7_recorded_folder_tree_totals_and_workers(tmp_path: Path) -> None:
    run_dir = v7_complete_folder(tmp_path)
    tree = read_run(run_dir)
    assert tree.kind == "reasoning"
    assert tree.run_id == "kbA/offline/mitdb/100/V7"
    assert tree.kb_hash == "kbA"
    assert tree.path_kind == "offline"
    assert tree.dataset == "mitdb"
    assert tree.signal_id == "100"
    assert tree.agent_version == "V7"
    assert tree.setup_id is None
    assert tree.status == "completed"
    assert tree.stop is None
    assert tree.phase_count == 1
    assert tree.cost_usd == pytest.approx(V7_TOTAL_USD)
    assert tree.tokens.prompt == 170
    assert tree.tokens.completion == 34
    assert tree.tokens.cached == 4
    assert tree.tokens.total == 204

    phase = tree.phases[0]
    assert phase.phase_id == "reasoning"
    assert phase.cost_usd == pytest.approx(V7_TOTAL_USD)
    assert {ref.path for ref in phase.inputs} == {"case.json"}
    assert {ref.path for ref in phase.outputs} >= {"report.md", "report.json"}
    by_id = {agent.agent_id: agent for agent in phase.agents}
    assert set(by_id) == {"V7", "tree:Long_QT", "signal_check:signal_check"}
    assert by_id["V7"].kind == "lead"
    assert by_id["V7"].parent_id is None
    assert by_id["V7"].status == "finished"
    assert by_id["V7"].cost_usd == pytest.approx(V7_LEAD_USD)
    assert by_id["tree:Long_QT"].kind == "tree"
    assert by_id["tree:Long_QT"].parent_id == "V7"
    assert by_id["tree:Long_QT"].diagnosis_id == "Long_QT"
    assert by_id["tree:Long_QT"].cost_usd == pytest.approx(V7_TREE_USD)
    assert by_id["tree:Long_QT"].status == "finished"
    assert by_id["signal_check:signal_check"].kind == "worker"
    assert by_id["signal_check:signal_check"].cost_usd == pytest.approx(V7_SIGNAL_USD)
    tools = {call.tool for call in by_id["V7"].calls}
    assert "inspect_rule" in tools
    inspect = next(call for call in by_id["V7"].calls if call.call_id == "call-inspect")
    assert inspect.arg_keys == ("id", "note")
    assert inspect.result_bytes == len(PATIENT_CANARY.encode("utf-8"))
    assert inspect.status == "ok"


def test_reader_costs_match_existing_run_totals(tmp_path: Path) -> None:
    from ecgpipeline.step_records import cost_rows
    from graph_building.cost import cost_breakdowns, load_step_cost_series

    run_dir = v7_complete_folder(tmp_path)
    tree = read_run(run_dir)
    rows = cost_rows(run_dir)
    assert rows and tree.cost_usd == pytest.approx(sum_row_cost_usd(rows))
    series = load_step_cost_series(run_dir)
    breakdown = cost_breakdowns(series)
    assert breakdown["total_usd"] == pytest.approx(tree.cost_usd)
    phase = tree.phases[0]
    assert phase.cost_usd == pytest.approx(tree.cost_usd)
    by_id = {agent.agent_id: agent for agent in phase.agents}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = "V7" if str(row.get("role") or "") == "lead" else str(row.get("agent_id"))
        grouped.setdefault(key, []).append(row)
    for agent_id, agent_rows in grouped.items():
        assert by_id[agent_id].cost_usd == pytest.approx(sum_row_cost_usd(agent_rows))
        assert by_id[agent_id].cost_usd == pytest.approx(
            sum(row_cost_usd(row) or 0.0 for row in agent_rows)
        )


def test_v6_and_v5_legacy_folders_read(tmp_path: Path) -> None:
    v6 = read_run(v6_folder(tmp_path))
    assert v6.agent_version == "V6"
    assert v6.run_id == "kbB/uploaded/demo/rec-6/V6"
    assert v6.cost_usd == pytest.approx(V6_LEAD_USD + V6_WORKER_USD)
    workers = {agent.agent_id: agent for agent in v6.phases[0].agents}
    assert "Long_QT" in workers
    assert workers["Long_QT"].kind == "worker"
    assert workers["Long_QT"].cost_usd == pytest.approx(V6_WORKER_USD)

    v5 = read_run(v5_legacy_folder(tmp_path))
    assert v5.agent_version == "V5"
    assert v5.run_id == "kbC/offline/demo/legacy-v5"
    assert v5.signal_id == "legacy-v5"
    assert v5.cost_usd == pytest.approx(V5_LEAD_USD)
    assert v5.phases[0].agents[0].agent_id == "V5"


def test_half_written_cost_stop_still_reads(tmp_path: Path) -> None:
    run_dir = stopped_half_written_folder(tmp_path)
    tree = read_run(run_dir)
    assert tree.stop is not None
    assert tree.stop.reason == "cost limit reached"
    assert tree.status == "completed"
    assert tree.phases[0].stop is not None
    assert tree.phases[0].stop.reason == "cost limit reached"
    assert tree.cost_usd == pytest.approx(0.12)
    by_id = {agent.agent_id: agent for agent in tree.phases[0].agents}
    assert "tree:STEMI" in by_id
    assert by_id["tree:STEMI"].status == "running"
    assert by_id["tree:STEMI"].diagnosis_id == "STEMI"
    lead = by_id["V7"]
    open_call = next(call for call in lead.calls if call.call_id == "open-1")
    assert open_call.status == "open"


def test_reader_writes_nothing(tmp_path: Path) -> None:
    run_dir = v7_complete_folder(tmp_path)
    before = _file_hashes(run_dir)
    read_run(run_dir)
    read_run(run_dir)
    after = _file_hashes(run_dir)
    assert after == before


def test_planted_patient_text_never_appears_in_reader_output(tmp_path: Path) -> None:
    run_dir = v7_complete_folder(tmp_path)
    payload = json.dumps(run_as_dict(read_run(run_dir)), ensure_ascii=False, default=str)
    assert PATIENT_CANARY not in payload
    assert "secret_qt_interval" not in payload


def test_worker_kind_wins_over_role(tmp_path: Path) -> None:
    run_dir = tmp_path / "kbE" / "offline" / "ds" / "kind" / "V7"
    _write(
        run_dir,
        "continuation.json",
        {"status": "completed", "agent_name": "V7"},
    )
    _jsonl(
        run_dir,
        "cost.jsonl",
        [
            _cost_row(
                usd=0.01,
                agent_id="qualifier_eval:Q1",
                role="worker",
                worker_kind="qualifier_eval",
                parent_id="V7",
                turn=0,
                prompt=1,
                completion=1,
            )
        ],
    )
    _write(
        run_dir,
        "workers/index.json",
        {
            "workers": [
                {
                    "id": "qualifier_eval:Q1",
                    "state": "finished",
                    "role": "worker",
                    "worker_kind": "qualifier_eval",
                }
            ]
        },
    )
    _jsonl(run_dir, "workers/qualifier_eval:Q1/events.jsonl", [{"kind": "result"}])
    tree = read_run(run_dir)
    worker = next(agent for agent in tree.phases[0].agents if agent.agent_id == "qualifier_eval:Q1")
    assert worker.kind == "qualifier_eval"


def test_reader_reads_percent_encoded_worker_folder(tmp_path: Path) -> None:
    from ecgpipeline.worker_threads import worker_dir_name

    worker_id = "tree:Encoded_Case"
    folder = worker_dir_name(worker_id)
    assert ":" not in folder
    run_dir = tmp_path / "kb" / "offline" / "ds" / "sig" / "V7"
    run_dir.mkdir(parents=True)
    _jsonl(
        run_dir,
        f"workers/{folder}/events.jsonl",
        [{"kind": "started", "diagnosis": "Encoded_Case"}, {"kind": "result"}],
    )
    tree = read_run(run_dir)
    by_id = {agent.agent_id: agent for agent in tree.phases[0].agents}
    assert worker_id in by_id
    assert by_id[worker_id].diagnosis_id == "Encoded_Case"


def test_empty_and_corrupt_files_still_read(tmp_path: Path) -> None:
    run_dir = tmp_path / "kbF" / "offline" / "ds" / "empty" / "V7"
    run_dir.mkdir(parents=True)
    (run_dir / "continuation.json").write_text("{not json", encoding="utf-8")
    (run_dir / "cost.jsonl").write_text("\nnot-json\n", encoding="utf-8")
    tree = read_run(run_dir)
    assert tree.kind == "reasoning"
    assert tree.status == "running"
    assert tree.cost_usd is None
    assert tree.phases[0].agents[0].agent_id == "V7"


def test_reader_is_kernel_readonly() -> None:
    path = SRC_ROOT / "run_records" / "reader.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    banned_packages = {"graph_building", "reasoning", "app", "literature", "mapping"}
    write_names = {"replace_text", "append_text", "write_text", "mkdir"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call):
            func = node.func
            name = ""
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name in write_names:
                raise AssertionError(f"reader.py must not call {name}")
            if isinstance(func, ast.Name) and func.id == "open":
                for arg in node.args[1:]:
                    if isinstance(arg, ast.Constant) and str(arg.value).strip("rt"):
                        raise AssertionError("reader.py must not open files for write")
    assert not imported & banned_packages
    assert "row_cost_usd" in source
