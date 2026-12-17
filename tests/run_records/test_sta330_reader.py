"""STA-330: inspector list, tree strip, and paginated calls on the B2 reader."""

from __future__ import annotations

from pathlib import Path

from run_records.log import SUMMARY_LIMIT
from run_records.reader import (
    TEXT_CAP,
    cap_inspector_text,
    list_runs,
    page_agent_calls,
    read_run,
    run_listing_dict,
    run_tree_dict,
)

from tests.run_records.test_sta329_reader import (
    PATIENT_CANARY,
    _jsonl,
    _write,
    v7_complete_folder,
)


def test_text_cap_matches_run_log_summary_limit() -> None:
    assert TEXT_CAP == SUMMARY_LIMIT == 240
    assert cap_inspector_text("x" * 240) == "x" * 240
    assert cap_inspector_text("x" * 241) == ("x" * 240) + "…"


def test_list_runs_and_tree_omit_calls(tmp_path: Path) -> None:
    run_dir = v7_complete_folder(tmp_path)
    listed = list_runs(tmp_path)
    assert [item.run_id for item in listed] == ["kbA/offline/mitdb/100/V7"]
    row = run_listing_dict(listed[0])
    assert "phases" not in row
    assert row["documents"]
    assert all("path" in doc for doc in row["documents"])
    assert PATIENT_CANARY not in str(row)
    tree = run_tree_dict(read_run(run_dir, include_calls=False))
    lead = tree["phases"][0]["agents"][0]
    assert "calls" not in lead
    assert lead["call_count"] >= 1


def test_page_agent_calls_does_not_return_the_whole_list(tmp_path: Path) -> None:
    run_dir = v7_complete_folder(tmp_path)
    run = read_run(run_dir)
    lead_id = run.phases[0].agents[0].agent_id
    page = page_agent_calls(run, lead_id, offset=0, limit=1)
    assert page["found"] is True
    assert page["total"] >= 1
    assert len(page["calls"]) == 1
    assert page["calls"][0]["tool"]
    assert "arg_keys" in page["calls"][0]
    blob = str(page)
    assert PATIENT_CANARY not in blob


def test_long_error_is_capped(tmp_path: Path) -> None:
    run_dir = tmp_path / "kbZ" / "offline" / "ds" / "long" / "V7"
    run_dir.mkdir(parents=True)
    (run_dir / "continuation.json").write_text(
        '{"status": "failed", "extra": {"error": "%s"}}' % ("E" * 400),
        encoding="utf-8",
    )
    tree = read_run(run_dir)
    assert tree.phases[0].error is not None
    assert len(tree.phases[0].error) == TEXT_CAP + 1
    assert tree.phases[0].error.endswith("…")


def test_v7_worker_kind_only_rows_group_lead_and_tree(tmp_path: Path) -> None:
    """STA-339: V7 cost rows carry worker_kind and no role; grouping uses cost_row_role."""
    run_dir = tmp_path / "kbA" / "offline" / "mitdb" / "kindonly" / "V7"
    _write(run_dir, "continuation.json", {"status": "completed", "agent_name": "V7"})
    _jsonl(
        run_dir,
        "cost.jsonl",
        [
            {
                "agent_id": "V7",
                "worker_kind": "lead",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "cost_usd": 0.2,
                "turn": 0,
            },
            {
                "agent_id": "tree:Long_QT",
                "worker_kind": "tree",
                "parent_id": "V7",
                "prompt_tokens": 4,
                "completion_tokens": 1,
                "cost_usd": 0.05,
                "turn": 0,
            },
        ],
    )
    tree = read_run(run_dir)
    by_id = {agent.agent_id: agent for agent in tree.phases[0].agents}
    assert by_id["V7"].kind == "lead"
    assert by_id["V7"].parent_id is None
    assert by_id["V7"].cost_usd == 0.2
    assert by_id["tree:Long_QT"].kind == "tree"
    assert by_id["tree:Long_QT"].parent_id == "V7"
    assert by_id["tree:Long_QT"].cost_usd == 0.05
