"""STA-478 same-class sweep (AC2): read-outside / replace-inside on every run store.

Each test starts the writers together from a barrier, many rounds, and asserts that every
row survives. The tools and store functions are the real ones.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from graph_building.diagnosis_concepts import load_ledger, record_concepts
from graph_building.run_state import TASKS_STORE, get_run_state, store_payload
from graph_building.skill_index import load_unlocked_tools, unlock_skill
from graph_building.tasks import add_task_row, get_task_tools
from graph_building.tools import get_memory_tools, load_memory_entries
from tests.graph_building.test_builder_commit_race import _seed, _tools

WRITERS = 12
ROUNDS = 8


def _together(count: int, work: Callable[[int], object], run_dir: Path) -> list[object]:
    get_run_state(run_dir)  # a run binds its state once at start; the tests do the same
    start = threading.Barrier(count)

    def run(index: int) -> object:
        start.wait()
        return work(index)

    with ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(run, range(count)))


def test_add_task_row_computes_from_the_committed_store(tmp_path: Path):
    for round_no in range(ROUNDS):
        _together(WRITERS, lambda n: add_task_row(tmp_path, f"round {round_no} task {n}"), tmp_path)
    tasks = store_payload(tmp_path, TASKS_STORE)["tasks"]
    assert len(tasks) == WRITERS * ROUNDS
    assert len({row["id"] for row in tasks}) == len(tasks)


def test_add_task_tool_and_update_task_tool_keep_every_row(tmp_path: Path):
    tools = {item.name: item for item in get_task_tools(tmp_path)}
    _together(WRITERS, lambda n: tools["add_task"].invoke({"title": f"task {n}"}), tmp_path)
    _together(
        WRITERS,
        lambda n: tools["update_task"].invoke({"task_id": f"t{n + 1}", "status": "done"}),
        tmp_path,
    )
    tasks = store_payload(tmp_path, TASKS_STORE)["tasks"]
    assert len(tasks) == WRITERS
    assert {row["status"] for row in tasks} == {"done"}


def test_propose_tree_with_two_deferred_items_keeps_both_tasks(tmp_path: Path):
    ids = _seed(tmp_path, 2)
    _graph, tools = _tools(tmp_path)
    result = tools["propose_tree"].invoke(
        {
            "nodes": [
                {
                    "action": "add",
                    "type": "Diagnosis",
                    "node_id": name,
                    "Name": f"{name.title()} Pattern",
                    "description": "A criterion from the section.",
                    "thoughts": "The worker finding states this criterion.",
                    "findings": [fid],
                    "deferred": f"check {name} later",
                }
                for name, fid in (("alpha_pattern", ids[0]), ("beta_pattern", ids[1]))
            ]
        }
    )
    assert result.startswith("Wrote 2 nodes"), result
    titles = [row["title"] for row in store_payload(tmp_path, TASKS_STORE)["tasks"]]
    assert sorted(titles) == ["alpha_pattern: check alpha_pattern later", "beta_pattern: check beta_pattern later"]


def test_parallel_skill_unlocks_keep_every_skill(tmp_path: Path):
    names = [f"skill_{n}" for n in range(WRITERS)]
    catalog = {name: {"tools": [f"tool_{name}"]} for name in names}
    _together(WRITERS, lambda n: unlock_skill(tmp_path, names[n], catalog), tmp_path)
    state = load_unlocked_tools(tmp_path)
    assert sorted(state["skills"]) == sorted(names)
    assert sorted(state["tools"]) == sorted(f"tool_{name}" for name in names)


def test_parallel_memory_notes_keep_every_note(tmp_path: Path):
    memory_file = tmp_path / "memory.json"
    tools = {item.name: item for item in get_memory_tools(tmp_path, include_read=False)}
    _together(WRITERS, lambda n: tools["write_memory"].invoke({"note": f"note {n}"}), tmp_path)
    assert sorted(row["note"] for row in load_memory_entries(memory_file)) == sorted(
        f"note {n}" for n in range(WRITERS)
    )


def test_parallel_concepts_keep_every_concept(tmp_path: Path):
    from graph_building.run_state import DIAGNOSIS_CONCEPTS_STORE, replace_store
    from graph_building.diagnosis_concepts import empty_ledger

    replace_store(tmp_path, DIAGNOSIS_CONCEPTS_STORE, empty_ledger())
    _together(
        WRITERS,
        lambda n: record_concepts(
            tmp_path,
            [{"label": f"concept_{n}", "name": f"Concept {n}", "source_ids": [f"book/v9/{n}"], "claim": "A claim."}],
        ),
        tmp_path,
    )
    labels = sorted(item["label"] for item in load_ledger(tmp_path)["concepts"])
    assert labels == sorted(f"concept_{n}" for n in range(WRITERS))
