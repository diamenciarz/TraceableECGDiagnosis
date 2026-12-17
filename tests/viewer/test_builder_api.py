import asyncio
import json
import threading
import time

import anyio
import httpx
from tests.helpers.step_fixtures import builder_lead_rows, write_builder_cost_rows, write_builder_lead_rows
from fastapi.testclient import TestClient

from app.main import app
from graph_building.continuation import write_continuation, write_progress
from graph_building.GraphBuilder import GraphBuilder
from graph_building.paths import RUN_DIR
from graph_building.run_state import (
    PENDING_TREE_STORE,
    RULES_STORE,
    RunState,
    discard_run_state,
    persist_run,
    replace_store,
)
from tests.graph_building.span_factory import quotes
client = TestClient(app)

S1 = "ECG_Emergency_Decision_Making/V1/1"


def _persist_graph(run_dir, gb=None) -> None:
    gb = gb or GraphBuilder()
    run_dir.mkdir(parents=True, exist_ok=True)
    state = RunState.load(run_dir)
    state.attach_graph(gb)
    persist_run(run_dir)
    discard_run_state(run_dir)


def test_builder_graph_stats_includes_execution_log():
    run_dir = RUN_DIR / "_test_builder_log"
    run_dir.mkdir(parents=True, exist_ok=True)
    gb = GraphBuilder()
    _persist_graph(run_dir, gb)
    write_builder_lead_rows(run_dir, [{
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 0,
            "title": "Called get_section",
            "name": "get_section",
        }])
    try:
        response = client.get("/api/builder/graph-stats", params={"path": "_test_builder_log/Graph.graphml"})
        assert response.status_code == 200
        data = response.json()
        assert "events" not in data
        assert data["history"]["checkpoints"] == [
            {
                "index": 0,
                "name": "Current",
                "turn_count": 1,
                "tools": {"get_section": [0]},
            },
        ]
        window = client.get(
            "/api/builder/history",
            params={
                "path": "_test_builder_log/Graph.graphml",
                "checkpoint": 0,
                "from_turn": 0,
                "to_turn": 100,
            },
        )
        assert window.status_code == 200
        turns = window.json()["turns"]
        assert turns[0]["turn"] == 0
        assert turns[0]["items"][0]["title"] == "Called get_section"
    finally:
        _remove_run_dir(run_dir)


def test_builder_turn_context_shows_recorded_offload_request():
    run_dir = RUN_DIR / "_test_turn_context"
    run_dir.mkdir(parents=True, exist_ok=True)
    gb = GraphBuilder()
    _persist_graph(run_dir, gb)
    log = [
        {"kind": "thought", "checkpoint_index": 0, "turn": 0, "body": "I'll read RCA."},
        {
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 0,
            "name": "get_section",
            "body": {"source_id": "Book/V1/0"},
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 0,
            "turn": 0,
            "name": "get_section",
            "body": "source=Book/V1/0\nlong section body",
        },
        {"kind": "thought", "checkpoint_index": 0, "turn": 1, "body": "Drop it."},
        {
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 1,
            "name": "offload_context",
            "body": {"indexes": [2]},
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 0,
            "turn": 1,
            "name": "offload_context",
            "body": "Offloaded 1 items: [2].",
        },
        {"kind": "thought", "checkpoint_index": 0, "turn": 2, "body": "Next."},
    ]
    write_builder_cost_rows(run_dir, [{
            "checkpoint_index": 0,
            "turn": 2,
            "prompt_tokens": 4000,
            "context_length": 8000,
        }])
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from graph_building.context_requests import record_request

    record_request(
        run_dir,
        checkpoint=0,
        turn=2,
        seen=set(),
        messages=[
            HumanMessage(content="task", id="builder-task"),
            AIMessage(content="I'll read RCA.", tool_calls=[{"name": "get_section", "args": {}, "id": "c1"}]),
            ToolMessage(content="[#2 offloaded get_section 33 chars]", name="get_section", tool_call_id="c1"),
        ],
    )
    log[1]["call_id"] = log[2]["call_id"] = "c1"
    write_builder_lead_rows(run_dir, log)
    try:
        missing = client.get("/api/builder/turn-context", params={"path": ""})
        assert missing.status_code == 400
        response = client.get(
            "/api/builder/turn-context",
            params={"path": "_test_turn_context/Graph.graphml", "checkpoint": 0, "turn": 2},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["turn"] == 2
        assert data["prompt_tokens"] == 4000
        assert data["fill"] == 0.5
        assert data["request_recorded"] is True
        stub = next(item for item in data["items"] if item["tool_name"] == "get_section")
        assert stub["offloaded"] is True
        assert "long section body" not in stub["text"]
    finally:
        _remove_run_dir(run_dir)


def _plant_legacy_playbook_in_manifest(run_dir, bullets: list[dict]) -> None:
    from graph_building.run_state import (
        PLAYBOOK_STORE,
        Persister,
        _sha256,
        dumps_json,
        write_bytes_atomic,
    )

    payload = {"schema_version": 1, "bullets": bullets}
    data = dumps_json(payload)
    persister = Persister(run_dir)
    listed = persister.list_manifest_paths()
    assert listed, "manifest required to plant legacy playbook"
    version, _path = listed[0]
    manifest_path = persister.state_dir / f"manifest.v{version:06d}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = f"playbook.v{version:06d}.json"
    write_bytes_atomic(persister.state_dir / relative, data)
    files = manifest.get("files")
    if not isinstance(files, dict):
        files = {}
        manifest["files"] = files
    files[PLAYBOOK_STORE] = {
        "path": relative,
        "sha256": _sha256(data),
        "bytes": len(data),
    }
    write_bytes_atomic(manifest_path, dumps_json(manifest))


def _remove_run_dir(run_dir) -> None:  # noqa: D401
    if not run_dir.exists():
        return
    for child in sorted(run_dir.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    run_dir.rmdir()


def test_builder_memory_returns_rules_and_ignores_legacy_playbook_store():
    run_dir = RUN_DIR / "_test_builder_memory"
    run_dir.mkdir(parents=True, exist_ok=True)
    _persist_graph(run_dir)
    replace_store(
        run_dir,
        RULES_STORE,
        {
            "schema_version": 1,
            "rules": [
                {
                    "id": "st_elevation_thresholds",
                    "statement": "Link every ST-elevation diagnosis to the shared criterion.",
                    "scope": "corpus",
                    "applies_to": ["STEMI", "Diagnosis"],
                    "source_ids": ["Fourth_Definition_of_MI_2018"],
                    "status": "applied",
                    "quote": {
                        "text": "new ST elevation at the J point",
                        "source_id": "Fourth_Definition_of_MI_2018/V1/2",
                    },
                },
                {
                    "id": "contiguous_leads",
                    "statement": "Count elevation only in contiguous leads.",
                    "scope": "source",
                    "applies_to": ["ECG"],
                    "source_ids": ["AHA_Ischemia_Infarction_2009_PartVI"],
                    "status": "proposed",
                    "quote": [
                        {
                            "text": "two contiguous leads",
                            "source_id": "AHA_Ischemia_Infarction_2009_PartVI/V1/4",
                        },
                        {
                            "text": "J point",
                            "source_id": "AHA_Ischemia_Infarction_2009_PartVI/V1/5",
                        },
                    ],
                },
            ],
        },
    )
    persist_run(run_dir)
    _plant_legacy_playbook_in_manifest(
        run_dir,
        [{
            "id": "b1",
            "section": "strategy",
            "text": "Check the quote span before writing the node.",
            "helpful": 2,
            "harmful": 1,
            "created_run": "_test_builder_memory",
            "updated_run": "_test_builder_memory",
        }],
    )
    replace_store(run_dir, RULES_STORE, {"schema_version": 1, "rules": []})
    persist_run(run_dir, label="0001_dx")
    _plant_legacy_playbook_in_manifest(
        run_dir,
        [{
            "id": "b1",
            "section": "pitfall",
            "text": "Snapshot bullet from the checkpoint.",
            "helpful": 0,
            "harmful": 0,
            "created_run": "_test_builder_memory",
            "updated_run": "_test_builder_memory",
        }],
    )
    replace_store(
        run_dir,
        RULES_STORE,
        {
            "schema_version": 1,
            "rules": [
                {
                    "id": "st_elevation_thresholds",
                    "statement": "Link every ST-elevation diagnosis to the shared criterion.",
                    "scope": "corpus",
                    "applies_to": ["STEMI", "Diagnosis"],
                    "source_ids": ["Fourth_Definition_of_MI_2018"],
                    "status": "applied",
                    "quote": {
                        "text": "new ST elevation at the J point",
                        "source_id": "Fourth_Definition_of_MI_2018/V1/2",
                    },
                },
                {
                    "id": "contiguous_leads",
                    "statement": "Count elevation only in contiguous leads.",
                    "scope": "source",
                    "applies_to": ["ECG"],
                    "source_ids": ["AHA_Ischemia_Infarction_2009_PartVI"],
                    "status": "proposed",
                    "quote": [
                        {
                            "text": "two contiguous leads",
                            "source_id": "AHA_Ischemia_Infarction_2009_PartVI/V1/4",
                        },
                        {
                            "text": "J point",
                            "source_id": "AHA_Ischemia_Infarction_2009_PartVI/V1/5",
                        },
                    ],
                },
            ],
        },
    )
    persist_run(run_dir)
    try:
        response = client.get(
            "/api/builder/memory",
            params={"path": "_test_builder_memory/Graph.graphml"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "playbook" not in data
        assert data["global_rules"]["rules"] == [
            {
                "id": "st_elevation_thresholds",
                "statement": "Link every ST-elevation diagnosis to the shared criterion.",
                "scope": "corpus",
                "applies_to": ["STEMI", "Diagnosis"],
                "source_ids": ["Fourth_Definition_of_MI_2018"],
                "status": "applied",
                "quotes": [{
                    "text": "new ST elevation at the J point",
                    "source_id": "Fourth_Definition_of_MI_2018/V1/2",
                }],
            },
            {
                "id": "contiguous_leads",
                "statement": "Count elevation only in contiguous leads.",
                "scope": "source",
                "applies_to": ["ECG"],
                "source_ids": ["AHA_Ischemia_Infarction_2009_PartVI"],
                "status": "proposed",
                "quotes": [
                    {
                        "text": "two contiguous leads",
                        "source_id": "AHA_Ischemia_Infarction_2009_PartVI/V1/4",
                    },
                    {
                        "text": "J point",
                        "source_id": "AHA_Ischemia_Infarction_2009_PartVI/V1/5",
                    },
                ],
            },
        ]
        snapshot = client.get(
            "/api/builder/memory",
            params={"path": "_test_builder_memory/checkpoints/0001_dx/Graph.graphml"},
        )
        assert snapshot.status_code == 200
        assert "playbook" not in snapshot.json()
        assert snapshot.json()["global_rules"]["rules"] == []
        assert data["draft"] == {"nodes": [], "problems": [], "status": ""}
        assert snapshot.json()["draft"] == {"nodes": [], "problems": [], "status": ""}
    finally:
        discard_run_state(run_dir)
        _remove_run_dir(run_dir)


def test_builder_memory_missing_files_are_empty_lists():
    run_dir = RUN_DIR / "_test_builder_memory_empty"
    run_dir.mkdir(parents=True, exist_ok=True)
    _persist_graph(run_dir)
    try:
        response = client.get(
            "/api/builder/memory",
            params={"path": "_test_builder_memory_empty/Graph.graphml"},
        )
        assert response.status_code == 200
        assert response.json() == {
            "global_rules": {"rules": []},
            "draft": {"nodes": [], "problems": [], "status": ""},
        }
    finally:
        _remove_run_dir(run_dir)


def test_builder_memory_returns_the_lead_draft():
    run_dir = RUN_DIR / "_test_builder_draft"
    run_dir.mkdir(parents=True, exist_ok=True)
    _persist_graph(run_dir)
    replace_store(
        run_dir,
        PENDING_TREE_STORE,
        {
            "schema_version": 3,
            "draft": {
                "inferior_st": {
                    "node_id": "inferior_st",
                    "action": "add",
                    "type": "ECG",
                    "Name": "Inferior ST",
                    "findings": ["worker-001/f1"],
                }
            },
            "problems": ["nodes[0].datatype is missing"],
        },
    )
    persist_run(run_dir)
    discard_run_state(run_dir)
    try:
        response = client.get(
            "/api/builder/memory",
            params={"path": "_test_builder_draft/Graph.graphml"},
        )
        assert response.status_code == 200
        draft = response.json()["draft"]
        assert draft["status"] == "Draft: 1 node, 1 problem, 1 not on the graph."
        assert draft["problems"] == ["nodes[0].datatype is missing"]
        assert draft["nodes"] == [{
            "node_id": "inferior_st",
            "action": "add",
            "type": "ECG",
            "Name": "Inferior ST",
            "on_graph": False,
            "findings": ["worker-001/f1"],
        }]
    finally:
        _remove_run_dir(run_dir)


def test_builder_memory_rejects_path_outside_runs_root():
    escaped = client.get("/api/builder/memory", params={"path": "../outside"})
    turn = client.get("/api/builder/turn-context", params={"path": "../outside"})
    assert escaped.status_code == 400
    assert escaped.json()["detail"] == "Path escapes runs root"
    assert turn.status_code == escaped.status_code
    assert turn.json()["detail"] == escaped.json()["detail"]


def test_builder_graph_stats_empty_reports_builtin_ecg():
    response = client.get("/api/builder/graph-stats", params={"path": "empty"})
    assert response.status_code == 200
    data = response.json()
    assert data["loaded"] == "empty"
    assert data["ecg_builtin"] > 0
    assert data["node_types"].get("ECG", 0) == data["ecg_builtin"]
    assert data["selected_sources"] == []


def test_builder_graph_stats_includes_selected_source_versions():
    run_dir = RUN_DIR / "_test_builder_sources"
    run_dir.mkdir(parents=True, exist_ok=True)
    gb = GraphBuilder()
    _persist_graph(run_dir, gb)
    (run_dir / "source_selection.json").write_text(
        json.dumps({
            "files": [
                {"name": "ECG_Emergency_Decision_Making", "version": "V1", "sections": [0]},
                {"name": "Second_Book", "version": "V2", "sections": [0]},
            ],
        }),
        encoding="utf-8",
    )
    try:
        response = client.get(
            "/api/builder/graph-stats",
            params={"path": "_test_builder_sources/Graph.graphml"},
        )
        assert response.status_code == 200
        assert response.json()["selected_sources"] == [
            {"name": "ECG_Emergency_Decision_Making", "version": "V1"},
            {"name": "Second_Book", "version": "V2"},
        ]
    finally:
        discard_run_state(run_dir)
        _remove_run_dir(run_dir)


def test_builder_graph_stats_reads_source_selection_from_parent_run():
    run_dir = RUN_DIR / "_test_builder_ckpt_sources"
    run_dir.mkdir(parents=True, exist_ok=True)
    gb = GraphBuilder()
    _persist_graph(run_dir, gb)
    persist_run(run_dir, label="0001_dx_rca")
    (run_dir / "source_selection.json").write_text(
        json.dumps({"files": [{"name": "ECG_Emergency_Decision_Making", "version": "V1", "sections": [0]}]}),
        encoding="utf-8",
    )
    try:
        response = client.get(
            "/api/builder/graph-stats",
            params={"path": "_test_builder_ckpt_sources/checkpoints/0001_dx_rca/Graph.graphml"},
        )
        assert response.status_code == 200
        assert response.json()["selected_sources"] == [
            {"name": "ECG_Emergency_Decision_Making", "version": "V1"},
        ]
    finally:
        discard_run_state(run_dir)
        _remove_run_dir(run_dir)


def test_builder_agents_list_v2_and_v3():
    response = client.get("/api/builder/agents")
    assert response.status_code == 200
    data = response.json()
    names = [row["name"] for row in data["agents"]]
    assert names == ["V2", "V3", "V4", "V5", "V7", "V8"]
    assert "V2" in data["description"]
    assert "run V4" in data["description"]
    assert "run V1" not in data["description"]
    v2 = data["agents"][0]
    assert "one agent" in v2["readme"].lower() or "diagnosis" in v2["readme"].lower()
    v2_prompts = {item["id"] for item in v2["prompts"]}
    v2_skills = {item["id"] for item in v2["skills"]}
    assert "main_agent" in v2_prompts
    assert "pipeline" in v2_skills
    assert "audit_quality" in v2_skills
    assert "orchestrator_prompt" not in v2_prompts
    assert [role["id"] for role in v2["tools"]] == ["lead"]
    v2_groups = {group["id"]: [row["id"] for row in group["tools"]] for group in v2["tools"][0]["groups"]}
    assert "get_sections" in v2_groups["literature"]
    assert "get_section" not in v2_groups["literature"]
    assert "describe_ecg_features" in v2_groups["graph_inspect"]
    assert "offload_context" in v2_groups["context"]
    assert "read_memory" in v2_groups["memory"]
    assert "team" not in v2_groups
    v3 = data["agents"][1]
    assert [role["id"] for role in v3["tools"]] == ["lead"]
    v3_groups = {group["id"]: [row["id"] for row in group["tools"]] for group in v3["tools"][0]["groups"]}
    assert v3_groups["memory"] == ["write_memory", "delete_memory"]
    v5 = next(row for row in data["agents"] if row["name"] == "V5")
    assert [role["id"] for role in v5["tools"]] == ["lead", "worker", "judge"]
    v7 = next(row for row in data["agents"] if row["name"] == "V7")
    assert [role["id"] for role in v7["tools"]] == ["lead", "worker", "judge"]
    assert "read_memory" not in v3_groups["memory"]
    assert "get_memory_categories" not in v3_groups["memory"]


def test_builder_compare_returns_repeatability_keys(tmp_path, monkeypatch):
    run_a = RUN_DIR / "_test_builder_a"
    run_b = RUN_DIR / "_test_builder_b"
    run_a.mkdir(parents=True, exist_ok=True)
    run_b.mkdir(parents=True, exist_ok=True)
    left = GraphBuilder()
    left.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(left, {S1: "STEMI"}), Name="STEMI")
    _persist_graph(run_a, left)
    right = GraphBuilder()
    right.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(right, {S1: "STEMI"}), Name="STEMI")
    _persist_graph(run_b, right)
    try:
        response = client.post(
            "/api/builder/compare",
            json={"path_a": "_test_builder_a/Graph.graphml", "path_b": "_test_builder_b/Graph.graphml"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "diagnoses" in data
        assert "rules" in data
        assert "symptoms" in data
        assert "qualifiers" in data
        summary = data["summary"]
        for key in (
            "diagnosis_overlap",
            "rule_agreement",
            "threshold_agreement",
            "citation_overlap",
            "patient_agreement",
        ):
            assert key in summary
            assert "explanation" in summary[key]
        assert summary["patient_agreement"]["value"] is None
        assert summary["diagnosis_overlap"]["value"] == 1.0
        assert "source_coverage" in data
    finally:
        for folder in (run_a, run_b):
            discard_run_state(folder)
            _remove_run_dir(folder)


def test_builder_runs_include_parent_and_builder(tmp_path, monkeypatch):
    from app import builder_service

    parent = tmp_path / "parent_run"
    child = tmp_path / "child_run"
    parent.mkdir()
    child.mkdir()
    _persist_graph(parent)
    _persist_graph(child)
    write_continuation(parent, status="completed", agent_name="V2")
    write_continuation(child, status="completed", agent_name="V4")
    continuation = json.loads((child / "continuation.json").read_text(encoding="utf-8"))
    continuation["inherited_from"] = "parent_run"
    (child / "continuation.json").write_text(json.dumps(continuation), encoding="utf-8")
    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    response = client.get("/api/builder/runs")
    assert response.status_code == 200
    rows = {item["id"]: item for item in response.json()["runs"]}
    assert rows["parent_run"]["parent"] is None
    assert rows["parent_run"]["builder"] == "V2"
    assert rows["parent_run"]["agent_name"] == "V2"
    assert rows["child_run"]["parent"] == "parent_run"
    assert rows["child_run"]["builder"] == "V4"


def test_builder_start_writes_source_selection(tmp_path, monkeypatch):
    from app import builder_service

    class FakeProc:
        pid = 4242
        returncode = 0

        def poll(self):
            return None

        def wait(self):
            return 0

    captured: dict = {}

    def fake_submit(job):
        captured["job"] = job
        return FakeProc()

    def fail_popen(*args, **kwargs):
        raise AssertionError(f"start_builder_run must not Popen: {args}")

    monkeypatch.setattr("app.builder_service._submit_builder_job", fake_submit)
    monkeypatch.setattr("app.builder_service.subprocess.Popen", fail_popen)
    monkeypatch.setattr(
        "app.builder_service.generate_run_name",
        lambda: type("P", (), {"name": "_test_src_sel"})(),
    )
    monkeypatch.setattr("app.builder_service.RUNS_DIR", tmp_path)
    try:
        response = client.post(
            "/api/builder/runs",
            json={
                "agent": "V2",
                "graph_path": "empty",
                "sources": [{"name": "BookA", "version": "V2", "sections": [0, 1]}],
                "user_prompt": "Prefer BookA over inherited nodes.",
                "source_notes": {"BookA": {"V1": "old edition", "V2": "later edition"}},
            },
        )
        assert response.status_code == 200
        assert response.json()["id"] == "_test_src_sel"
        selection = tmp_path / "_test_src_sel" / "source_selection.json"
        assert json.loads(selection.read_text(encoding="utf-8")) == {
            "files": [{"name": "BookA", "version": "V2", "sections": [0, 1], "note": "later edition"}],
        }
        prompt = tmp_path / "_test_src_sel" / "operator_prompt.md"
        assert "Prefer BookA over inherited nodes." in prompt.read_text(encoding="utf-8")
        assert captured["job"]["op"] == "run"
        assert captured["job"]["agent"] == "V2"
        assert captured["job"]["source_selection"] == str(selection)
        assert "ecgpipeline" not in json.dumps(captured["job"])
        assert not (tmp_path / "_test_src_sel" / "execution_log.jsonl").exists()
        assert not (tmp_path / "_test_src_sel" / "cost.jsonl").exists()
        assert "Agent process started" not in json.dumps(builder_lead_rows(tmp_path / "_test_src_sel"))
        assert captured["job"]["user_prompt"] == "Prefer BookA over inherited nodes."
        from graph_building.run_state import state_dir

        assert any(state_dir(tmp_path / "_test_src_sel").glob("manifest.v*.json"))
        stats = client.get(
            "/api/builder/graph-stats",
            params={"path": "_test_src_sel/Graph.graphml"},
        )
        assert stats.status_code == 200
        assert stats.json()["ecg_builtin"] > 0
        status = client.get("/api/builder/runs/_test_src_sel")
        assert status.status_code == 200
        assert status.json()["has_graph"] is True
    finally:
        builder_service._RUNS.pop("_test_src_sel", None)


def test_builder_fork_does_not_start_and_drops_messages(tmp_path, monkeypatch):
    from app import builder_service
    from graph_building.thread_state import save_messages
    from langchain_core.messages import HumanMessage

    parent = tmp_path / "_test_parent_fork"
    parent.mkdir(parents=True, exist_ok=True)
    _persist_graph(parent)
    save_messages(parent, [HumanMessage(content="old thread")])
    write_continuation(parent, status="stopped", agent_name="V2")

    submitted: dict = {}

    def fake_submit(job):
        submitted["job"] = job
        raise AssertionError("fork must not start the agent")

    monkeypatch.setattr("app.builder_service._submit_builder_job", fake_submit)
    monkeypatch.setattr("app.builder_service.RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        "app.builder_service.generate_run_name",
        lambda: type("P", (), {"name": "_test_forked"})(),
    )
    try:
        response = client.post(
            "/api/builder/runs/fork",
            json={
                "agent": "V2",
                "graph_path": "_test_parent_fork/Graph.graphml",
                "user_prompt": "new fork prompt",
            },
        )
        assert response.status_code == 200
        assert response.json()["id"] == "_test_forked"
        assert response.json()["status"] == "forked"
        assert "job" not in submitted
        child = tmp_path / "_test_forked"
        from graph_building.run_state import state_dir

        assert state_dir(child).is_dir()
        assert not (child / "messages.json").is_file()
        assert (child / "operator_prompt.md").read_text(encoding="utf-8") == "new fork prompt\n"
    finally:
        discard_run_state(parent)
        _remove_run_dir(parent)
        child = tmp_path / "_test_forked"
        discard_run_state(child)
        _remove_run_dir(child)


def test_builder_start_on_forked_workspace_uses_current_operator_prompt(tmp_path, monkeypatch):
    from app import builder_service

    class FakeProc:
        pid = 4343
        returncode = 0

        def poll(self):
            return None

        def wait(self):
            return 0

    parent = tmp_path / "_test_parent_prompt"
    parent.mkdir(parents=True, exist_ok=True)
    _persist_graph(parent)
    (parent / "operator_prompt.md").write_text("old parent prompt\n", encoding="utf-8")
    (parent / "source_selection.json").write_text(
        json.dumps({"files": [{"name": "BookA", "version": "V1", "sections": [0], "note": "parent note"}]}),
        encoding="utf-8",
    )

    captured: dict = {}

    def fake_submit(job):
        captured["job"] = job
        return FakeProc()

    monkeypatch.setattr("app.builder_service._submit_builder_job", fake_submit)
    monkeypatch.setattr("app.builder_service.RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        "app.builder_service.generate_run_name",
        lambda: type("P", (), {"name": "_test_prompt_fork"})(),
    )
    try:
        forked = client.post(
            "/api/builder/runs/fork",
            json={
                "agent": "V2",
                "graph_path": "_test_parent_prompt",
                "sources": [{"name": "BookA", "version": "V2", "sections": [0, 1]}],
                "user_prompt": "new fork prompt",
                "source_notes": {"BookA": {"V2": "later edition"}},
            },
        )
        assert forked.status_code == 200
        child = tmp_path / "_test_prompt_fork"
        assert (child / "operator_prompt.md").read_text(encoding="utf-8") == "new fork prompt\n"
        assert json.loads((child / "source_selection.json").read_text(encoding="utf-8")) == {
            "files": [{"name": "BookA", "version": "V2", "sections": [0, 1], "note": "later edition"}],
        }
        started = client.post(
            "/api/builder/runs",
            json={
                "agent": "V2",
                "graph_path": "_test_prompt_fork/Graph.graphml",
                "sources": [{"name": "BookA", "version": "V2", "sections": [0, 1]}],
                "user_prompt": "new fork prompt",
            },
        )
        assert started.status_code == 200
        assert started.json()["id"] == "_test_prompt_fork"
        assert captured["job"]["run_name"] == "_test_prompt_fork"
        assert not captured["job"].get("resume_thread")
    finally:
        builder_service._RUNS.pop("_test_prompt_fork", None)
        discard_run_state(parent)
        _remove_run_dir(parent)
        child = tmp_path / "_test_prompt_fork"
        discard_run_state(child)
        _remove_run_dir(child)


def test_builder_fork_clears_empty_operator_prompt(tmp_path, monkeypatch):
    from app import builder_service

    parent = tmp_path / "_test_parent_clear_prompt"
    parent.mkdir(parents=True, exist_ok=True)
    _persist_graph(parent)
    (parent / "operator_prompt.md").write_text("old parent prompt\n", encoding="utf-8")

    monkeypatch.setattr("app.builder_service.RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        "app.builder_service.generate_run_name",
        lambda: type("P", (), {"name": "_test_prompt_clear"})(),
    )
    try:
        response = client.post(
            "/api/builder/runs/fork",
            json={
                "agent": "V2",
                "graph_path": "_test_parent_clear_prompt",
                "sources": [{"name": "BookA", "version": "V2", "sections": [0, 1]}],
            },
        )
        assert response.status_code == 200
        assert not (tmp_path / "_test_prompt_clear" / "operator_prompt.md").is_file()
    finally:
        discard_run_state(parent)
        _remove_run_dir(parent)
        child = tmp_path / "_test_prompt_clear"
        discard_run_state(child)
        _remove_run_dir(child)


def test_builder_continue_same_folder_resumes_thread(tmp_path, monkeypatch):
    from app import builder_service
    from graph_building.thread_state import save_messages
    from langchain_core.messages import HumanMessage

    class FakeProc:
        pid = 5001
        returncode = 0

        def poll(self):
            return None

        def wait(self):
            return 0

    run_dir = tmp_path / "run_stopped"
    run_dir.mkdir()
    _persist_graph(run_dir)
    save_messages(run_dir, [HumanMessage(content="keep going")])
    write_continuation(run_dir, status="stopped", agent_name="V2")
    captured: dict = {}

    def fake_submit(job):
        captured["job"] = job
        return FakeProc()

    monkeypatch.setattr("app.builder_service._submit_builder_job", fake_submit)
    monkeypatch.setattr("app.builder_service.RUNS_DIR", tmp_path)
    try:
        response = client.post("/api/builder/runs/run_stopped/continue", json={"agent": "V2"})
        assert response.status_code == 200
        assert response.json()["id"] == "run_stopped"
        assert captured["job"]["run_name"] == "run_stopped"
        assert captured["job"]["resume_thread"] is True
    finally:
        builder_service._RUNS.pop("run_stopped", None)


def test_builder_start_on_finished_run_requires_fork(tmp_path, monkeypatch):
    from app import builder_service

    parent = tmp_path / "_test_finished_run"
    parent.mkdir(parents=True, exist_ok=True)
    _persist_graph(parent)
    write_continuation(parent, status="completed", agent_name="V2")
    monkeypatch.setattr("app.builder_service.RUNS_DIR", tmp_path)
    try:
        response = client.post(
            "/api/builder/runs",
            json={"agent": "V2", "graph_path": "_test_finished_run/Graph.graphml"},
        )
        assert response.status_code == 409
    finally:
        discard_run_state(parent)
        _remove_run_dir(parent)


def test_builder_immediate_stop_does_not_kill_worker(tmp_path, monkeypatch):
    from app import builder_service

    run_dir = tmp_path / "run_kill_worker"
    run_dir.mkdir()
    write_continuation(run_dir, status="running", agent_name="V2")
    killed: dict = {}

    def fake_kill():
        killed["yes"] = True

    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(builder_service, "_kill_builder_worker", fake_kill)
    monkeypatch.setattr(builder_service, "_WORKER_WANTED", False)
    monkeypatch.setattr(builder_service, "IMMEDIATE_STOP_TIMEOUT_S", 3600)
    builder_service._RUNS["run_kill_worker"] = {
        "id": "run_kill_worker",
        "status": "running",
        "job_active": True,
        "process": None,
    }
    try:
        response = client.post("/api/builder/runs/run_kill_worker/stop", json={"mode": "immediate"})
        assert response.status_code == 200
        assert response.json()["stop_mode"] == "immediate"
        assert killed.get("yes") is not True
        assert (run_dir / "stop.json").is_file()
    finally:
        builder_service._RUNS.pop("run_kill_worker", None)


def test_builder_run_status_reclaims_orphaned_running_run(tmp_path, monkeypatch):
    from app import builder_service

    run_dir = tmp_path / "run_orphan"
    run_dir.mkdir(parents=True)
    _persist_graph(run_dir)
    write_progress(run_dir, 80, "after checkpoint")
    write_continuation(
        run_dir,
        status="running",
        agent_name="V11",
        extra={"last_checkpoint": "0001_dx"},
    )
    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    try:
        response = client.get("/api/builder/runs/run_orphan")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "stopped"
        assert data["continuation"]["extra"]["last_checkpoint"] == "0001_dx"
        listed = client.get("/api/builder/runs")
        assert listed.status_code == 200
        row = next(item for item in listed.json()["runs"] if item["id"] == "run_orphan")
        assert row["status"] == "stopped"
        assert row["continuable"] is True
        abandoned = client.post("/api/builder/runs/run_orphan/abandon")
        assert abandoned.status_code == 200
        assert abandoned.json()["status"] == "stopped"
    finally:
        builder_service._RUNS.pop("run_orphan", None)
        discard_run_state(run_dir)
        _remove_run_dir(run_dir)


def test_abandon_does_not_rewrite_a_completed_run(tmp_path, monkeypatch):
    from app import builder_service

    run_dir = tmp_path / "run_ok"
    run_dir.mkdir()
    _persist_graph(run_dir)
    write_continuation(run_dir, status="completed", agent_name="V11")
    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    try:
        response = client.post("/api/builder/runs/run_ok/abandon")
        assert response.status_code == 200
        assert response.json()["status"] == "completed"
        assert '"status": "completed"' in (run_dir / "continuation.json").read_text(encoding="utf-8")
    finally:
        builder_service._RUNS.pop("run_ok", None)


def test_builder_polls_survive_truncated_graphml():
    run_dir = RUN_DIR / "_test_truncated_graph"
    run_dir.mkdir(parents=True, exist_ok=True)
    _persist_graph(run_dir)
    (run_dir / "source_catalog.json").write_text(json.dumps({"files": []}), encoding="utf-8")
    try:
        status = client.get("/api/builder/runs/_test_truncated_graph")
        assert status.status_code == 200
        assert status.json()["has_graph"] is True
        assert status.json()["section_visits"] == []
        stats = client.get(
            "/api/builder/graph-stats",
            params={"path": "_test_truncated_graph/Graph.graphml"},
        )
        assert stats.status_code == 200
        assert stats.json()["loaded"] == "_test_truncated_graph/Graph.graphml"
    finally:
        _remove_run_dir(run_dir)


def test_builder_run_status_reads_progress(tmp_path, monkeypatch):
    run_dir = RUN_DIR / "_test_builder_status"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_progress(run_dir, 12, "started")
    write_continuation(run_dir, status="running", agent_name="V9")
    write_builder_lead_rows(run_dir, [{
            "kind": "thought",
            "checkpoint_index": 0,
            "turn": 0,
            "title": "Thought",
            "body": "Run started",
        }])
    try:
        response = client.get("/api/builder/runs/_test_builder_status")
        assert response.status_code == 200
        data = response.json()
        assert data["progress"]["percent"] == 12
        assert "events" not in data
        assert data["history"]["checkpoints"][0]["name"] == "Current"
        assert data["has_graph"] is False
        assert data["artifacts"]["graph"] == "Graph.graphml"
    finally:
        _remove_run_dir(run_dir)


def test_builder_history_uses_run_log_for_checkpoint_paths():
    run_dir = RUN_DIR / "_test_builder_ckpt_hist"
    gb = GraphBuilder()
    _persist_graph(run_dir, gb)
    persist_run(run_dir, label="0001_dx_rca")
    write_builder_lead_rows(
        run_dir,
        [
            {"kind": "thought", "checkpoint_index": 0, "turn": 0, "title": "Thought", "body": "before checkpoint"},
            {"kind": "checkpoint", "checkpoint_index": 0, "name": "dx_rca", "title": "dx_rca"},
            {"kind": "thought", "checkpoint_index": 1, "turn": 0, "title": "Thought", "body": "after checkpoint"},
        ],
    )
    try:
        run_stats = client.get(
            "/api/builder/graph-stats",
            params={"path": "_test_builder_ckpt_hist/Graph.graphml"},
        ).json()
        ckpt_stats = client.get(
            "/api/builder/graph-stats",
            params={"path": "_test_builder_ckpt_hist/checkpoints/0001_dx_rca/Graph.graphml"},
        ).json()
        assert run_stats["history"]["checkpoints"][-1]["name"] == "Current"
        assert ckpt_stats["history"] == run_stats["history"]
        window = client.get(
            "/api/builder/history",
            params={
                "path": "_test_builder_ckpt_hist/checkpoints/0001_dx_rca/Graph.graphml",
                "checkpoint": 1,
                "from_turn": 0,
                "to_turn": 100,
            },
        ).json()
        assert window["turns"][0]["items"][0]["body"] == "after checkpoint"
    finally:
        discard_run_state(run_dir)
        _remove_run_dir(run_dir)


def _lead_record(run_dir):
    from ecgpipeline.step_records import execution_log_path, standalone_work_dir

    return execution_log_path(standalone_work_dir(run_dir))


def test_read_new_log_lines_is_incremental_and_buffers_partial_line(tmp_path):
    from app.builder_service import _read_new_log_lines

    log_path = tmp_path / "record.jsonl"
    log_path.write_bytes(b'{"kind":"a"}\n{"kind":"par')
    lines, offset, leftover = _read_new_log_lines(log_path, 0, b"")
    assert lines == ['{"kind":"a"}']
    assert leftover == b'{"kind":"par'
    with log_path.open("ab") as handle:
        handle.write(b'tial"}\n{"kind":"c"}\n')
    more, offset, leftover = _read_new_log_lines(log_path, offset, leftover)
    assert more == ['{"kind":"partial"}', '{"kind":"c"}']
    assert leftover == b""
    none, offset, leftover = _read_new_log_lines(log_path, offset, leftover)
    assert none == []
    assert leftover == b""


async def _next_log_event(gen):
    while True:
        item = await gen.__anext__()
        if item.startswith("data: "):
            return item


def test_builder_run_events_emits_only_new_lines(tmp_path, monkeypatch):
    from app import builder_service

    run_id = "run_events_inc"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    log_path = _lead_record(run_dir)
    log_path.parent.mkdir(parents=True)
    log_path.write_text('{"kind":"a","checkpoint_index":0}\n', encoding="utf-8")
    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(builder_service, "BUILDER_EVENTS_POLL_S", 0)
    monkeypatch.setattr(
        builder_service,
        "builder_run_status",
        lambda _run_id: {"id": _run_id, "status": "running"},
    )
    builder_service._RUNS[run_id] = {"id": run_id, "status": "running"}

    async def collect():
        response = await builder_service.builder_run_events(run_id)
        gen = response.body_iterator
        first = await _next_log_event(gen)
        assert first == 'data: {"kind":"a","checkpoint_index":0}\n\n'
        with log_path.open("a", encoding="utf-8") as handle:
            # The lead's record also holds its model calls: they are not turn rows and are not events.
            handle.write('{"kind":"model_call","call_id":"x"}\n')
            handle.write('{"kind":"b","checkpoint_index":0}\n')
        second = await _next_log_event(gen)
        assert second == 'data: {"kind":"b","checkpoint_index":0}\n\n'
        builder_service._RUNS[run_id]["status"] = "completed"
        rest = [item async for item in gen]
        assert all(item.startswith("event: status") for item in rest)
        logs = [item for item in rest if item.startswith("data: ")]
        assert logs == []

    try:
        asyncio.run(collect())
    finally:
        builder_service._RUNS.pop(run_id, None)


def test_builder_run_events_does_not_block_stop(tmp_path, monkeypatch):
    from app import builder_service

    run_id = "run_events_nb"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    write_continuation(run_dir, status="running", agent_name="V2")
    log = _lead_record(run_dir)
    log.parent.mkdir(parents=True)
    log.write_text(("{" + "x" * 200 + "}\n") * 4000, encoding="utf-8")
    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(builder_service, "BUILDER_EVENTS_POLL_S", 0)
    entered = threading.Event()

    def slow_status(_run_id):
        entered.set()
        time.sleep(1.0)
        return {"id": _run_id, "status": "running"}

    def slow_read(log_path, offset, leftover):
        entered.set()
        time.sleep(1.0)
        return [], offset, leftover

    monkeypatch.setattr(builder_service, "builder_run_status", slow_status)
    monkeypatch.setattr(builder_service, "_read_new_log_lines", slow_read)
    builder_service._RUNS[run_id] = {
        "id": run_id,
        "status": "running",
        "job_active": True,
        "process": None,
    }
    try:
        async def scenario():
            response = await builder_service.builder_run_events(run_id)
            gen = response.body_iterator
            task = asyncio.create_task(gen.__anext__())
            assert await asyncio.to_thread(entered.wait, 1.0)
            started = time.perf_counter()
            result = await asyncio.to_thread(builder_service.stop_builder_run, run_id, "checkpoint")
            elapsed = time.perf_counter() - started
            assert result["status"] == "stopping"
            assert elapsed < 0.5
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, StopAsyncIteration):
                pass

        asyncio.run(scenario())
    finally:
        builder_service._RUNS.pop(run_id, None)


class _LiveProc:
    pid = 4242

    def poll(self):
        return None


def _write_heavy_run(run_dir):
    run_dir.mkdir()
    _persist_graph(run_dir)
    write_continuation(run_dir, status="running", agent_name="V2")
    line = json.dumps({
        "kind": "thought",
        "checkpoint_index": 0,
        "turn": 0,
        "title": "Working",
        "body": "x" * 120,
    })
    log = _lead_record(run_dir)
    log.parent.mkdir(parents=True)
    log.write_text((line + "\n") * 2500, encoding="utf-8")


def test_stop_http_not_starved_by_status_and_sse(tmp_path, monkeypatch):
    from app import builder_service

    run_id = "run_starve"
    run_dir = tmp_path / run_id
    _write_heavy_run(run_dir)
    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(builder_service, "BUILDER_EVENTS_POLL_S", 0)
    real_status = builder_service.builder_run_status

    def slow_status(chosen):
        time.sleep(0.7)
        return real_status(chosen)

    monkeypatch.setattr(builder_service, "builder_run_status", slow_status)
    builder_service._RUNS[run_id] = {
        "id": run_id,
        "status": "running",
        "job_active": True,
        "process": _LiveProc(),
        "stop_mode": None,
    }
    builder_service._STATUS_CACHE.clear()
    try:
        async def scenario():
            limiter = anyio.to_thread.current_default_thread_limiter()
            previous = limiter.total_tokens
            limiter.total_tokens = 2
            transport = httpx.ASGITransport(app=app)
            try:
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                    gets = [
                        asyncio.create_task(http.get(f"/api/builder/runs/{run_id}"))
                        for _ in range(2)
                    ]
                    sse = asyncio.create_task(http.get(f"/api/builder/runs/{run_id}/events"))
                    await asyncio.sleep(0.15)
                    started = time.perf_counter()
                    response = await asyncio.wait_for(
                        http.post(
                            f"/api/builder/runs/{run_id}/stop",
                            json={"mode": "checkpoint"},
                        ),
                        timeout=1.0,
                    )
                    elapsed = time.perf_counter() - started
                    assert response.status_code == 200, response.text
                    assert response.json()["status"] == "stopping"
                    assert elapsed < 1.0
                    sse.cancel()
                    for task in gets:
                        task.cancel()
                    await asyncio.gather(sse, *gets, return_exceptions=True)
            finally:
                limiter.total_tokens = previous

        asyncio.run(scenario())
    finally:
        builder_service._RUNS.pop(run_id, None)
        builder_service._STATUS_CACHE.clear()


def test_builder_run_status_caches_graph_and_history(tmp_path, monkeypatch):
    from app import builder_service
    from graph_building import graph_saving

    run_id = "run_cache"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _persist_graph(run_dir)
    write_builder_lead_rows(
        run_dir,
        [{"kind": "thought", "checkpoint_index": 0, "turn": 0, "title": "Thought", "body": "cached"}],
    )
    write_continuation(run_dir, status="running", agent_name="V2")
    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    loads = {"graph": 0, "log": 0}
    real_graph = graph_saving.load_graphml
    real_log = builder_service.read_execution_rows

    def counting_graph(path):
        loads["graph"] += 1
        return real_graph(path)

    def counting_log(path):
        loads["log"] += 1
        return real_log(path)

    monkeypatch.setattr(graph_saving, "load_graphml", counting_graph)
    monkeypatch.setattr(builder_service, "read_execution_rows", counting_log)
    builder_service._STATUS_CACHE.clear()
    try:
        first = builder_service.builder_run_status(run_id)
        second = builder_service.builder_run_status(run_id)
        assert first["history"] == second["history"]
        assert loads["graph"] == 1
        assert loads["log"] == 1
        write_builder_lead_rows(
            run_dir,
            [{"kind": "thought", "checkpoint_index": 0, "turn": 1, "title": "Thought", "body": "new"}],
        )
        third = builder_service.builder_run_status(run_id)
        assert third["history"]["checkpoints"][0]["turn_count"] >= 1
        assert loads["log"] == 2
        assert loads["graph"] == 1
    finally:
        builder_service._STATUS_CACHE.clear()


def test_immediate_stop_force_stops_after_timeout(tmp_path, monkeypatch):
    from app import builder_service

    run_id = "run_force"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    write_continuation(run_dir, status="running", agent_name="V2")
    proc = _LiveProc()
    forced = {}
    killed = {}

    def fake_force(process):
        forced["process"] = process

    def fake_kill():
        killed["yes"] = True

    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(builder_service, "_force_stop", fake_force)
    monkeypatch.setattr(builder_service, "_kill_builder_worker", fake_kill)
    monkeypatch.setattr(builder_service, "_WORKER_WANTED", False)
    monkeypatch.setattr(builder_service, "IMMEDIATE_STOP_TIMEOUT_S", 0.05)
    builder_service._RUNS[run_id] = {
        "id": run_id,
        "status": "running",
        "job_active": True,
        "process": proc,
        "stop_mode": None,
    }
    try:
        response = client.post(f"/api/builder/runs/{run_id}/stop", json={"mode": "immediate"})
        assert response.status_code == 200
        assert response.json()["stop_mode"] == "immediate"
        assert forced == {}
        deadline = time.time() + 2.0
        while time.time() < deadline and "process" not in forced:
            time.sleep(0.02)
        assert forced.get("process") is proc
        assert killed.get("yes") is True
    finally:
        builder_service._RUNS.pop(run_id, None)


def test_builder_book_returns_every_selected_section():
    run_dir = RUN_DIR / "_test_builder_selected_book"
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl = run_dir / "Demo" / "generated_documents" / "V1" / "book_documents.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text(
        json.dumps({
            "page_content": "first selected section",
            "metadata": {
                "index": 0,
                "title": "First",
                "heading_level": 1,
                "heading_path": "First",
                "source_id": "Demo/V1/0",
                "file_name": "Demo",
                "version": "V1",
            },
        })
        + "\n"
        + json.dumps({
            "page_content": "second selected section",
            "metadata": {
                "index": 1,
                "title": "Second",
                "heading_level": 1,
                "heading_path": "Second",
                "source_id": "Demo/V1/1",
                "file_name": "Demo",
                "version": "V1",
            },
        })
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "source_catalog.json").write_text(
        json.dumps({
            "documents_root": str(run_dir),
            "files": [{
                "name": "Demo",
                "latest_version": "V1",
                "jsonl_path": str(jsonl),
            }],
        }),
        encoding="utf-8",
    )
    (run_dir / "source_selection.json").write_text(
        json.dumps({"files": [{"name": "Demo", "version": "V1", "sections": [0, 1]}]}),
        encoding="utf-8",
    )
    try:
        response = client.get("/api/builder/book", params={"path": "_test_builder_selected_book"})
        assert response.status_code == 200
        data = response.json()
        assert data["scope"] == "selection"
        assert [row["file_name"] for row in data["documents"]] == ["Demo"]
        ids = [row["metadata"]["source_id"] for row in data["documents"][0]["sections"]]
        assert ids == ["Demo/V1/0", "Demo/V1/1"]
    finally:
        import shutil
        shutil.rmtree(run_dir, ignore_errors=True)
