"""STA-225: delete a knowledge base; overwrite-in-place stops runs; switching does not."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from symptom_detection.cache_input_versions import (
    INPUTS_CHANGED_REASON,
    bound_job,
    invalidate_kb,
    kb_id,
    record_job,
    reset_for_tests,
    still_current,
)
from app.cache_inputs import knowledge_base_deleted
from symptom_detection.delineation_cache import SignalDelineationCache, save_cache
from app.patient_assignment_cache import load_assignment_cache, save_assignment_cache
from app.reasoning_cache import (
    disk_path as reasoning_path,
    get_reasoning_cache,
    save_reasoning_cache,
)
from symptom_detection.rule_cache import get_rule_cache, kb_dir, save_rule_cache
from reasoning.paths import REPORT_MD_FILENAME, reasoning_run_dir


KB_A = "a.graphml"
KB_B = "b.graphml"
PATIENT = "demo"
SIGNAL = "uploaded:demo/rec"
STRATEGY = "NeurokitDwt"


@pytest.fixture(autouse=True)
def _reset_versions():
    reset_for_tests()
    yield
    reset_for_tests()


@pytest.fixture
def cache_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    from app import (
        context_tabs_cache,
        diagnosis_match_cache,
        patient_assignment_cache,
        reasoning_cache,
    )
    from symptom_detection import delineation_cache, rule_cache
    from reasoning import paths as reasoning_paths

    roots = {
        "assignment": tmp_path / "assignment",
        "rules": tmp_path / "rules",
        "reasoning": tmp_path / "reasoning",
        "runs": tmp_path / "reasoning_runs",
        "tabs": tmp_path / "context_tabs",
        "delineation": tmp_path / "delineation",
        "match": tmp_path / "match",
        "deleted": tmp_path / "deleted_kb_hashes.json",
    }
    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", roots["assignment"])
    monkeypatch.setattr(rule_cache, "CACHE_DIR", roots["rules"])
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", roots["reasoning"])
    monkeypatch.setattr(reasoning_paths, "REASONING_RUNS_ROOT", roots["runs"])
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", roots["runs"])
    monkeypatch.setattr(context_tabs_cache, "CACHE_DIR", roots["tabs"])
    monkeypatch.setattr(delineation_cache, "CACHE_DIR", roots["delineation"])
    monkeypatch.setattr(diagnosis_match_cache, "CACHE_DIR", roots["match"])
    monkeypatch.setattr("app.kb_identity.DELETED_HASHES_PATH", roots["deleted"])
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()
    yield roots
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()
    context_tabs_cache.clear_memory()


def _write_graph(graph_root: Path, relative: str) -> str:
    path = graph_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    node = relative.replace("/", "_").replace(".", "_")
    path.write_text(
        '<?xml version="1.0"?>\n'
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n'
        '  <key id="type" for="node" attr.name="type" attr.type="string"/>\n'
        '  <graph edgedefault="directed">\n'
        f'    <node id="{node}">\n'
        '      <data key="type">Patient</data>\n'
        '    </node>\n'
        "  </graph>\n"
        "</graphml>\n",
        encoding="utf-8",
    )
    return relative


def _seed_kb_results(graph_path: str, label: str) -> None:
    save_assignment_cache(
        graph_path,
        PATIENT,
        SIGNAL,
        [{"node_name": "age", "value": 70 if label == "A" else 40, "datatype": "number"}],
    )
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    save_cache(SIGNAL, STRATEGY, delin)
    entry = get_rule_cache(SIGNAL, graph_path, 3.0, delin, STRATEGY, patient_id=PATIENT)
    entry.store.store(0, {"satisfied_rules": [f"{label}_rule"], "visualization": []}, 0, 400, [100])
    save_rule_cache(SIGNAL, kb_dir(graph_path), entry)
    reasoning = get_reasoning_cache(SIGNAL, graph_path, 3.0, delin, STRATEGY, "V10")
    reasoning.log = {"report": [f"{label} report"]}
    save_reasoning_cache(SIGNAL, kb_dir(graph_path), reasoning)


from tests.reasoning_cache_helpers import keyed_entry


def test_delete_kb_b_leaves_kb_a_results_and_unlists_b(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import active_kb, graph_service
    from app.config import settings
    from app.main import app

    graph_root = tmp_path / "graphs"
    _write_graph(graph_root, KB_A)
    _write_graph(graph_root, KB_B)
    archived = tmp_path / "archivized_runs"
    archived.mkdir()
    keep = archived / "keep.graphml"
    keep.write_text('<?xml version="1.0"?><graphml></graphml>', encoding="utf-8")
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(graph_service, "ARCHIVIZED_RUNS_V2_DIR", tmp_path / "archivized_runs_v2")

    _seed_kb_results(KB_A, "A")
    _seed_kb_results(KB_B, "B")
    delin_before = cache_roots["delineation"]
    assert any(delin_before.rglob("*"))

    client = TestClient(app)
    published = client.post("/api/active-kb", json={"path": KB_A})
    assert published.status_code == 200
    listed = client.get("/api/graphs")
    assert listed.status_code == 200
    assert KB_A in listed.json()["graphs"]
    assert KB_B in listed.json()["graphs"]

    deleted = client.delete("/api/graphs", params={"path": KB_B})
    assert deleted.status_code == 200
    assert deleted.json()["path"] == KB_B
    assert deleted.json()["graphs"] == [KB_A]
    assert not (graph_root / KB_B).exists()
    assert (graph_root / KB_A).is_file()
    assert keep.is_file()

    restored = load_assignment_cache(KB_A, PATIENT, SIGNAL)
    assert restored is not None
    assert restored["assignments"][0]["value"] == 70
    assert load_assignment_cache(KB_B, PATIENT, SIGNAL) is None
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    assert get_rule_cache(SIGNAL, KB_A, 3.0, delin, STRATEGY, patient_id=PATIENT).store.lookup(0)[
        "rules"
    ]["satisfied_rules"] == ["A_rule"]
    assert get_rule_cache(SIGNAL, KB_B, 3.0, delin, STRATEGY, patient_id=PATIENT).store.lookup(0) is None
    assert get_reasoning_cache(SIGNAL, KB_A, 3.0, delin, STRATEGY, "V10").log == {"report": ["A report"]}
    assert not reasoning_path(SIGNAL, kb_dir(KB_B)).is_file()
    assert any(delin_before.rglob("*"))

    after = client.get("/api/graphs")
    assert after.json()["graphs"] == [KB_A]


def test_backend_refuses_to_delete_the_active_kb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import active_kb, graph_service
    from app.config import settings
    from app.main import app

    graph_root = tmp_path / "graphs"
    _write_graph(graph_root, KB_A)
    _write_graph(graph_root, KB_B)
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(graph_service, "ARCHIVIZED_RUNS_V2_DIR", tmp_path / "archivized_runs_v2")
    client = TestClient(app)
    published = client.post("/api/active-kb", json={"path": KB_A})
    assert published.status_code == 200
    refused = client.delete("/api/graphs", params={"path": KB_A})
    assert refused.status_code == 409
    assert refused.json()["detail"] == active_kb.ACTIVE_KB_DELETE_DETAIL
    assert (graph_root / KB_A).is_file()
    listed = client.get("/api/graphs")
    assert KB_A in listed.json()["graphs"]
    assert KB_B in listed.json()["graphs"]


def test_run_on_deleted_kb_saves_nothing(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import active_kb, graph_service, reasoning_service
    from app.config import settings
    from app.main import app

    graph_root = tmp_path / "graphs"
    _write_graph(graph_root, KB_A)
    _write_graph(graph_root, KB_B)
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(graph_service, "ARCHIVIZED_RUNS_V2_DIR", tmp_path / "archivized_runs_v2")

    stops: list[dict[str, str]] = []
    real_stop = reasoning_service.stop_reasoning_run

    def spy(run_id: str, mode: str = "checkpoint", reason: str = "user"):
        stops.append({"run_id": str(run_id), "mode": str(mode), "reason": str(reason)})
        return real_stop(run_id, mode=mode, reason=reason)

    monkeypatch.setattr(reasoning_service, "stop_reasoning_run", spy)
    invalidated: list[str] = []
    real_invalidate = invalidate_kb

    def invalidate_spy(graph_path: str) -> None:
        invalidated.append(str(graph_path))
        real_invalidate(graph_path)

    monkeypatch.setattr("symptom_detection.cache_input_versions.invalidate_kb", invalidate_spy)

    run_dir = reasoning_run_dir(kb_dir(KB_B), "uploaded", "demo", "rec-run-1")
    snap = record_job(
        kind="reasoning",
        run_id=run_dir.relative_to(cache_roots["runs"]).as_posix(),
        graph_path=KB_B,
        patient_id=PATIENT,
        signal_id=SIGNAL,
    )
    client = TestClient(app)
    published = client.post("/api/active-kb", json={"path": KB_A})
    assert published.status_code == 200
    deleted = client.delete("/api/graphs", params={"path": KB_B})
    assert deleted.status_code == 200
    assert invalidated == [KB_B]
    assert [row["run_id"] for row in stops] == [snap.run_id]
    assert stops[0]["mode"] == "immediate"
    assert stops[0]["reason"] == INPUTS_CHANGED_REASON
    assert still_current(snap) is False
    with bound_job(snap):
        save_assignment_cache(
            KB_B,
            PATIENT,
            SIGNAL,
            [{"node_name": "age", "value": 99, "datatype": "number"}],
        )
        save_reasoning_cache(SIGNAL, kb_dir(KB_B), keyed_entry(SIGNAL, KB_B, log={"report": ["gone"]}))

        def _report() -> None:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / REPORT_MD_FILENAME).write_text("gone", encoding="utf-8")

        from app.reasoning_cache import CACHE_INPUTS
        from symptom_detection.cache_input_versions import write_if_current

        write_if_current(CACHE_INPUTS, _report)
    assert load_assignment_cache(KB_B, PATIENT, SIGNAL) is None
    assert not reasoning_path(SIGNAL, kb_dir(KB_B)).is_file()
    assert not run_dir.exists()


def test_publish_as_active_does_not_invalidate_or_stop(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import active_kb, graph_service, reasoning_service
    from app.config import settings
    from app.main import app

    graph_root = tmp_path / "graphs"
    _write_graph(graph_root, KB_A)
    _write_graph(graph_root, KB_B)
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(graph_service, "ARCHIVIZED_RUNS_V2_DIR", tmp_path / "archivized_runs_v2")
    stops: list[str] = []
    monkeypatch.setattr(
        reasoning_service,
        "stop_reasoning_run",
        lambda run_id, mode="checkpoint", reason="user": stops.append(str(run_id)) or {
            "id": run_id,
            "status": "stopped",
            "stop_mode": mode,
        },
    )
    invalidated: list[str] = []
    monkeypatch.setattr(
        "symptom_detection.cache_input_versions.invalidate_kb",
        lambda graph_path: invalidated.append(str(graph_path)),
    )
    snap = record_job(
        kind="reasoning",
        run_id="run_a/uploaded/demo/rec-run-1",
        graph_path=KB_A,
        patient_id=PATIENT,
        signal_id=SIGNAL,
    )
    client = TestClient(app)
    switched = client.post("/api/active-kb", json={"path": KB_B})
    assert switched.status_code == 200
    assert switched.json()["kb_id"] == kb_id(KB_B)
    assert stops == []
    assert invalidated == []
    assert still_current(snap) is True


def test_save_graph_overwrite_invalidates_same_id(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import reasoning_service
    from graph_building.tools import replace_run_graph

    class FakeBuilder:
        def save_graph(self, filename, *, quiet=False):
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('<?xml version="1.0"?><graphml></graphml>', encoding="utf-8")

    stops: list[dict[str, str]] = []
    real_stop = reasoning_service.stop_reasoning_run

    def spy(run_id: str, mode: str = "checkpoint", reason: str = "user"):
        stops.append({"run_id": str(run_id), "mode": str(mode), "reason": str(reason)})
        return real_stop(run_id, mode=mode, reason=reason)

    monkeypatch.setattr(reasoning_service, "stop_reasoning_run", spy)
    run_dir = tmp_path / "run_a"
    run_dir.mkdir()
    listed = f"{run_dir.name}/Graph.graphml"
    snap = record_job(
        kind="reasoning",
        run_id="run_a/uploaded/demo/rec-run-1",
        graph_path=listed,
        patient_id=PATIENT,
        signal_id=SIGNAL,
    )
    other = record_job(
        kind="reasoning",
        run_id="run_b/uploaded/demo/rec-run-b",
        graph_path="run_b/Graph.graphml",
        patient_id=PATIENT,
        signal_id=SIGNAL,
    )
    builder = FakeBuilder()
    replace_run_graph(builder, run_dir)
    assert still_current(snap) is True
    assert stops == []
    replace_run_graph(builder, run_dir)
    assert [row["run_id"] for row in stops] == [snap.run_id]
    assert stops[0]["mode"] == "immediate"
    assert stops[0]["reason"] == INPUTS_CHANGED_REASON
    assert still_current(snap) is False
    assert still_current(other) is True


def test_legacy_results_without_kb_id_stay(
    tmp_path: Path,
    cache_roots: dict[str, Path],
) -> None:
    hidden = cache_roots["assignment"] / PATIENT / "uploaded" / "demo" / "other.json"
    hidden.parent.mkdir(parents=True, exist_ok=True)
    hidden.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "patient_id": PATIENT,
                "signal_id": "uploaded:demo/other",
                "assignments": [{"node_name": "age", "value": 99}],
            }
        ),
        encoding="utf-8",
    )
    knowledge_base_deleted(graph_path=KB_B)
    assert hidden.is_file()


def test_refuses_archivized_runs_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import active_kb, graph_service
    from app.config import settings
    from app.main import app

    archived = tmp_path / "archivized_runs"
    _write_graph(archived, KB_B)
    _write_graph(archived, KB_A)
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(settings, "graph_root", archived)
    monkeypatch.setattr(graph_service, "ARCHIVIZED_RUNS_V2_DIR", tmp_path / "archivized_runs_v2")
    client = TestClient(app)
    published = client.post("/api/active-kb", json={"path": KB_A})
    assert published.status_code == 200
    refused = client.delete("/api/graphs", params={"path": KB_B})
    assert refused.status_code == 400
    assert (archived / KB_B).is_file()
    assert (archived / KB_A).is_file()
