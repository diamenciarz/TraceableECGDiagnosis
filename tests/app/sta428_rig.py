"""STA-428 test rig: the real case-session route with fake models only.

Sessions open through ``POST /api/case-sessions`` with no ``evaluate_fn``, so math is the
production ``compute_math``. Every root (generated, runs, graphs, recordings, caches) is a temp
dir. The mapping call and the context-tab model are stubbed; nothing here calls a paid model.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from app.case_session import CaseSession, _BY_KEY, _SESSIONS
from app.main import app
from tests.reasoning.test_sta369_blockers import (
    ReplayModel,
    _isolate,
    _patient_e_artifact,
    _seed_chain,
)

GRAPH_PATH = "demo/Graph.graphml"
PATIENT = "Demo_patient_E"
RECORDING = "ecg_2026-11-02_1144"
SIGNAL = f"uploaded:{PATIENT}/{RECORDING}"


class CountingModel(ReplayModel):
    """The scripted report rewrite, with a call counter. Priced at one cent."""

    calls = 0

    def invoke(self, messages: Any):
        CountingModel.calls += 1
        return super().invoke(messages)


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("age", type="Patient", datatype="number", subject_key="age", Name="Age")
    graph.add_node("chest_pain", type="Patient", datatype="bool", subject_key="chest_pain", Name="Chest Pain")
    graph.add_node("has_diabetes", type="Patient", datatype="bool", subject_key="has_diabetes", Name="Diabetes")
    graph.add_node("age_band", type="Rule", formula="age >= 70")
    graph.add_node("type_4b_mi", type="Diagnosis", Name="Type 4b MI")
    graph.add_node("type_4a_mi", type="Diagnosis", Name="Type 4a MI")
    for name in (
        "troponin_above_99th_percentile_url",
        "normal_baseline_procedure_troponin",
        "normal_baseline_cabg_troponin",
    ):
        graph.add_node(name, type="Patient", datatype="bool", subject_key=name, Name=name)
    graph.add_edge("age", "age_band", relationship="triggers")
    graph.add_edge("age_band", "type_4b_mi", relationship="results_in")
    return graph


class Rig:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from app.config import settings
        from reasoning.context_tabs import IdleContextTabsModel
        from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
        from tests.viewer.sta414_helpers import _isolate_caches, _write_recording

        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        CountingModel.calls = 0
        _isolate(monkeypatch, tmp_path)
        self.runs = tmp_path / "runs"
        self.runs.mkdir()
        monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", self.runs)
        monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", self.runs)
        _isolate_caches(tmp_path, monkeypatch)
        self.graphs = tmp_path / "graphs"
        self.uploaded = tmp_path / "uploaded"
        self.uploaded.mkdir()
        (self.graphs / "demo").mkdir(parents=True)
        nx.write_graphml(_graph(), self.graphs / GRAPH_PATH)
        _write_recording(self.uploaded, dataset=PATIENT, name=RECORDING, fs=100, n_samples=400)
        monkeypatch.setattr(settings, "graph_root", self.graphs)
        monkeypatch.setattr(settings, "signal_root", tmp_path / "builtin")
        monkeypatch.setattr(settings, "uploaded_signal_root", self.uploaded)
        (tmp_path / "builtin").mkdir()

        class _Delineator:
            def delineate(self, payload):
                beat = HeartbeatRecord(0, BeatBoundary(10, 20), {"II": {"R_peaks": 15}})
                return payload, [beat]

        for target in ("app.signal_service.get_delineator", "app.analysis_job.get_delineator"):
            monkeypatch.setattr(target, lambda _strategy=None: (_Delineator(), "NeurokitDwt"))
        monkeypatch.setattr("reasoning.context_tabs._llm_for_builtin", lambda: IdleContextTabsModel())
        monkeypatch.setattr("app.reasoning_service.llm_for_reasoning_run", lambda: (CountingModel(), "replay"))
        self.assignments: list[dict[str, Any]] = []
        rig = self

        nodes = [
            {"node_name": "age", "subject_key": "age", "label": "Age", "datatype": "number"},
            {"node_name": "chest_pain", "subject_key": "chest_pain", "label": "Chest Pain", "datatype": "bool"},
            {"node_name": "has_diabetes", "subject_key": "has_diabetes", "label": "Diabetes", "datatype": "bool"},
        ]

        def _payload(_session: CaseSession) -> dict[str, Any]:
            artifact = {"status": "complete", "scope_id": "sta428", "nodes": nodes}
            return {"assignments": list(rig.assignments), "mapping_artifact": artifact, "mapping_complete": True}

        monkeypatch.setattr(CaseSession, "_mapping_payload", _payload)
        self.client = TestClient(app)
        self.artifact: dict[str, Any] | None = None
        self.state: Any = None

    # -- sessions ---------------------------------------------------------------------------
    def add_recording(self, name: str) -> str:
        from tests.viewer.sta414_helpers import _write_recording

        return _write_recording(self.uploaded, dataset=PATIENT, name=name, fs=100, n_samples=400)

    def open(self, *, wait: bool = True, signal_id: str = SIGNAL, graph_path: str = GRAPH_PATH) -> CaseSession:
        response = self.client.post(
            "/api/case-sessions",
            json={
                "patient_id": PATIENT,
                "signal_id": signal_id,
                "graph_path": graph_path,
                "delineation_strategy": "NeurokitDwt",
            },
        )
        assert response.status_code == 200, response.text
        session = _SESSIONS[response.json()["id"]]
        if wait:
            self.settle(session)
        return session

    def settle(self, session: CaseSession, timeout: float = 20.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if session.status in {"waiting", "error", "stopped"} and session._context_done.is_set():
                return
            time.sleep(0.02)
        pytest.fail(f"session did not settle: {session.status} {session.stages}")

    def restart(self) -> None:
        """A process restart: every live session is gone and nothing was closed or deleted."""
        for session in list(_SESSIONS.values()):
            self.settle(session)
        _SESSIONS.clear()
        _BY_KEY.clear()

    # -- the reasoning run the report lives in ----------------------------------------------
    def link_run(self, session: CaseSession, name: str = "ecg-run-sta428") -> Path:
        from reasoning.run_scope import save_run_scope
        from reasoning.run_state import ReasoningRunState
        from app.reasoning_service import _run_key_from_dir

        if self.artifact is None:
            self.artifact = _patient_e_artifact(self.tmp)
        state = _seed_chain(self.tmp / f"seed-{name}", self.artifact)
        state.persist(label=name)
        dest = self.runs / "kb" / "uploaded" / PATIENT / name / "V9"
        dest.parent.mkdir(parents=True)
        shutil.copytree(state.run_dir, dest)
        save_run_scope(dest, {"cost_limit_usd": 2.0})
        from graph_building.continuation import write_continuation

        write_continuation(dest, status="waiting", agent_name="V9")  # master: an update needs a recorded agent
        self.state = ReasoningRunState.load(dest, register=True, acquire_lock=False, log_resume=False)
        session.attach_reasoning_run(None, run_id=_run_key_from_dir(dest))
        return dest

    # -- routes -----------------------------------------------------------------------------
    def draft(self, session: CaseSession, values: dict[str, Any] | None = None, labs: list[dict[str, Any]] | None = None):
        return self.client.put(
            f"/api/case-sessions/{session.id}/patient-values/draft",
            json={"values": values, "labs": labs},
        )

    def update(self, session: CaseSession):
        return self.client.post(f"/api/case-sessions/{session.id}/update-report")

    def values(self, session: CaseSession):
        return self.client.get(f"/api/case-sessions/{session.id}/patient-values")

    def store(self, session: CaseSession) -> dict[str, Any]:
        """The typed store view (values, drafts, warnings), what the GET body carried before STA-427 D2."""
        return session.typed_store_state()

    def evaluation(self, session: CaseSession) -> dict[str, Any]:
        response = self.client.get(f"/api/case-sessions/{session.id}/evaluation")
        assert response.status_code == 200, response.text
        return response.json()

    # -- the values file --------------------------------------------------------------------
    def files(self) -> list[Path]:
        import ecgpipeline.paths as paths

        root = Path(paths.GENERATED_ROOT) / "case_sessions"
        return sorted(
            path for path in root.rglob("patient_values-*") if ".trash" not in path.parts
        ) if root.is_dir() else []

    def values_file(self) -> Path:
        found = [path for path in self.files() if path.name.endswith(".json")]
        assert len(found) == 1, found
        return found[0]

    def read_file(self) -> dict[str, Any]:
        return json.loads(self.values_file().read_text(encoding="utf-8"))

    def write_file(self, payload: dict[str, Any]) -> None:
        self.values_file().write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    def evaluate_age(self, session: CaseSession) -> Any:
        """What the real math saw for ``age`` (read back from the case the evaluation built)."""
        return (session.patient_values or {}).get("age")
