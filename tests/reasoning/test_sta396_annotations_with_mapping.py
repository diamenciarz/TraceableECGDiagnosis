"""STA-396: a saved mapping artifact must not drop clinician annotations.

POST /api/reasoning/runs passes the mapping artifact into the seed. The seed
used to replace session documents with that bundle. Session documents are what
append the rendered annotations.json document, and the reasoning cache key
still hashes them. This test goes through the real route with a scripted model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.annotations import annotations_hash, empty_payload
from app.cache_resolve import patient_documents_for, reasoning_documents_for
from app.config import settings
from app.main import app
from app.mapping_service import _save_artifact, artifact_for_signal, set_artifact_root
from app.patients import assign_signal, create_patient, documents_for_signal
from ecgpipeline.atomic_io import replace_text, write_path_atomic
from ecgpipeline.content_hash import documents_content_hash
from mapping.merge import MergeResult
from mapping.projection import build_mapping_artifact
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, zero_beat_039c_fixture
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from symptom_detection.delineation_cache import clear_cache
from symptom_detection.rule_cache import clear_rule_cache
from symptom_detection.signal_catalog import CONTEXT_FILENAME, LABEL_FILENAME, SIGNAL_FILENAME

MARKER = "STA-ANNO-REPRO"
CONTEXT_TEXT = "Clinic context for this recording.\n"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 100
N_SAMPLES = 1000
GRAPH_PATH = "demo/Graph.graphml"
client = TestClient(app)


def _hashed_rows(documents: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """The fields ``documents_content_hash`` actually hashes, in order."""
    return [
        {
            "name": str(item.get("name") or ""),
            "link": str(item.get("link") or ""),
            "text": str(item.get("text") or ""),
            "source": str(item.get("source") or ""),
        }
        for item in documents or []
        if isinstance(item, dict)
    ]


def _texts(documents: list[dict[str, Any]] | None) -> str:
    return "\n".join(str(item.get("text") or "") for item in documents or [] if isinstance(item, dict))


def _message_blob(messages: list[BaseMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        content = getattr(message, "content", "")
        parts.append(content if isinstance(content, str) else str(content))
    return "\n".join(parts)


def _save_npy(path: Path, values: np.ndarray) -> None:
    def write_to(tmp: Path) -> None:
        np.save(tmp, values)

    write_path_atomic(path, write_to, suffix=".npy")


class _RecordingModel(ScriptedChatModel):
    """Scripted model that records every prompt and reads the annotations document once tools allow it."""

    anno_reads: int = 0

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, kwargs
        self.captured_messages.append(list(messages))
        blob = _message_blob(messages)
        names = set(self.captured_tool_names)
        if MARKER in blob or self.anno_reads >= 2 or "read_document" not in names:
            message: BaseMessage = ai_stop("done")
        else:
            self.anno_reads += 1
            message = ai_tool_call(
                "read_document",
                {"name": "annotations"},
                thought="Read the clinician annotations.",
                call_id=f"anno-{self.anno_reads}",
            )
        resp_meta = getattr(message, "response_metadata", None)
        if not isinstance(resp_meta, dict):
            message = message.model_copy(update={"response_metadata": {}})
            resp_meta = message.response_metadata
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if not isinstance(token_usage, dict):
            token_usage = {}
            resp_meta["token_usage"] = token_usage
        token_usage.setdefault("prompt_tokens", 120)
        token_usage.setdefault("completion_tokens", 12)
        token_usage.setdefault("cost", 0)
        del run_manager
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    graph_root = tmp_path / "graphs"
    runs = tmp_path / "reasoning_runs"
    for path in (uploaded, builtin, graph_root, runs):
        path.mkdir()
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delineation")
    monkeypatch.setattr("symptom_detection.rule_cache.CACHE_DIR", tmp_path / "rules")
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", tmp_path / "reasoning_cache")
    monkeypatch.setattr("app.patient_assignment_cache.CACHE_DIR", tmp_path / "assignment")
    set_artifact_root(tmp_path / "mapping_artifacts")
    clear_cache()
    clear_rule_cache()
    from app import reasoning_service

    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    yield {
        "uploaded": uploaded,
        "builtin": builtin,
        "graph_root": graph_root,
        "runs": runs,
    }
    set_artifact_root(None)
    clear_cache()
    clear_rule_cache()
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


def _write_recording(uploaded: Path, patient_id: str) -> None:
    folder = uploaded / patient_id / "ecg"
    channel = np.zeros(N_SAMPLES, dtype=np.float64)
    for sample in range(FS // 2, N_SAMPLES, FS):
        channel[sample] = 1.0
    _save_npy(folder / SIGNAL_FILENAME, np.vstack([channel] * 12))
    replace_text(
        folder / LABEL_FILENAME,
        json.dumps({"fs": FS, "n_samples": N_SAMPLES, "channels": LEADS}) + "\n",
    )
    replace_text(folder / CONTEXT_FILENAME, CONTEXT_TEXT)


def _seed_mapping_artifact(
    signal_id: str,
    patient_id: str,
    documents: list[dict[str, Any]],
    *,
    artifact_key: str = "sta396-mapping",
) -> dict[str, Any]:
    artifact = build_mapping_artifact(
        MergeResult(assignments=[], conflicts=[], notes=[], resolutions=[]),
        documents=documents,
        nodes=[],
        version="V3",
        model="fake",
        config_digest="cfg",
        node_projection_digest="nodes",
        context_fingerprint="fp",
        workers_complete=True,
        lead_invoked=False,
    )
    artifact["signal_id"] = signal_id
    artifact["patient_id"] = patient_id
    _save_artifact(artifact_key, artifact)
    loaded = artifact_for_signal(signal_id)
    assert loaded is not None
    if documents:
        assert loaded.get("documents")
    return loaded


_V8_SEED_CONFIG: dict[str, Any] = {
    "preclose": {"enabled": False, "min_beats": 9, "margin_fraction": 0.5, "margin_by_feature": {}},
}

EXPLICIT_DOC_MARKER = "EXPLICIT-NO-ANNO"


def _write_annotated_patient(uploaded: Path, builtin: Path, patient_id: str) -> str:
    create_patient(builtin, uploaded, patient_id)
    _write_recording(uploaded, patient_id)
    signal_id = f"uploaded:{patient_id}/ecg"
    assign_signal(builtin, uploaded, patient_id, signal_id)
    base = client.get(
        f"/api/patients/{patient_id}/signals/annotations",
        params={"signal_id": signal_id},
    )
    assert base.status_code == 200, base.text
    written = client.put(
        f"/api/patients/{patient_id}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": str(base.json().get("base_hash") or annotations_hash(empty_payload())),
            "diagnoses": [{"label": MARKER}],
            "events": [],
            "ranges": [],
        },
    )
    assert written.status_code == 200, written.text
    return signal_id


def _write_demo_graph(graph_root: Path) -> None:
    graph_file = graph_root / "demo" / "Graph.graphml"
    write_path_atomic(graph_file, lambda tmp: nx.write_graphml(zero_beat_039c_fixture().graph, tmp))


def _install_run_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Delineator:
        def delineate(self, payload: Any) -> tuple[Any, list[Any]]:
            return payload, []

    monkeypatch.setattr(
        "symptom_detection.signal_eval.get_delineator",
        lambda _strategy=None: (_Delineator(), "FakeStrategy"),
    )

    def _no_network_prices(models: Any, embedding_model: str | None = None, fetch: Any = None) -> dict[str, Any]:
        del embedding_model, fetch
        snapshot = {str(item): "unavailable" for item in models if str(item or "").strip()}
        snapshot["fetched_at"] = "sta396-test"
        return snapshot

    monkeypatch.setattr("app.evaluation_cost.freeze_prices", _no_network_prices)
    monkeypatch.setattr(
        "ecgpipeline.llm_settings.chat_openai",
        lambda *_args, **_kwargs: ScriptedChatModel(responses=[ai_stop("done")]),
    )
    from app.reasoning_service import _execute_run

    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)


def _spy_attach_documents(monkeypatch: pytest.MonkeyPatch, bucket: dict[str, Any]) -> None:
    from reasoning.seed import attach_case_reads as real_attach

    def spy(case: dict[str, Any], graph: Any, **kwargs: Any) -> dict[str, Any]:
        bucket["documents"] = [dict(item) for item in (kwargs.get("documents") or []) if isinstance(item, dict)]
        return real_attach(case, graph, **kwargs)

    monkeypatch.setattr("reasoning.seed.attach_case_reads", spy)


def _post_reasoning_run(
    isolated: dict[str, Path],
    *,
    patient_id: str,
    signal_id: str,
) -> tuple[dict[str, Any], str]:
    response = client.post(
        "/api/reasoning/runs",
        json={
            "agent": "V8",
            "graph_run_key": "demo",
            "kind": "uploaded",
            "dataset": patient_id,
            "name": "ecg",
            "recording_id": signal_id,
            "graph_path": GRAPH_PATH,
            "slot_range": "0-500",
            "operator_goal": "",
            "cost_limit_usd": 2.0,
        },
    )
    assert response.status_code == 200, response.text
    run_id = response.json()["id"]
    return response.json(), run_id


def _case_read_rows(case: dict[str, Any]) -> list[dict[str, Any]]:
    reads = case.get("reads") if isinstance(case.get("reads"), dict) else {}
    documents = reads.get("documents") if isinstance(reads.get("documents"), dict) else {}
    return [row for row in documents.values() if isinstance(row, dict)]


def test_mapping_artifact_reasoning_run_still_reads_annotations(
    isolated: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    uploaded = isolated["uploaded"]
    builtin = isolated["builtin"]
    patient = create_patient(builtin, uploaded, "Sta396")
    patient_id = patient["id"]
    _write_recording(uploaded, patient_id)
    signal_id = f"uploaded:{patient_id}/ecg"
    assign_signal(builtin, uploaded, patient_id, signal_id)

    base = client.get(
        f"/api/patients/{patient_id}/signals/annotations",
        params={"signal_id": signal_id},
    )
    assert base.status_code == 200, base.text
    written = client.put(
        f"/api/patients/{patient_id}/signals/annotations",
        params={"signal_id": signal_id},
        json={
            "base_hash": str(base.json().get("base_hash") or annotations_hash(empty_payload())),
            "diagnoses": [{"label": MARKER}],
            "events": [],
            "ranges": [],
        },
    )
    assert written.status_code == 200, written.text
    assert (uploaded / patient_id / "ecg" / "annotations.json").is_file()

    patient_docs = documents_for_signal(signal_id, builtin, uploaded)
    assert patient_docs
    assert MARKER not in _texts(patient_docs)
    assert MARKER not in _texts(patient_documents_for(signal_id, builtin, uploaded))
    bundle = _seed_mapping_artifact(signal_id, patient_id, patient_docs)
    assert MARKER not in _texts(bundle.get("documents"))

    from app.case_session import CaseSession

    session = CaseSession(
        patient_id,
        signal_id,
        GRAPH_PATH,
        graph_root=isolated["graph_root"],
        signal_root=builtin,
        uploaded_root=uploaded,
        graph=nx.DiGraph(),
    )
    session_docs = session._session_documents()
    assert MARKER in _texts(session_docs)
    session.case = session._apply_math_case(session.graph, visualization=[], ranking=[], beats=[])
    assert session.case is not None
    assert MARKER in _texts(_case_read_rows(session.case))

    graph_file = isolated["graph_root"] / "demo" / "Graph.graphml"
    write_path_atomic(graph_file, lambda tmp: nx.write_graphml(zero_beat_039c_fixture().graph, tmp))

    class _Delineator:
        def delineate(self, payload: Any) -> tuple[Any, list[Any]]:
            return payload, []

    monkeypatch.setattr(
        "symptom_detection.signal_eval.get_delineator",
        lambda _strategy=None: (_Delineator(), "FakeStrategy"),
    )

    def _no_network_prices(models: Any, embedding_model: str | None = None, fetch: Any = None) -> dict[str, Any]:
        del embedding_model, fetch
        snapshot = {str(item): "unavailable" for item in models if str(item or "").strip()}
        snapshot["fetched_at"] = "sta396-test"
        return snapshot

    monkeypatch.setattr("app.evaluation_cost.freeze_prices", _no_network_prices)
    model = _RecordingModel(responses=[])
    factory_calls: list[str] = []

    def chat(*_args: object, **_kwargs: object) -> _RecordingModel:
        factory_calls.append("chat_openai")
        return model

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
    from app.reasoning_service import _execute_run

    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)
    seen: dict[str, list[dict[str, Any]]] = {}
    from reasoning.seed import attach_case_reads as real_attach

    def spy(case: dict[str, Any], graph: Any, **kwargs: Any) -> dict[str, Any]:
        seen["documents"] = [dict(item) for item in (kwargs.get("documents") or []) if isinstance(item, dict)]
        return real_attach(case, graph, **kwargs)

    monkeypatch.setattr("reasoning.seed.attach_case_reads", spy)

    response = client.post(
        "/api/reasoning/runs",
        json={
            "agent": "V8",
            "graph_run_key": "demo",
            "kind": "uploaded",
            "dataset": patient_id,
            "name": "ecg",
            "recording_id": signal_id,
            "graph_path": GRAPH_PATH,
            "slot_range": "0-500",
            "operator_goal": "",
            "cost_limit_usd": 2.0,
        },
    )
    assert response.status_code == 200, response.text
    run_id = response.json()["id"]
    run_dir = isolated["runs"].joinpath(*run_id.split("/"))
    store = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        case = store.read().payload(CASE_STORE)
    finally:
        discard_reasoning_run_state(store.run_dir)

    case_view = client.get("/api/reasoning/case", params={"path": run_id})
    assert case_view.status_code == 200, case_view.text
    view = case_view.json()
    listed = [item for item in (view.get("documents") or []) if isinstance(item, dict)]
    if not listed:
        listed = [
            item
            for item in ((view.get("evaluability") or {}).get("documents") or [])
            if isinstance(item, dict)
        ]
    names = [str(item.get("name") or "") for item in listed]
    read_rows = _case_read_rows(case)
    seeded = seen.get("documents") or []
    model_blob = "\n".join(_message_blob(batch) for batch in model.captured_messages)
    assert "annotations" in names, {
        "listed": names,
        "seeded": [row.get("name") for row in seeded],
        "reads": [row.get("name") for row in read_rows],
        "store_documents": case.get("documents"),
        "evaluability_documents": (case.get("evaluability") or {}).get("documents"),
    }
    assert MARKER in _texts(read_rows), read_rows
    assert MARKER in _texts(seeded), [row.get("name") for row in seeded]
    assert factory_calls, "POST /api/reasoning/runs did not build the model through chat_openai"
    assert MARKER in model_blob, model_blob[-2000:]

    hashed = reasoning_documents_for(signal_id, builtin, uploaded)
    assert _hashed_rows(seeded) == _hashed_rows(hashed)
    assert documents_content_hash(seeded) == documents_content_hash(hashed)
    assert MARKER not in _texts(patient_documents_for(signal_id, builtin, uploaded))
    assert MARKER not in _texts(documents_for_signal(signal_id, builtin, uploaded))
    mapping_on_case = (case.get("reads") or {}).get("mapping") if isinstance(case.get("reads"), dict) else {}
    mapping_docs = mapping_on_case.get("documents") if isinstance(mapping_on_case, dict) else []
    assert MARKER not in _texts(mapping_docs)


def test_explicit_documents_override_ignores_mapping_and_annotations(
    isolated: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluation passes an explicit ``documents`` list; mapping must not append annotations."""
    uploaded = isolated["uploaded"]
    builtin = isolated["builtin"]
    patient_id = "Sta396Explicit"
    signal_id = _write_annotated_patient(uploaded, builtin, patient_id)
    patient_docs = documents_for_signal(signal_id, builtin, uploaded)
    bundle = _seed_mapping_artifact(signal_id, patient_id, patient_docs)
    explicit = [
        {
            "name": "evaluation-only",
            "text": EXPLICIT_DOC_MARKER,
            "link": "eval/only.txt",
            "source": "test",
        }
    ]
    _write_demo_graph(isolated["graph_root"])
    _install_run_fakes(monkeypatch)
    seen: dict[str, Any] = {}
    _spy_attach_documents(monkeypatch, seen)

    from reasoning.seed import _documents_override_for_seed, seed_reasoning_run

    explicit_override = _documents_override_for_seed(
        explicit,
        bundle,
        recording_id=signal_id,
        signal_root=builtin,
        uploaded_root=uploaded,
    )
    assert explicit_override is explicit or explicit_override == explicit
    assert MARKER not in _texts(explicit_override)
    assert "annotations" not in [row.get("name") for row in explicit_override or []]

    run_dir = isolated["runs"] / "explicit"
    run_dir.mkdir(parents=True)
    state = seed_reasoning_run(
        run_dir,
        graph_path=GRAPH_PATH,
        graph_run_key="demo",
        recording_id=signal_id,
        graph_root=isolated["graph_root"],
        signal_root=builtin,
        uploaded_root=uploaded,
        documents=explicit,
        mapping_bundle=bundle,
        agent_name="V8",
        config=_V8_SEED_CONFIG,
    )
    try:
        seeded = seen.get("documents") or []
        assert MARKER not in _texts(seeded)
        assert "annotations" not in [row.get("name") for row in seeded]
        assert _hashed_rows(seeded) == _hashed_rows(explicit)
        assert documents_content_hash(seeded) == documents_content_hash(explicit)
    finally:
        discard_reasoning_run_state(state.run_dir)


@pytest.mark.parametrize(
    "mapping_setup",
    [
        "none",
        "empty_documents",
    ],
    ids=["no_mapping_artifact", "mapping_artifact_without_documents"],
)
def test_reasoning_run_session_documents_without_usable_mapping_bundle(
    isolated: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    mapping_setup: str,
) -> None:
    """Without mapping documents, the seed must load session documents (context + annotations)."""
    uploaded = isolated["uploaded"]
    builtin = isolated["builtin"]
    patient_id = f"Sta396{mapping_setup}"
    signal_id = _write_annotated_patient(uploaded, builtin, patient_id)
    if mapping_setup == "empty_documents":
        _seed_mapping_artifact(signal_id, patient_id, [], artifact_key=f"sta396-empty-{patient_id}")
        assert artifact_for_signal(signal_id) is not None
        assert not (artifact_for_signal(signal_id) or {}).get("documents")
    else:
        assert artifact_for_signal(signal_id) is None

    _write_demo_graph(isolated["graph_root"])
    _install_run_fakes(monkeypatch)
    seen: dict[str, Any] = {}
    _spy_attach_documents(monkeypatch, seen)
    _post_reasoning_run(isolated, patient_id=patient_id, signal_id=signal_id)
    seeded = seen.get("documents") or []
    expected = reasoning_documents_for(signal_id, builtin, uploaded)
    assert _hashed_rows(seeded) == _hashed_rows(expected)
    assert documents_content_hash(seeded) == documents_content_hash(expected)
    names = [row.get("name") for row in seeded]
    assert "context" in names, names
    assert "annotations" in names, names
    assert MARKER in _texts(seeded)
