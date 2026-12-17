"""STA-395: one agent label view for every reasoning entry point, labels_digest in every key."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from app.cache_keys import (
    IncompleteCacheInputs,
    build_reasoning_inputs,
    reasoning_key_hash,
)
from app.config import settings
from app.reasoning_cache import (
    REASONING_CACHE_VERSION,
    _MEM,
    _reasoning_inputs,
    clear_reasoning_cache,
    get_reasoning_cache,
    load_reasoning_log,
    save_reasoning_cache,
)
from ecgpipeline.atomic_io import write_pickle_atomic
from ecgpipeline.content_hash import agent_labels_digest, key_disk_path
from kb.qualifier_context import AGENT_LABEL_KEYS
from reasoning.mapped_context import v10_key_inputs
from symptom_detection.cache_input_versions import kb_dir

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GRAPH = "demo/Graph.graphml"
STRATEGY = "NeurokitDwt"  # not the default delineator (OpenEcg)
SENTINEL = "SENTINEL_GROUND_TRUTH"


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.uploaded = tmp_path / "uploaded"
        self.signals = tmp_path / "signals"
        self.signals.mkdir()
        self.graphs = tmp_path / "graphs"
        self.graphs.mkdir()

    def record(self, name: str, *, n_samples: int = 1000, **label: object) -> str:
        folder = self.uploaded / "demo" / name
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "signal.npy", np.zeros((12, n_samples), dtype=np.float32))
        base = {
            "fs": 100,
            "channels": list(LEADS),
            "n_samples": n_samples,
            "record_id": name,
            "diagnoses": [SENTINEL],
            "ground_truth": {"report": SENTINEL},
        }
        base.update(label)
        self.write_label(name, base)
        return f"uploaded:demo/{name}"

    def write_label(self, name: str, payload: dict) -> None:
        (self.uploaded / "demo" / name / "label.json").write_text(json.dumps(payload), encoding="utf-8")

    def read_label(self, name: str) -> dict:
        return json.loads((self.uploaded / "demo" / name / "label.json").read_text(encoding="utf-8"))

    def edit_label(self, name: str, **changes: object) -> None:
        payload = self.read_label(name)
        payload.update(changes)
        self.write_label(name, payload)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    from symptom_detection import delineation_cache, rule_cache

    built = World(tmp_path)
    monkeypatch.setattr(settings, "uploaded_signal_root", built.uploaded)
    monkeypatch.setattr(settings, "signal_root", built.signals)
    monkeypatch.setattr(settings, "graph_root", built.graphs)
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", tmp_path / "reasoning")
    monkeypatch.setattr(delineation_cache, "CACHE_DIR", tmp_path / "delineation")
    monkeypatch.setattr(rule_cache, "CACHE_DIR", tmp_path / "rules")
    clear_reasoning_cache()
    rule_cache.clear_rule_cache()
    yield built
    clear_reasoning_cache()
    rule_cache.clear_rule_cache()


def _digest(signal_id: str) -> str:
    from app.cache_resolve import labels_digest_for

    return labels_digest_for(signal_id)


def _v9_key(signal_id: str, **over: str) -> str:
    inputs = _reasoning_inputs(signal_id, GRAPH, agent_version="V8", strategy=STRATEGY)
    inputs.update(over)
    return reasoning_key_hash(inputs)


def _v10_inputs(labels_digest: str) -> dict:
    return v10_key_inputs(
        values={"age": 70},
        items=[],
        clinician_block="",
        kb_hash="kb1:abc",
        model_id="fake",
        prompt_version="V10",
        labels_digest=labels_digest,
        signal_content="sh1:" + "ab" * 32,
        delineation_key="dk",
        strategy=STRATEGY,
        rules_key="rules",
    )


# --- AC1, AC2: one builder ---------------------------------------------------


def _case_session(world: World, signal_id: str, **kwargs):
    from app.case_session import CaseSession

    return CaseSession(
        "demo",
        signal_id,
        GRAPH,
        graph_root=world.graphs,
        signal_root=world.signals,
        uploaded_root=world.uploaded,
        **kwargs,
    )


def test_case_session_labels_are_exactly_patient_values_plus_the_agent_keys(world: World, monkeypatch) -> None:
    signal_id = world.record("rec")
    monkeypatch.setattr("mapping.review.unresolved_conflicts_from_review", lambda _pid: [])
    session = _case_session(world, signal_id, patient_values={"age": 61})
    labels = session._case_labels()
    assert set(labels) == {"patient_values", *AGENT_LABEL_KEYS}
    assert labels["patient_values"] == {"age": 61}
    assert labels["fs"] == 100 and labels["channels"] == LEADS and labels["n_samples"] == 1000
    assert SENTINEL not in json.dumps(labels)
    conflict = [{"field": "age", "reason": "two values"}]
    monkeypatch.setattr("mapping.review.unresolved_conflicts_from_review", lambda _pid: conflict)
    assert session._case_labels()["unresolved_patient_conflicts"] == conflict


def test_seed_case_session_and_rerun_build_the_same_labels(world: World, monkeypatch, tmp_path: Path) -> None:
    from fastapi import HTTPException

    import app.reasoning_service  # noqa: F401  binds the seed resolvers
    from reasoning.rerun import CASE_STORE, load_rerun_window
    from reasoning.run_state import ReasoningRunState
    from reasoning.seed import load_window_inputs
    from symptom_detection.signal_eval import agent_case_labels

    signal_id = world.record("rec")
    graph = nx.DiGraph()
    graph.add_node("Dx", type="Diagnosis")
    nx.write_graphml(graph, world.graphs / "leak.graphml")
    conflict = [{"field": "age", "reason": "two values"}]
    monkeypatch.setattr("mapping.review.unresolved_conflicts_from_review", lambda _pid: conflict)
    monkeypatch.setattr("reasoning.seed._UNRESOLVED_PATIENT_CONFLICTS", lambda _pid: conflict)

    def boom(*_a: object, **_k: object) -> None:
        raise HTTPException(status_code=400, detail="no delineator in this test")

    monkeypatch.setattr("symptom_detection.signal_eval.get_delineator", boom)
    seeded = load_window_inputs(
        graph_path="leak.graphml",
        recording_id=signal_id,
        slot_range="all",
        graph_root=world.graphs,
        signal_root=world.signals,
        uploaded_root=world.uploaded,
    )

    class _Quiet:
        pass

    monkeypatch.setattr(
        "symptom_detection.signal_eval.get_delineator", lambda strategy=None: (_Quiet(), "quiet")
    )
    run_dir = tmp_path / "rerun"
    run_dir.mkdir()
    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    with state.write("seed_case") as tx:
        tx.replace(
            CASE_STORE,
            {
                "signal_id": signal_id,
                "graph_path": "leak.graphml",
                "slot_range": "all",
                "recording": {"signal_id": signal_id},
            },
        )
    rerun = load_rerun_window(
        state,
        graph=graph,
        graph_root=world.graphs,
        signal_root=world.signals,
        uploaded_root=world.uploaded,
        delineation_strategy=None,
    )
    assert rerun is not None
    session = _case_session(world, signal_id)
    session.patient_values = dict(seeded.labels["patient_values"])
    legacy = agent_case_labels(seeded.labels["patient_values"], signal_id, world.signals, world.uploaded)
    assert seeded.labels == session._case_labels() == rerun.labels
    assert "unresolved_patient_conflicts" in seeded.labels
    assert legacy == {k: v for k, v in seeded.labels.items() if k != "unresolved_patient_conflicts"}


def test_one_label_builder_in_the_source() -> None:
    root = Path(__file__).resolve().parents[2] / "src"
    spreads = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*.py")
        if "**agent_label_view(" in path.read_text(encoding="utf-8")
    ]
    assert spreads == ["symptom_detection/signal_eval.py"]
    legacy = (root / "reasoning" / "rerun.py").read_text(encoding="utf-8")
    assert "agent_case_labels(" in legacy and "{\"patient_values\": subject}" not in legacy


# --- AC3: which edits move which key ------------------------------------------


def test_fs_channels_and_non_append_n_samples_move_the_v10_v9_and_es2_keys(world: World) -> None:
    from evaluation.setup import reasoning_dependencies, stage_key

    signal_id = world.record("rec")
    base = _digest(signal_id)
    shared = dict(
        rules_output_digest="r", delineation_output_digest="d", mapping_context_digest="m",
        kb_hash="kb1:abc", version="V9", model="m", config_digest="c", preclose={},
        document_bundle_digest="m", rules_key="rk",
    )
    keys = {
        "v10": reasoning_key_hash(_v10_inputs(base)),
        "v9": _v9_key(signal_id),
        "es2": stage_key(reasoning_dependencies(**shared, labels_digest=base)),
    }
    for change in ({"fs": 250}, {"channels": list(reversed(LEADS))}, {"n_samples": 2000}):
        world.edit_label("rec", **change)
        moved = _digest(signal_id)
        assert moved != base, change
        assert reasoning_key_hash(_v10_inputs(moved)) != keys["v10"], change
        assert _v9_key(signal_id) != keys["v9"], change
        assert stage_key(reasoning_dependencies(**shared, labels_digest=moved)) != keys["es2"], change
        world.write_label("rec", {**world.read_label("rec"), **{k: v for k, v in {"fs": 100, "channels": LEADS, "n_samples": 1000}.items()}})
    # Anything else in label.json is not part of what an agent sees.
    world.edit_label("rec", diagnoses=["other"], ground_truth={"report": "x"}, extra=1)
    assert _digest(signal_id) == base
    assert _v9_key(signal_id) == keys["v9"]


def test_append_only_digest_ignores_n_samples_but_not_fs() -> None:
    view = {"fs": 100, "n_samples": 1000, "channels": LEADS}
    grown = {**view, "n_samples": 5000}
    assert agent_labels_digest(view) != agent_labels_digest(grown)
    assert agent_labels_digest(view, append_only=True) == agent_labels_digest(grown, append_only=True)
    assert agent_labels_digest(view, append_only=True) != agent_labels_digest({**view, "fs": 250}, append_only=True)
    assert agent_labels_digest({}).startswith("lb1:")


def test_es2_n_samples_edit_moves_only_the_reasoning_key(world: World) -> None:
    from evaluation.setup import reasoning_dependencies, rules_dependencies, stage_key

    signal_id = world.record("rec")
    first = _digest(signal_id)
    world.edit_label("rec", n_samples=1234)
    second = _digest(signal_id)
    assert first != second
    rules = lambda: stage_key(  # noqa: E731
        rules_dependencies(
            delineation_output_digest="d", mapping_projection_digest="p", kb_hash="kb1:abc", scripts_hash="s"
        )
    )
    shared = dict(
        rules_output_digest="r", delineation_output_digest="d", mapping_context_digest="m",
        kb_hash="kb1:abc", version="V9", model="m", config_digest="c", preclose={},
        document_bundle_digest="m", rules_key="rk",
    )
    assert rules() == rules()
    assert stage_key(reasoning_dependencies(**shared, labels_digest=first)) != stage_key(
        reasoning_dependencies(**shared, labels_digest=second)
    )


# --- AC4: both readers share one freshness rule -------------------------------


def _saved_entry(signal_id: str, **extra):
    entry = get_reasoning_cache(signal_id, GRAPH, 0.0, None, STRATEGY, "V10")
    entry.log = {"events": [{"kind": "note"}], "report": []}
    entry.applied = "reasoning"
    entry.math_values = {"visualization": [], "ranking": []}
    for key, value in extra.items():
        setattr(entry, key, value)
    save_reasoning_cache(signal_id, kb_dir(GRAPH), entry)
    return entry


def _readers(signal_id: str) -> tuple[bool, bool]:
    served = bool(get_reasoning_cache(signal_id, GRAPH, 0.0, None, STRATEGY, "V10").log)
    logged = load_reasoning_log(signal_id, GRAPH, delineation_strategy=STRATEGY) is not None
    return served, logged


@pytest.mark.parametrize("edit", [{"fs": 250}, {"channels": list(reversed(LEADS))}])
def test_both_readers_serve_before_and_miss_after_a_label_edit(
    world: World, edit: dict
) -> None:
    signal_id = world.record("rec")
    _saved_entry(signal_id)
    clear_reasoning_cache()
    assert _readers(signal_id) == (True, True)
    # STA-423: there is no run-key alias; the entry is held under its exact key only.
    assert not any(key[1] == kb_dir(GRAPH) for key in _MEM)
    world.edit_label("rec", **edit)
    assert load_reasoning_log(signal_id, GRAPH, delineation_strategy=STRATEGY) is None
    assert get_reasoning_cache(signal_id, GRAPH, 0.0, None, STRATEGY, "V10").log == {}
    # Reverting the label serves the saved report again from disk.
    clear_reasoning_cache()
    world.edit_label("rec", fs=100, channels=list(LEADS))
    assert _readers(signal_id) == (True, True)


def test_an_entry_without_labels_digest_is_rejected_by_both_readers(world: World) -> None:
    import app.reasoning_cache as rc

    signal_id = world.record("rec")
    current = _reasoning_inputs(signal_id, GRAPH, agent_version="V10", strategy=STRATEGY)
    stored = {k: v for k, v in current.items() if k != "labels_digest"}
    key = reasoning_key_hash(current)
    write_pickle_atomic(
        key_disk_path(rc.CACHE_DIR, key, ".pkl"),
        {
            "cache_version": REASONING_CACHE_VERSION,
            "agent_version": "V10",
            "signal_id": signal_id,
            "graph_path": GRAPH,
            "inputs": stored,
            "log": {"events": [{"kind": "note"}]},
            "order": [],
            "legacy": False,
        },
    )
    assert _readers(signal_id) == (False, False)


def test_a_v2_pickle_is_not_served_and_stays_on_disk(world: World) -> None:
    import app.reasoning_cache as rc

    signal_id = world.record("rec")
    current = _reasoning_inputs(signal_id, GRAPH, agent_version="V10", strategy=STRATEGY)
    key = reasoning_key_hash(current)
    path = key_disk_path(rc.CACHE_DIR, key, ".pkl")
    write_pickle_atomic(
        path,
        {
            "cache_version": 2,
            "agent_version": "V10",
            "signal_id": signal_id,
            "graph_path": GRAPH,
            "inputs": current,
            "log": {"events": [{"kind": "note"}]},
            "order": [],
        },
    )
    before = path.read_bytes()
    assert _readers(signal_id) == (False, False)
    assert path.read_bytes() == before
    assert pickle.loads(before)["cache_version"] == 2


# --- AC5: append-only growth serves, shrink misses (real submit path) ---------


def test_append_only_growth_serves_and_shrink_misses_through_the_real_submit_path(
    world: World, tmp_path: Path
) -> None:
    from reasoning.report_tools import submit_report, write_report
    from tests.reasoning.test_checks import (
        _case,
        _closed_ledger,
        _loads,
        _plant_rows,
        _state_with_case,
    )

    signal_id = world.record("rbbb", n_samples=1000, append_only=True, content_identity="live1:abc")
    case = _case()
    case["graph"] = {"path": GRAPH, "mtime_ns": 3_000_000_000}
    state = _state_with_case(tmp_path, case, name="append")
    from reasoning.run_scope import stamp_run_origin

    stamp_run_origin(Path(state.run_dir), "app")
    rows, items = _closed_ledger()
    _plant_rows(state, rows, items)
    _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] [E1]."))
    assert _loads(submit_report(state, agent_name="V10")).get("sidecar")
    clear_reasoning_cache()

    def served() -> bool:
        from app.reasoning_cache import reasoning_cache_identity

        agent, strategy = reasoning_cache_identity("V10", None)
        entry = get_reasoning_cache(signal_id, GRAPH, 3.0, None, strategy, agent)
        return bool(entry.diagnoses) and load_reasoning_log(signal_id, GRAPH) is not None

    assert served()
    import app.reasoning_cache as rc

    saved = next(iter(Path(rc.CACHE_DIR).glob("*.pkl")))
    assert pickle.loads(saved.read_bytes())["n_samples"] == 1000  # stamped on save
    clear_reasoning_cache()
    world.record("rbbb", n_samples=1500, append_only=True, content_identity="live1:abc")
    assert served()  # growth keeps the key and serves
    clear_reasoning_cache()
    world.record("rbbb", n_samples=400, append_only=True, content_identity="live1:abc")
    assert not served()  # shrink misses


# --- AC8: required fields ------------------------------------------------------


def test_labels_digest_is_required_everywhere() -> None:
    from app.experiment_run import ExperimentRunError, run_record
    from evaluation.setup import reasoning_dependencies

    v9 = build_reasoning_inputs(
        signal_content="sh1:a", documents=[], annotations=[], kb_hash="kb1:a", model_id="m", prompt_version="V9",
        delineation_key="d", values_key="v", rules_key="r", labels_digest="lb1:a",
    )
    assert reasoning_key_hash(v9)
    with pytest.raises(TypeError):
        build_reasoning_inputs(
            signal_content="sh1:a", documents=[], annotations=[], kb_hash="kb1:a", model_id="m", prompt_version="V9",
            delineation_key="d", values_key="v", rules_key="r",
        )
    with pytest.raises(IncompleteCacheInputs):
        reasoning_key_hash({**v9, "labels_digest": ""})
    with pytest.raises(TypeError):
        v10_key_inputs(
            values={}, items=[], clinician_block="", kb_hash="kb1:a", model_id="m", prompt_version="V10"
        )
    with pytest.raises(IncompleteCacheInputs):
        reasoning_key_hash(_v10_inputs(""))
    with pytest.raises(TypeError):
        reasoning_dependencies(
            rules_output_digest="r", delineation_output_digest="d", mapping_context_digest="m",
            kb_hash="kb1:a", version="V9", model="m", config_digest="c", preclose={},
            document_bundle_digest="m",
        )
    with pytest.raises(ValueError):
        reasoning_dependencies(
            rules_output_digest="r", delineation_output_digest="d", mapping_context_digest="m",
            kb_hash="kb1:a", version="V9", model="m", config_digest="c", preclose={},
            document_bundle_digest="m", labels_digest="  ",
        )
    for blank in ("", None):
        with pytest.raises(ExperimentRunError, match="labels_digest"):
            run_record(
                Path("unused"), {"setup_digest": "x", "mode": "reasoning"},
                dataset_namespace="ds", record_id="r", actual_kb_hash="kb1:a", waveform_digest="w",
                fs=100, lead_order=list(LEADS), labels_digest=blank or "",
            )


def test_v10_labels_digest_changes_the_v10_key_and_fields_are_declared() -> None:
    from evaluation.plan import REASONING_INPUT_FIELDS, V10_REASONING_KEY_FIELDS

    assert REASONING_INPUT_FIELDS[-1] == "labels_digest"
    assert V10_REASONING_KEY_FIELDS[-1] == "labels_digest"
    assert reasoning_key_hash(_v10_inputs("lb1:a")) != reasoning_key_hash(_v10_inputs("lb1:b"))
    assert re.fullmatch(r"ck\d:[0-9a-f]+", reasoning_key_hash(_v10_inputs("lb1:a")))
