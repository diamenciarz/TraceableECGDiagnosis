"""STA-392: an expert-fiducial edit is outdated only when the delineation output changed.

Real wiring: the real ground-truth delineator on a real fixture, ``list_cells`` and
``plan_request``, the real worker thread of the check. Only the waits and the faults
are planted. No model is called.
"""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app import expert_fiducial_check as checks
from app.evaluation_status import FIDUCIALS_NOTE, reset_state
from tests.evaluation.test_sta291_expert_fiducials import (
    LEADS,
    N,
    SIGNAL_ID,
    _block,
    _Env,
    _onsets,
    _set_label,
    _write_ludb,
)

WORKER = "expert-fiducial-check"


@pytest.fixture(autouse=True)
def _fresh_state():
    from symptom_detection.delineation_cache import CACHE, _SIGNAL_FOR_KEY

    CACHE.clear()
    _SIGNAL_FOR_KEY.clear()
    reset_state()
    yield
    reset_state()
    CACHE.clear()
    _SIGNAL_FOR_KEY.clear()


def settle(timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while checks.POOL.pending() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert checks.POOL.pending() == 0, "the check never finished"


def cells(env: _Env, *, wait: bool = False) -> dict:
    from app.evaluation_job import _list_es2_cells

    return _list_es2_cells(
        env.setup, "demo.graphml", env.setup["kb_hash"],
        graph_root=env.tmp_path / "graphs", wait_for_checks=wait,
    )


def row(listed: dict) -> dict:
    return listed["status"][SIGNAL_ID]


class Probe:
    """Sees every ground-truth delineate call: which thread, and holds the worker's on a gate."""

    def __init__(self, env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
        from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator

        self.threads: list[str] = []
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.on_worker = None
        inner = GroundTruthLudbDelineator.delineate
        probe = self

        def wrapped(instance, signal):
            name = threading.current_thread().name
            probe.threads.append(name)
            if name.startswith(WORKER):
                probe.entered.set()
                if probe.gate is not None:
                    assert probe.gate.wait(30), "the gate was never opened"
                if probe.on_worker is not None:
                    probe.on_worker()
            return inner(instance, signal)

        monkeypatch.setattr(GroundTruthLudbDelineator, "delineate", wrapped)

    def worker_calls(self) -> int:
        return sum(1 for name in self.threads if name.startswith(WORKER))


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Env:
    made = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    assert made.run()["status"] == "complete"
    return made


def _selected_result(env: _Env) -> Path:
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir

    folder = record_dir(env.root, env.setup["setup_digest"], dataset_namespace="ludb", record_id=SIGNAL_ID)
    return folder / "attempts" / read_json(folder / "index.json")["selected_attempt"] / "result.json"


def _rewrite_stored(env: _Env, change) -> None:
    from ecgpipeline.store_writer import read_json, write_json

    path = _selected_result(env)
    payload = read_json(path)
    change(payload["result"]["stages"]["delineation"])
    write_json(path, payload)


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


# --- the three outcomes -------------------------------------------------------


def test_a_moved_onset_shows_checking_then_outdated(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import plan_request

    probe = Probe(env, monkeypatch)
    probe.gate = threading.Event()
    assert row(cells(env)) == {
        "delineation": "done", "mapping": "done", "rules": "done", "reasoning": "none",
        "judge": "none", "scores": "done",
    }
    _set_label(env, _block(71))
    listed = cells(env)
    assert row(listed)["delineation"] == "checking"
    assert row(listed)["rules"] == "checking"
    assert row(listed)["scores"] == "checking"
    assert row(listed)["mapping"] == "done"
    assert SIGNAL_ID not in listed.get("notes", {})
    assert probe.entered.wait(10)
    # The matrix plans nothing on a cell that is still being checked.
    planned = plan_request(
        [{"signal_id": SIGNAL_ID, "step": "delineation"}, {"signal_id": SIGNAL_ID, "step": "rules"}],
        kb="demo.graphml", setup_id=env.setup["setup_id"], graph_root=env.tmp_path / "graphs",
    )
    assert [cell["action"] for cell in planned["cells"]] == ["rejected", "rejected"]
    assert planned["counts"] == {"done": 0, "compute": 0, "rejected": 2, "paid": {}}
    probe.gate.set()
    settle()
    final = cells(env)
    assert row(final)["delineation"] == "outdated"
    assert row(final)["rules"] == "outdated"
    assert row(final)["scores"] == "outdated"
    assert row(final)["mapping"] == "done"
    assert final["notes"][SIGNAL_ID]["delineation"] == FIDUCIALS_NOTE
    # The request thread never delineated: only the worker did.
    assert probe.threads and all(name.startswith(WORKER) for name in probe.threads[-1:])
    assert threading.current_thread().name not in probe.threads
    assert env.delineations == 2


def test_an_outdated_cell_plans_a_rerun(env: _Env) -> None:
    from app.evaluation_job import plan_request

    _set_label(env, _block(71))
    cells(env)
    settle()
    planned = plan_request(
        [{"signal_id": SIGNAL_ID, "step": "rules"}],
        kb="demo.graphml", setup_id=env.setup["setup_id"], graph_root=env.tmp_path / "graphs",
    )
    assert planned["cells"][0]["action"] == "compute"
    assert planned["counts"]["compute"] == 1


def test_an_empty_list_edit_stays_done_with_no_marker(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    probe = Probe(env, monkeypatch)
    block = _block()
    block["II"] = {**block["II"], "P_onsets": []}
    _set_label(env, block)
    assert row(cells(env))["delineation"] == "checking"
    settle()
    listed = cells(env)
    assert row(listed)["delineation"] == "done"
    assert row(listed)["rules"] == "done"
    assert row(listed)["scores"] == "done"
    assert SIGNAL_ID not in listed.get("notes", {})
    assert probe.worker_calls() == 1
    assert _onsets(env.delineation_output()) == [70]


def test_a_pre_sta291_key_stays_done_when_the_output_is_the_same(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.experiment_run import delineation_keys_for

    stored = env.delineation_output()
    legacy = delineation_keys_for(
        env.setup, waveform_digest=stored["waveform_digest"], fs=500, lead_order=LEADS, expert_fiducial_hash=None,
    ).key
    current = delineation_keys_for(
        env.setup, waveform_digest=stored["waveform_digest"], fs=500, lead_order=LEADS,
        expert_fiducial_hash=env.stage_keys[0][0]["expert_fiducial_hash"],
    ).key
    assert legacy != current == env.stage_keys[0][1].key
    _rewrite_stored(env, lambda stage: stage.update(key=legacy))
    probe = Probe(env, monkeypatch)
    assert row(cells(env))["delineation"] == "checking"
    settle()
    listed = cells(env)
    assert row(listed)["delineation"] == "done" and row(listed)["rules"] == "done"
    assert SIGNAL_ID not in listed.get("notes", {})
    assert probe.worker_calls() == 1
    # The same answer is remembered: reopening does not delineate again.
    assert row(cells(env))["delineation"] == "done"
    assert probe.worker_calls() == 1


def test_an_unchanged_label_is_not_checked(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    probe = Probe(env, monkeypatch)
    listed = cells(env)
    assert row(listed)["delineation"] == "done"
    assert checks.POOL.pending() == 0 and probe.threads == []


def test_a_stored_not_evaluable_with_an_unchanged_label_is_done(env: _Env) -> None:
    _rewrite_stored(
        env,
        lambda stage: stage["output"].update(status="not_evaluable", delineation_status="no_qrs"),
    )
    listed = cells(env)
    assert row(listed)["delineation"] == "done"
    assert checks.POOL.pending() == 0


def test_a_non_expert_arm_is_not_key_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_status import _expert_outcome

    made = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    manifest = dict(made.setup)
    manifest["delineator"] = {**manifest["delineator"], "strategy": "NeurokitDwt"}
    assert _expert_outcome(
        manifest, SIGNAL_ID, {"delineation": {"key": "k", "output": {"status": "complete"}}},
        waveform="w", fs=500, leads=LEADS, signal_root=tmp_path, uploaded_root=tmp_path, wait=False,
    ) is None


# --- one producer ---------------------------------------------------------------


def test_the_check_digest_equals_the_runs(env: _Env) -> None:
    """Same inputs, same output digest: the check wraps with the producer the run used."""
    from app.evaluation_delineation import delineate_to_cache, wrap_delineation_output
    from app.evaluation_job import _signal_identity
    from app.experiment_run import _normalize
    from evaluation.ground_truth import expert_fiducials
    from evaluation.setup import artifact_digest

    stored = env.delineation_output()
    waveform, fs, leads = _signal_identity(SIGNAL_ID, env.tmp_path / "signals", env.tmp_path / "uploaded")
    block, expert_hash = expert_fiducials(env.label.parent)
    delineated = delineate_to_cache(
        manifest=env.setup, strategy="GroundTruthLudb", signal_id=SIGNAL_ID,
        signal_root=env.tmp_path / "signals", uploaded_root=env.tmp_path / "uploaded",
        waveform=waveform, fs=fs, leads=leads, expert_block=block, expert_hash=expert_hash,
        keyed_expert_hash=expert_hash, fresh_cache=True,
    )
    assert delineated.early is None
    wrapped = wrap_delineation_output(delineated, env.setup, "GroundTruthLudb")
    stored = {key: value for key, value in stored.items() if key != "cache_hit"}
    assert artifact_digest(_normalize(wrapped)) == artifact_digest(stored)


def test_an_incomplete_check_output_is_unavailable_with_its_reason(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator

    inner = GroundTruthLudbDelineator.delineate

    def failing(instance, signal):
        if threading.current_thread().name.startswith(WORKER):
            raise RuntimeError("planted")
        return inner(instance, signal)

    monkeypatch.setattr(GroundTruthLudbDelineator, "delineate", failing)
    _set_label(env, _block(71))
    assert row(cells(env))["delineation"] == "checking"
    settle()
    listed = cells(env)
    assert row(listed)["delineation"] == "unavailable"
    assert row(listed)["rules"] == "unavailable"
    reason = listed["notes"][SIGNAL_ID]["delineation"]
    assert reason.startswith("unavailable: check could not delineate (")
    assert "planted" in reason


def test_two_setups_on_one_record_share_one_delineation(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import _list_es2_cells, put_setup
    from tests.evaluation.test_sta291_expert_fiducials import _agents
    from tests.evaluation.test_sta377_378 import _run
    from evaluation.splits import save_split

    other_agents = _agents()
    other_agents["patient_values"] = {**other_agents["patient_values"], "model": "frozen-map-b"}
    saved = save_split("ludb", ["96"], [])
    second = put_setup(
        other_agents, kb="demo.graphml", graph_root=env.tmp_path / "graphs",
        delineator="GroundTruthLudb", reasoning=False, preclose_enabled=False,
        dataset_namespace="ludb", cohort_record_ids=[SIGNAL_ID], split_id=saved["version"],
        signal_root=env.tmp_path / "signals", uploaded_root=env.tmp_path / "uploaded",
    )
    assert second["setup_digest"] != env.setup["setup_digest"]
    assert _run(env.tmp_path, second, [{"signal_id": SIGNAL_ID, "step": "rules"}])["tests"][0]["status"] == "complete"
    probe = Probe(env, monkeypatch)
    _set_label(env, _block(71))
    for setup in (env.setup, second):
        found = _list_es2_cells(setup, "demo.graphml", setup["kb_hash"], graph_root=env.tmp_path / "graphs")
        assert found["status"][SIGNAL_ID]["delineation"] == "checking"
    settle()
    for setup in (env.setup, second):
        found = _list_es2_cells(setup, "demo.graphml", setup["kb_hash"], graph_root=env.tmp_path / "graphs")
        assert found["status"][SIGNAL_ID]["delineation"] == "outdated"
    assert probe.worker_calls() == 1


def test_a_changed_fs_or_lead_order_misses_the_memo(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_delineation import delineate_to_cache
    from app.evaluation_job import _signal_identity
    from evaluation.ground_truth import expert_fiducials

    probe = Probe(env, monkeypatch)
    waveform, fs, leads = _signal_identity(SIGNAL_ID, env.tmp_path / "signals", env.tmp_path / "uploaded")
    block, expert_hash = expert_fiducials(env.label.parent)
    states: dict = {}

    def call(*, fs_value: int, lead_order: list[str]):
        return delineate_to_cache(
            manifest=env.setup, strategy="GroundTruthLudb", signal_id=SIGNAL_ID,
            signal_root=env.tmp_path / "signals", uploaded_root=env.tmp_path / "uploaded",
            waveform=waveform, fs=fs_value, leads=lead_order, expert_block=block,
            expert_hash=expert_hash, keyed_expert_hash=expert_hash, fresh_cache=True, states=states,
        )

    first = call(fs_value=fs, lead_order=leads)
    again = call(fs_value=fs, lead_order=leads)
    assert first.cache is again.cache
    assert len(probe.threads) == 1
    assert call(fs_value=fs + 1, lead_order=leads).cache is not first.cache
    assert call(fs_value=fs, lead_order=list(reversed(leads))).cache is not first.cache
    assert len(probe.threads) == 3


# --- concurrency ------------------------------------------------------------------


def test_the_check_and_a_failing_lead_on_the_shared_instance_do_not_mix(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from delineation.delineation_models import neurokit_base
    from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator
    from delineation.delineation_utils import EXPERT_BLOCK_KEY
    from symptom_detection.delineation_runtime import get_delineator

    instance, _name = get_delineator("GroundTruthLudb")
    inner = GroundTruthLudbDelineator._features_from_label
    inner_params = GroundTruthLudbDelineator.get_ecg_parameters
    barrier = threading.Barrier(2, timeout=20)
    gate = {"on": False}

    def meet(self, signal, *args, **kwargs):
        tagged = (signal.get("metadata") or {}).get("tag") == "failing"
        if gate["on"] and (tagged or threading.current_thread().name.startswith(WORKER)):
            barrier.wait()
        return inner(self, signal, *args, **kwargs)

    def failing_lead(self, signal):
        """The wave pass of one call fails V1, through the per-call set the base class uses."""
        if (signal.get("metadata") or {}).get("tag") != "failing":
            return inner_params(self, signal)
        failed: set[str] = set()
        token = neurokit_base._FAILED_LEADS.set(failed)
        try:
            clean, features, _none = inner_params(self, signal)
            neurokit_base._note_failed_lead("V1")
            return clean, features, set(failed)
        finally:
            neurokit_base._FAILED_LEADS.reset(token)

    monkeypatch.setattr(GroundTruthLudbDelineator, "_features_from_label", meet)
    monkeypatch.setattr(GroundTruthLudbDelineator, "get_ecg_parameters", failing_lead)

    def other_signal() -> dict:
        matrix = np.zeros((12, N), dtype=np.float32)
        matrix[:, 80] = 1.0
        return {
            "sampling_rate": 500,
            "channels": {lead: matrix[i] for i, lead in enumerate(LEADS)},
            "metadata": {
                "dataset": "ludb", "record_id": "96", "source_path": str(env.label.parent / "signal.npy"),
                "window_start_sample": 0, EXPERT_BLOCK_KEY: _block(70), "tag": "failing",
            },
        }

    alone = instance.delineate(other_signal())[0]["metadata"]["lead_status"]
    assert alone["V1"] == "failed"
    # The label gets a cosmetic edit and the check delineates while the other thread does too.
    block = _block()
    block["II"] = {**block["II"], "P_onsets": []}
    _set_label(env, block)
    gate["on"] = True
    box: dict = {}

    def other() -> None:
        box["status"] = instance.delineate(other_signal())[0]["metadata"]["lead_status"]

    thread = threading.Thread(target=other, name="job-thread")
    assert row(cells(env))["delineation"] == "checking"
    thread.start()
    thread.join(30)
    settle()
    assert box["status"] == alone
    # The check's output equals the stored one: the failing lead did not leak into it.
    assert row(cells(env))["delineation"] == "done"


def test_two_blocks_on_the_shared_instance_each_reach_only_their_own_output(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_delineation import delineate_to_cache
    from app.evaluation_job import _signal_identity
    from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator
    from evaluation.ground_truth import expert_fiducials
    from symptom_detection.delineation_runtime import get_delineator

    instance, _name = get_delineator("GroundTruthLudb")
    before = dict(vars(instance))
    other = _write_ludb(env.datasets, _block(75), name="97")
    with open(env.datasets / "ludb" / "records.csv", "a", encoding="utf-8") as handle:
        handle.write("97\n")
    inner = GroundTruthLudbDelineator._features_from_label
    barrier = threading.Barrier(2, timeout=20)
    armed = {"on": False}

    def meet(self, *args, **kwargs):
        if armed["on"]:
            barrier.wait()
        return inner(self, *args, **kwargs)

    monkeypatch.setattr(GroundTruthLudbDelineator, "_features_from_label", meet)
    other_id = "dataset:ludb/97"
    waveform, fs, leads = _signal_identity(other_id, env.tmp_path / "signals", env.tmp_path / "uploaded")
    block_b, hash_b = expert_fiducials(other.parent)
    box: dict = {}

    def job() -> None:
        box["job"] = delineate_to_cache(
            manifest=env.setup, strategy="GroundTruthLudb", signal_id=other_id,
            signal_root=env.tmp_path / "signals", uploaded_root=env.tmp_path / "uploaded",
            waveform=waveform, fs=fs, leads=leads, expert_block=block_b, expert_hash=hash_b,
            keyed_expert_hash=hash_b, fresh_cache=True,
        )

    _set_label(env, _block(71))
    armed["on"] = True
    thread = threading.Thread(target=job, name="job-thread")
    thread.start()
    assert row(cells(env))["delineation"] == "checking"
    thread.join(30)
    settle()
    armed["on"] = False
    assert box["job"].early is None
    from app.evaluation_delineation import wrap_delineation_output

    assert _onsets(wrap_delineation_output(box["job"], env.setup, "GroundTruthLudb")) == [75]
    # The check ran on block A: its answer is outdated because A moved the onset to 71.
    assert row(cells(env))["delineation"] == "outdated"
    assert vars(instance) == before


# --- robustness ------------------------------------------------------------------


def test_a_hung_check_times_out_and_reopening_queues_it_again(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks, "DEADLINE_SECONDS", 0.3)
    probe = Probe(env, monkeypatch)
    probe.gate = threading.Event()
    _set_label(env, _block(71))
    assert row(cells(env))["delineation"] == "checking"
    assert probe.entered.wait(10)
    time.sleep(0.5)
    listed = cells(env)
    assert row(listed)["delineation"] == "unavailable"
    assert listed["notes"][SIGNAL_ID]["delineation"] == "unavailable: check timed out"
    assert checks.POOL.abandoned() == 1
    # A timeout is not remembered. The next look queues the check again.
    probe.gate.set()
    probe.entered.clear()
    assert row(cells(env))["delineation"] == "checking"
    settle()
    assert row(cells(env))["delineation"] == "outdated"


def test_new_checks_stop_after_two_abandoned_threads(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks, "DEADLINE_SECONDS", 0.2)
    probe = Probe(env, monkeypatch)
    probe.gate = threading.Event()
    try:
        for edit in (71, 72):
            _set_label(env, _block(edit))
            probe.entered.clear()
            assert row(cells(env))["delineation"] == "checking"
            assert probe.entered.wait(10)
            time.sleep(0.4)
            assert row(cells(env))["delineation"] == "unavailable"
        assert checks.POOL.abandoned() == 2
        _set_label(env, _block(73))
        listed = cells(env)
        assert row(listed)["delineation"] == "unavailable"
        assert "too many checks timed out" in listed["notes"][SIGNAL_ID]["delineation"]
    finally:
        probe.gate.set()


def test_a_full_queue_is_unavailable(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks, "QUEUE_CAP", 0)
    probe = Probe(env, monkeypatch)
    _set_label(env, _block(71))
    listed = cells(env)
    assert row(listed)["delineation"] == "unavailable"
    assert listed["notes"][SIGNAL_ID]["delineation"] == "unavailable: check queue is full"
    assert probe.threads == []


def test_a_locked_label_is_unavailable_and_retried_after_the_back_off(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.evaluation_delineation as delineation
    from evaluation.ground_truth import ExpertFiducialsError

    monkeypatch.setattr(checks, "BACKOFF_SECONDS", 0.4)
    real = delineation.expert_fiducials
    calls = {"n": 0}

    def locked(path):
        calls["n"] += 1
        if calls["n"] == 1:
            try:
                raise PermissionError("sharing violation")
            except PermissionError as cause:
                raise ExpertFiducialsError("label.json could not be read") from cause
        return real(path)

    monkeypatch.setattr(delineation, "expert_fiducials", locked)
    probe = Probe(env, monkeypatch)
    _set_label(env, _block(71))
    assert row(cells(env))["delineation"] == "checking"
    settle()
    first = cells(env)
    assert row(first)["delineation"] == "unavailable"
    assert "locked" in first["notes"][SIGNAL_ID]["delineation"]
    seen = calls["n"]
    # Inside the back-off window nothing is queued again.
    assert row(cells(env))["delineation"] == "unavailable"
    assert calls["n"] == seen and checks.POOL.pending() == 0
    time.sleep(0.6)
    assert row(cells(env))["delineation"] == "checking"
    settle()
    assert row(cells(env))["delineation"] == "outdated"
    assert probe.worker_calls() >= 1


def test_a_label_edited_during_the_check_is_not_remembered(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks, "BACKOFF_SECONDS", 0.2)
    probe = Probe(env, monkeypatch)
    edits = {"n": 0}

    def edit_once() -> None:
        edits["n"] += 1
        if edits["n"] == 1:
            _set_label(env, _block(72))

    probe.on_worker = edit_once
    _set_label(env, _block(71))
    assert row(cells(env))["delineation"] == "checking"
    settle()
    # The first answer was dropped for a back-off, not remembered.
    assert not checks.POOL._outcomes
    held = [outcome for _until, outcome in checks.POOL._backoff.values()]
    assert [(item.state, item.reason, item.transient) for item in held] == [
        ("unavailable", "labels changed during the check", True)
    ]
    # The labels on disk are now block 72, which is a new key: the next look asks again for those.
    assert row(cells(env))["delineation"] == "checking"
    settle()
    final = cells(env)
    assert row(final)["delineation"] == "outdated"
    assert len(checks.POOL._outcomes) == 1
    assert _onsets(env.delineation_output()) == [70]


def test_an_unreadable_label_error_is_remembered(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.evaluation_delineation as delineation
    from evaluation.ground_truth import ExpertFiducialsError

    calls = {"n": 0}

    def broken(path):
        calls["n"] += 1
        raise ExpertFiducialsError("label.json is not JSON")

    monkeypatch.setattr(delineation, "expert_fiducials", broken)
    _set_label(env, _block(71))
    assert row(cells(env))["delineation"] == "checking"
    settle()
    listed = cells(env)
    assert listed["notes"][SIGNAL_ID]["delineation"] == "unavailable: check could not delineate (label.json is not JSON)"
    assert row(listed)["delineation"] == "unavailable"
    seen = calls["n"]
    assert row(cells(env))["delineation"] == "unavailable"
    assert calls["n"] == seen
    assert len(checks.POOL._outcomes) == 1


def test_the_cli_waits_for_the_check_inline(env: _Env) -> None:
    from app.evaluation_job import show_public_evaluation

    attempt = _selected_result(env)
    _set_label(env, _block(71))
    shown = show_public_evaluation(str(attempt), wait_for_checks=True)
    assert shown["cell_status"]["delineation"] == "outdated"
    assert shown["notes"]["delineation"] == FIDUCIALS_NOTE
    assert checks.POOL.pending() == 0


# --- no writes, no key changes ----------------------------------------------------


def test_the_check_writes_nothing_and_changes_no_key(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.reasoning_cache import REASONING_CACHE_VERSION
    from symptom_detection.delineation_cache import CACHE

    _set_label(env, _block(71))
    before_tree = _tree_digest(env.tmp_path)
    before_cache = {key: id(value) for key, value in CACHE.items()}
    result_bytes = _selected_result(env).read_bytes()
    cells(env)
    settle()
    assert row(cells(env))["delineation"] == "outdated"
    assert _tree_digest(env.tmp_path) == before_tree
    assert {key: id(value) for key, value in CACHE.items()} == before_cache
    assert _selected_result(env).read_bytes() == result_bytes
    assert REASONING_CACHE_VERSION == 3


def test_the_status_key_is_the_key_a_run_stores(env: _Env) -> None:
    from app.experiment_run import delineation_keys_for

    deps, recorded = env.stage_keys[0]
    stored = env.delineation_output()
    rebuilt = delineation_keys_for(
        env.setup,
        waveform_digest=stored["waveform_digest"],
        fs=500,
        lead_order=LEADS,
        expert_fiducial_hash=deps["expert_fiducial_hash"],
    )
    assert rebuilt == recorded


def test_a_diagnosis_edit_does_not_start_a_check(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    probe = Probe(env, monkeypatch)
    _set_label(env, _block(), diagnoses=[{"id": "1", "label": "Other"}])
    listed = cells(env)
    assert row(listed)["delineation"] == "done"
    assert row(listed)["scores"] == "done"
    assert probe.threads == [] and checks.POOL.pending() == 0
