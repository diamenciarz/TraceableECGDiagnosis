"""STA-392: one delineation producer, split in two, for the run and for the status check.

The goldens were written by the producer closure on master before the split. The
run path through ``delineate_to_cache`` and ``wrap_delineation_output`` must give
the same outputs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from ecgpipeline.content_hash import BEAT_POLICY
from tests.evaluation.test_sta291_expert_fiducials import _Env as GtEnv
from tests.evaluation.test_sta364_no_qrs_job import _confirm, _job, _SwitchingDelineator, _write_named
from tests.evaluation.test_sta375_foundation import _isolate, _worker



@pytest.fixture(autouse=True)
def _fresh_cache():
    from symptom_detection.delineation_cache import CACHE, _SIGNAL_FOR_KEY

    CACHE.clear()
    _SIGNAL_FOR_KEY.clear()
    yield
    CACHE.clear()
    _SIGNAL_FOR_KEY.clear()


GOLDEN = Path(__file__).parent / "goldens" / "sta392_delineation_outputs.json"
# These describe the machine that built the setup, not the delineation.
MACHINE_FIELDS = ("delineator_identity", "package_version")


class _EmptyDelineator(_SwitchingDelineator):
    """A delineator that finds nothing on a signal that is not flat."""

    def delineate(self, signal):
        cleaned, _beats = super().delineate(signal)
        cleaned["metadata"].pop("delineation_status", None)
        return cleaned, []


def _output_of(row: dict) -> dict:
    stored = json.loads((Path(row["folder"]) / "result.json").read_text(encoding="utf-8"))
    output = dict(stored["result"]["stages"]["delineation"]["output"])
    for name in MACHINE_FIELDS:
        output.pop(name, None)
    return output


def _dwt_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delineator, record: str, flat: bool) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _worker())
    monkeypatch.setattr(
        "symptom_detection.delineation_runtime.get_delineator",
        lambda name=None: (delineator, name or "NeurokitDwt"),
    )
    from symptom_detection.delineation_cache import CACHE

    CACHE.clear()
    (datasets / "synth").mkdir(parents=True, exist_ok=True)
    (datasets / "synth" / "records.csv").write_text(f"record_id\n{record}\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    signal_id = _write_named(datasets, record, flat=flat)
    manifest = _confirm(tmp_path, datasets, [signal_id], reasoning=False)
    outcome = _job(manifest, [{"signal_id": signal_id, "step": "delineation"}], tmp_path=tmp_path, datasets=datasets)
    return _output_of(outcome["tests"][0])


def _collect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, dict]:
    cases: dict[str, dict] = {}
    for name, folder, delineator, record in (
        ("dwt_complete", "a", _SwitchingDelineator(), "beat"),
        ("dwt_no_qrs", "b", _SwitchingDelineator(), "noqrs"),
        ("dwt_uncovered_span", "c", _EmptyDelineator(), "beat"),
    ):
        with monkeypatch.context() as local:
            cases[name] = _dwt_case(tmp_path / folder, local, delineator, record, False)
    (tmp_path / "d").mkdir(parents=True, exist_ok=True)
    env = GtEnv(tmp_path / "d", monkeypatch, "GroundTruthLudb")
    assert env.run()["status"] == "complete"
    output = dict(env.delineation_output())
    for name in MACHINE_FIELDS:
        output.pop(name, None)
    cases["gt_complete"] = output
    return json.loads(json.dumps(cases, sort_keys=True))


def test_the_run_path_matches_the_producer_on_master(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = _collect(tmp_path, monkeypatch)
    dump = os.environ.get("STA392_DUMP")
    if dump:
        Path(dump).write_text(json.dumps(found, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert found["dwt_no_qrs"]["status"] == "not_evaluable"
    assert found["dwt_no_qrs"]["beat_policy"] == BEAT_POLICY
    assert "non-flat span uncovered" in found["dwt_uncovered_span"]["reason"]
    assert found["dwt_uncovered_span"]["status"] == "incomplete"
    assert found == golden


def _stub_cache(*, stamped: str, uncovered: list | None = None):
    class Cache:
        stamped_strategy = stamped
        covered_ranges = [(0, 10)]
        inference_reason = ""

        def uncovered(self, start, end):
            return list(uncovered or [])

    return Cache()


def _delineated(cache, strategy: str, *, flat: bool = False, **extra):
    from app.evaluation_delineation import Delineated

    channels = {"II": np.zeros(100, dtype=np.float32) if flat else np.linspace(0, 1, 100, dtype=np.float32)}
    return Delineated(
        cache=cache,
        package_version="1.2.3",
        openecg_actual=extra.get("openecg_actual"),
        live=extra.get("live"),
        frozen={"digest": "d"},
        signal_id="dataset:synth/rec",
        waveform="wave",
        fs=500,
        leads=("II",),
        n_samples=100,
        channels=channels,
    )


def test_an_openecg_stamp_refusal_and_the_uncovered_span_keep_master_outputs() -> None:
    from app.evaluation_delineation import wrap_delineation_output

    manifest = {"delineator": {"strategy": "OpenEcg"}}
    refused = wrap_delineation_output(_delineated(_stub_cache(stamped="Fallback"), "OpenEcg"), manifest, "OpenEcg")
    assert refused == {
        "status": "incomplete",
        "incomplete": True,
        "reason": "OpenECG used-strategy stamp is missing or is a fallback",
        "strategy": "OpenEcg",
        "used_strategy": "Fallback",
        "fs": 500,
        "lead_order": ["II"],
        "waveform_digest": "wave",
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
    }
    uncovered = wrap_delineation_output(
        _delineated(_stub_cache(stamped="", uncovered=[(0, 50)]), "NeurokitDwt"),
        {"delineator": {"strategy": "NeurokitDwt"}},
        "NeurokitDwt",
    )
    assert uncovered == {
        "status": "incomplete",
        "incomplete": True,
        "reason": "delineator left a non-flat span uncovered",
        "strategy": "NeurokitDwt",
        "fs": 500,
        "lead_order": ["II"],
        "waveform_digest": "wave",
        "coverage": [[0, 10]],
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
    }


def test_an_unverified_openecg_pin_is_refused_before_any_load() -> None:
    from app.evaluation_delineation import delineate_to_cache

    refused = delineate_to_cache(
        manifest={"delineator": {"strategy": "OpenEcg", "provenance": {}}},
        strategy="OpenEcg",
        signal_id="dataset:synth/rec",
        signal_root=Path("."),
        uploaded_root=Path("."),
        waveform="wave",
        fs=500,
        leads=["II"],
        expert_block=None,
        expert_hash=None,
        keyed_expert_hash=None,
        fresh_cache=True,
    )
    assert refused.cache is None
    assert refused.early == {
        "status": "incomplete",
        "incomplete": True,
        "reason": "OpenECG provenance is not verified",
        "strategy": "OpenEcg",
        "status_name": "unverified",
        "usage": {"usd": None, "calls": None, "usd_known": False},
    }
