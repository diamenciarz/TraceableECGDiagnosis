"""``cache clear --legacy`` deletes only reasoning entries it positively identifies as V8/V9 (STA-277 follow-up).

Mike's probe: a 30-day-old V10 report (a paid run) was removed because its inputs are
not "complete" for the app reasoning key. A V10, newer or unknown entry must survive.
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

import pytest

from app import cache_cli, context_tabs_cache, patient_assignment_cache, reasoning_cache
from app.cache_keys import APP_REASONING_INPUT_FIELDS, is_complete_inputs
from ecgpipeline import cli
from evaluation.plan import V10_REASONING_KEY_FIELDS

OLD_DAYS = 40


@pytest.fixture()
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "reasoning"
    root.mkdir()
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", root)
    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", tmp_path / "assignment")
    monkeypatch.setattr(context_tabs_cache, "CACHE_DIR", tmp_path / "tabs")
    monkeypatch.setattr(cache_cli, "SESSION_PATH", tmp_path / "session.json")
    return root


def _write(root: Path, name: str, payload: dict, *, age_days: float = OLD_DAYS) -> Path:
    path = root / name
    path.write_bytes(pickle.dumps(payload))
    path.with_suffix(".json").write_text("{}", encoding="utf-8")
    stamp = time.time() - age_days * 86400
    os.utime(path, (stamp, stamp))
    return path


def _v10_inputs() -> dict[str, str]:
    inputs = {field: "x" for field in V10_REASONING_KEY_FIELDS}
    inputs["mapped_context_only"] = "true"
    return inputs


def _v10(**extra) -> dict:
    return {"inputs": _v10_inputs(), "cache_version": reasoning_cache.REASONING_CACHE_VERSION, "diagnoses": [], **extra}


def _app_entry(agent: str, *, complete: bool) -> dict:
    inputs = {field: "x" for field in APP_REASONING_INPUT_FIELDS}
    if not complete:
        inputs.pop("annotations_hash")
        inputs.pop("labels_digest", None)
    return {
        "inputs": inputs,
        "cache_version": reasoning_cache.REASONING_CACHE_VERSION,
        "agent_version": agent,
        "diagnoses": [],
    }


def test_probe_v10_inputs_are_not_complete_but_survive(cache_dir: Path) -> None:
    inputs = _v10_inputs()
    assert not is_complete_inputs("reasoning_results", inputs)  # the old rule called this legacy
    path = _write(cache_dir, "rk1_probe.pkl", _v10(agent_name="V10"))
    assert reasoning_cache._read_reasoning_pickle(path) is not None
    assert cache_cli._clear_legacy_reasoning(30) == []
    assert path.exists()
    assert path.with_suffix(".json").exists()


def test_cli_clear_legacy_keeps_v10(cache_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(cache_dir, "rk1_probe.pkl", _v10(agent_name="V10"))
    assert cli.main(["cache", "clear", "--legacy", "--days", "30"]) == 0
    assert "removed 0" in capsys.readouterr().out
    assert path.exists()


@pytest.mark.parametrize(
    "payload",
    [
        {**_app_entry("V11", complete=False)},
        {**_app_entry("", complete=False)},
        {**_app_entry("V10", complete=False)},
        {"inputs": {}, "cache_version": reasoning_cache.REASONING_CACHE_VERSION + 1, "agent_version": "V8"},
        {"inputs": "not a dict", "cache_version": reasoning_cache.REASONING_CACHE_VERSION, "agent_version": "V9"},
    ],
    ids=["v11", "no-agent-current-version", "v10-agent-app-shape", "newer-cache-version", "inputs-not-dict"],
)
def test_unknown_or_newer_entries_survive(cache_dir: Path, payload: dict) -> None:
    path = _write(cache_dir, "rk_unknown.pkl", payload)
    assert cache_cli._clear_legacy_reasoning(30) == []
    assert path.exists()


def test_unreadable_pickle_survives(cache_dir: Path) -> None:
    path = cache_dir / "rk_broken.pkl"
    path.write_bytes(b"not a pickle")
    os.utime(path, (time.time() - OLD_DAYS * 86400,) * 2)
    assert cache_cli._clear_legacy_reasoning(30) == []
    assert path.exists()


def test_complete_current_app_entry_survives(cache_dir: Path) -> None:
    path = _write(cache_dir, "rk_v9_current.pkl", _app_entry("V9", complete=True))
    assert cache_cli._clear_legacy_reasoning(30) == []
    assert path.exists()


@pytest.mark.parametrize("agent", ["V8", "V9"])
def test_old_genuine_v8_v9_entry_is_removed_with_its_sidecar(cache_dir: Path, agent: str) -> None:
    path = _write(cache_dir, f"rk_{agent}.pkl", _app_entry(agent, complete=False))
    assert cache_cli._clear_legacy_reasoning(30) == [str(path)]
    assert not path.exists()
    assert not path.with_suffix(".json").exists()


def test_old_pickle_without_agent_and_older_cache_version_reads_as_v8_and_is_removed(cache_dir: Path) -> None:
    payload = {"cache_version": 1, "diagnoses": []}  # no inputs key at all
    path = _write(cache_dir, "rk_pre_agent.pkl", payload)
    assert cache_cli._clear_legacy_reasoning(30) == [str(path)]
    assert not path.exists()


def test_young_v8_entry_survives(cache_dir: Path) -> None:
    path = _write(cache_dir, "rk_young.pkl", _app_entry("V8", complete=False), age_days=2)
    assert cache_cli._clear_legacy_reasoning(30) == []
    assert path.exists()


def test_cli_clear_legacy_removes_v8_keeps_v10(cache_dir: Path) -> None:
    old = _write(cache_dir, "rk_v8.pkl", _app_entry("V8", complete=False))
    keep = _write(cache_dir, "rk_v10.pkl", _v10(agent_version="V10"))
    assert cli.main(["cache", "clear", "--legacy", "--days", "30"]) == 0
    assert not old.exists()
    assert keep.exists()


def test_dry_run_plan_does_not_count_v10_or_unknown_as_legacy(cache_dir: Path) -> None:
    _write(cache_dir, "rk_v10.pkl", _v10(agent_name="V10"))
    _write(cache_dir, "rk_v11.pkl", _app_entry("V11", complete=False))
    _write(cache_dir, "rk_v8.pkl", _app_entry("V8", complete=False))
    report = cache_cli.plan_rekey()
    counts = report["caches"]["reasoning_results"]
    assert counts["legacy"] == 1
    assert counts["kept"] == 2
    statuses = {Path(item["path"]).name: item["status"] for item in report["items"]}
    assert statuses == {"rk_v10.pkl": "kept", "rk_v11.pkl": "kept", "rk_v8.pkl": "legacy"}
    assert cache_cli.rekey(apply=False)["legacy"] == 1
