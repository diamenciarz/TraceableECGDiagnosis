"""STA-342: zero-call load of data/demo/E and KB-hash refusal."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ecgpipeline.demo_fixture import (
    EXPECTED_KB_HASH,
    DemoFixtureError,
    expected_kb_hash,
    fixture_dir,
    load_demo_fixture,
    load_meta,
)
from ecgpipeline.paths import REPO_ROOT

FIXTURE = fixture_dir()


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def test_fixture_meta_matches_readme_constants() -> None:
    meta = load_meta()
    assert meta["kb_hash"] == EXPECTED_KB_HASH
    assert expected_kb_hash() == EXPECTED_KB_HASH
    assert meta["kb_file_sha256"] == (
        "86d01690212355bc009861ec0a67c00cdd8ea492d5544a099e9d3c4d3985edc7"
    )
    assert meta["commit"].startswith("7030be6")
    assert (FIXTURE / "uploaded" / "Demo_patient_E" / "ecg_2026-11-02_1144" / "signal.npy").is_file()
    assert (FIXTURE / "generated" / "reasoning_runs").is_dir()
    report = (
        FIXTURE
        / "generated"
        / "reasoning_runs"
        / "run_20261028_175641_sex_enum"
        / "uploaded"
        / "Demo_patient_E"
        / "ecg_2026-11-02_1144-run-d4cd9032"
        / "V8"
        / "report.json"
    )
    assert report.is_file()
    body = json.loads(report.read_text(encoding="utf-8"))
    assert isinstance(body.get("sections"), list)
    assert "API_KEY" not in os.environ


def test_load_copies_into_temp_stores_without_api_key(tmp_path: Path) -> None:
    uploaded = tmp_path / "uploaded"
    generated = tmp_path / "generated"
    # Seed an unrelated patient so upsert merges rather than creating the file alone.
    uploaded.mkdir(parents=True)
    (uploaded / "patients.json").write_text(
        json.dumps({"schema_version": 1, "patients": [{"id": "other", "name": "Other", "kind": "user", "signal_ids": [], "documents": []}]}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    result = load_demo_fixture(
        active_kb_hash=EXPECTED_KB_HASH,
        uploaded_root=uploaded,
        generated_root=generated,
        repo_root=REPO_ROOT,
    )
    assert result["kb_hash"] == EXPECTED_KB_HASH
    assert result["patient_id"] == "Demo_patient_E"
    assert result["uploaded_files"] > 0
    assert result["generated_files"] > 0
    assert (uploaded / "Demo_patient_E" / "ecg_2026-11-02_1144" / "signal.npy").is_file()
    assert (uploaded / "documents" / "demo-e-01-gp-referral-letter.txt").is_file()
    registry = json.loads((uploaded / "patients.json").read_text(encoding="utf-8"))
    ids = {row["id"] for row in registry["patients"]}
    assert ids == {"other", "Demo_patient_E"}
    picks = json.loads(
        (generated / "mapping_reviews" / "Demo_patient_E" / "picks.json").read_text(encoding="utf-8")
    )
    assert any(
        row.get("node_name") == "days_since_prior_mi" and row.get("value") == 24 for row in picks
    )
    run_dir = (
        generated
        / "reasoning_runs"
        / "run_20261028_175641_sex_enum"
        / "uploaded"
        / "Demo_patient_E"
        / "ecg_2026-11-02_1144-run-d4cd9032"
        / "V8"
    )
    assert (run_dir / "report.json").is_file()
    assert (run_dir / "kb_hash.txt").read_text(encoding="utf-8").strip() == EXPECTED_KB_HASH
    assert "API_KEY" not in os.environ


def test_load_refuses_on_kb_hash_mismatch(tmp_path: Path) -> None:
    with pytest.raises(DemoFixtureError, match="does not match demo fixture"):
        load_demo_fixture(
            active_kb_hash="kb1:deadbeefdeadbeef",
            uploaded_root=tmp_path / "uploaded",
            generated_root=tmp_path / "generated",
            repo_root=REPO_ROOT,
        )
    assert not (tmp_path / "uploaded").exists()
    assert not (tmp_path / "generated").exists()
