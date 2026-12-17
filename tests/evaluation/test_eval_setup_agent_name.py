"""Evaluation passes the setup manifest's reasoning agent to compute_reasoning, not a hard-coded V8."""

from __future__ import annotations

from tests.evaluation.test_sta364_no_qrs_job import _confirm, _job, _jobs, _write_named  # noqa: F401


def test_reasoning_step_uses_setup_reasoning_version(_jobs, monkeypatch) -> None:
    tmp_path, datasets, _delineator = _jobs
    (datasets / "synth").mkdir(parents=True, exist_ok=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nbeat\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    signal_id = _write_named(datasets, "beat", flat=False)
    seen: list[str] = []

    def fake_reasoning(**kwargs):
        seen.append(kwargs["agent_name"])
        return {
            "status": "complete",
            "report": "",
            "log": {"report": []},
            "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        }

    monkeypatch.setattr("app.evaluation_job.compute_reasoning", fake_reasoning)
    manifest = _confirm(tmp_path, datasets, [signal_id], reasoning=True)
    assert manifest["agents"]["reasoning"]["version"] == "V9"
    cells = [
        {"signal_id": signal_id, "step": step}
        for step in ("delineation", "rules", "scores", "reasoning")
    ]
    _job(manifest, cells, tmp_path=tmp_path, datasets=datasets)
    assert seen == ["V9"]
