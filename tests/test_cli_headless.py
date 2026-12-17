"""Headless CLI commands call viewer services and stay quiet when the UI is absent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from app.config import settings
from ecgpipeline import cli


@pytest.fixture(autouse=True)
def settings_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    graph = tmp_path / "graphs"
    signal = tmp_path / "signals"
    uploaded = tmp_path / "uploaded"
    for path in (graph, signal, uploaded):
        path.mkdir()
    monkeypatch.setattr(settings, "graph_root", graph)
    monkeypatch.setattr(settings, "signal_root", signal)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    return graph, signal, uploaded


def test_kb_start_passes_flags_and_prints_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}

    def fake_start(agent: str, **kwargs: object) -> dict[str, object]:
        seen["agent"] = agent
        seen["kwargs"] = kwargs
        return {"id": "run-1", "status": "running", "agent": agent}

    monkeypatch.setattr("app.builder_service.start_builder_run", fake_start)
    code = cli.main(
        [
            "kb",
            "start",
            "--agent",
            "V4",
            "--source",
            "Edition:v1",
            "--source-note",
            "Edition:v1=keep the table",
            "--prompt",
            "build it",
            "--fork-from",
            "parent",
            "--continue-from",
            "",
            "--graph",
            "parent/Graph.graphml",
            "--json",
        ]
    )
    assert code == 0
    assert seen["agent"] == "V4"
    assert seen["kwargs"] == {
        "fork_from": "parent",
        "continue_from": "",
        "graph_path": "parent/Graph.graphml",
        "sources": [{"name": "Edition", "version": "v1"}],
        "user_prompt": "build it",
        "source_notes": {"Edition": {"v1": "keep the table"}},
    }
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "run-1"

    def fake_plain(agent: str, **kwargs: object) -> dict[str, str]:
        seen["plain_sources"] = kwargs.get("sources")
        seen["plain_notes"] = kwargs.get("source_notes")
        return {"id": "run-2", "status": "running"}

    monkeypatch.setattr("app.builder_service.start_builder_run", fake_plain)
    assert cli.main(["kb", "start", "--agent", "V4"]) == 0
    assert seen["plain_sources"] is None
    assert seen["plain_notes"] is None
    assert capsys.readouterr().out.strip() == "run-2"


def test_kb_start_http_exception_is_one_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_start(*_args: object, **_kwargs: object) -> dict[str, str]:
        raise HTTPException(status_code=409, detail="A graph builder run is already in progress: run-1")

    monkeypatch.setattr("app.builder_service.start_builder_run", fake_start)
    code = cli.main(["kb", "start", "--agent", "V4", "--json"])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err.strip() == "A graph builder run is already in progress: run-1"
    assert "Traceback" not in captured.err


def test_http_exception_dict_detail_uses_the_message(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_start(*_args: object, **_kwargs: object) -> dict[str, str]:
        raise HTTPException(status_code=409, detail={"code": "toc_required", "message": "Add headings first."})

    monkeypatch.setattr("app.extractor_service.start_run", fake_start)
    code = cli.main(["sources", "extract", "pkg", "--json"])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err.strip() == "Add headings first."
    assert "Traceback" not in captured.err


def test_kb_start_wait_polls_until_the_run_ends(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    def fake_start(*_args: object, **_kwargs: object) -> dict[str, str]:
        return {"id": "run-9", "status": "running"}

    def fake_status(run_id: str) -> dict[str, str]:
        calls.append(run_id)
        return {"id": run_id, "status": "completed"}

    monkeypatch.setattr("app.builder_service.start_builder_run", fake_start)
    monkeypatch.setattr("app.builder_service.builder_run_status", fake_status)
    monkeypatch.setattr("ecgpipeline.cli_app._pause", lambda _seconds: None)
    assert cli.main(["kb", "start", "--agent", "V4", "--wait", "--json"]) == 0
    assert calls == ["run-9"]
    assert json.loads(capsys.readouterr().out)["status"] == "completed"


def test_kb_start_wait_failed_run_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "app.builder_service.start_builder_run",
        lambda *_args, **_kwargs: {"id": "run-9", "status": "running"},
    )
    monkeypatch.setattr(
        "app.builder_service.builder_run_status",
        lambda run_id: {"id": run_id, "status": "failed", "error": "agent crashed"},
    )
    monkeypatch.setattr("ecgpipeline.cli_app._pause", lambda _seconds: None)
    code = cli.main(["kb", "start", "--agent", "V4", "--wait"])
    captured = capsys.readouterr()
    assert code == 1
    assert "run-9 failed" in captured.out
    assert captured.err.strip() == "agent crashed"
    assert "Traceback" not in captured.err


def test_kb_fork_continue_stop_abandon_status_list_compare(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}

    def fake_fork(**kwargs: object) -> dict[str, str]:
        seen["fork"] = kwargs
        return {"id": "forked", "status": "forked"}

    def fake_continue(run_id: str, **kwargs: object) -> dict[str, str]:
        seen["continue"] = (run_id, kwargs)
        return {"id": run_id, "status": "running"}

    def fake_stop(run_id: str, mode: str = "checkpoint") -> dict[str, str]:
        seen["stop"] = (run_id, mode)
        return {"id": run_id, "status": "stopping", "stop_mode": mode}

    def fake_abandon(run_id: str) -> dict[str, str]:
        seen["abandon"] = run_id
        return {"id": run_id, "status": "stopped"}

    def fake_status(run_id: str) -> dict[str, str]:
        seen["status"] = run_id
        return {"id": run_id, "status": "completed", "api_key": "secret-value"}

    def fake_list() -> dict[str, object]:
        seen["list"] = True
        return {"runs": [{"id": "run-1", "status": "completed", "agent_name": "V4"}]}

    def fake_compare(path_a: str, path_b: str) -> dict[str, object]:
        seen["compare"] = (path_a, path_b)
        return {
            "graphs": [path_a, path_b],
            "summary": {
                "diagnosis_overlap": {"value": 0.5, "explanation": "1 matched diagnoses out of 2 in the union."},
                "rule_agreement": {"value": None, "explanation": "No paired rules on matched diagnoses."},
                "threshold_agreement": {"value": None, "explanation": "No shared numeric cut-offs on matched rules."},
                "citation_overlap": {"value": None, "explanation": "Neither knowledge base cites a quote passage."},
                "patient_agreement": {
                    "value": None,
                    "explanation": "Patient agreement stays empty until an evaluation test set is chosen.",
                },
            },
        }

    monkeypatch.setattr("app.builder_service.fork_builder_run", fake_fork)
    monkeypatch.setattr("app.builder_service.continue_builder_run", fake_continue)
    monkeypatch.setattr("app.builder_service.stop_builder_run", fake_stop)
    monkeypatch.setattr("app.builder_service.abandon_builder_run", fake_abandon)
    monkeypatch.setattr("app.builder_service.builder_run_status", fake_status)
    monkeypatch.setattr("app.builder_service.list_builder_runs", fake_list)
    monkeypatch.setattr("app.builder_service.compare_builder_graphs", fake_compare)

    assert cli.main(["kb", "fork", "--graph", "parent", "--agent", "V4", "--prompt-file", __file__, "--json"]) == 0
    fork_kwargs = seen["fork"]
    assert isinstance(fork_kwargs, dict)
    assert fork_kwargs["graph_path"] == "parent"
    assert fork_kwargs["agent"] == "V4"
    assert "Headless CLI" in str(fork_kwargs["user_prompt"])
    assert json.loads(capsys.readouterr().out)["id"] == "forked"

    assert cli.main(["kb", "continue", "run-1", "--agent", "V4", "--json"]) == 0
    assert seen["continue"][0] == "run-1"
    assert seen["continue"][1]["agent"] == "V4"
    assert json.loads(capsys.readouterr().out)["status"] == "running"

    assert cli.main(["kb", "stop", "run-1", "--mode", "immediate", "--json"]) == 0
    assert seen["stop"] == ("run-1", "immediate")
    assert json.loads(capsys.readouterr().out)["stop_mode"] == "immediate"

    assert cli.main(["kb", "abandon", "run-1", "--json"]) == 0
    assert seen["abandon"] == "run-1"
    capsys.readouterr()

    assert cli.main(["kb", "status", "run-1", "--json"]) == 0
    status_out = capsys.readouterr().out
    assert "secret-value" not in status_out
    status_payload = json.loads(status_out)
    assert status_payload["id"] == "run-1"
    assert status_payload["api_key"] == "***"

    assert cli.main(["kb", "list", "--json"]) == 0
    assert seen["list"] is True
    assert json.loads(capsys.readouterr().out)["runs"][0]["id"] == "run-1"

    assert cli.main(["kb", "compare", "graphs/a", "graphs/b", "--json"]) == 0
    assert seen["compare"] == ("graphs/a", "graphs/b")
    compared = json.loads(capsys.readouterr().out)
    assert compared["graphs"] == ["graphs/a", "graphs/b"]
    assert compared["summary"]["diagnosis_overlap"]["value"] == 0.5
    assert compared["summary"]["patient_agreement"]["value"] is None


def test_repeatability_command_forwards_match_flag(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen: dict[str, object] = {}

    def fake_main(argv: list[str]) -> int:
        seen["argv"] = list(argv)
        return 0

    monkeypatch.setattr("graph_building.repeatability.main", fake_main)
    graph_a = tmp_path / "a.graphml"
    graph_b = tmp_path / "b.graphml"
    graph_a.write_text("<graphml/>", encoding="utf-8")
    graph_b.write_text("<graphml/>", encoding="utf-8")
    assert cli.main(["repeatability", str(graph_a), str(graph_b)]) == 0
    assert "--match-diagnoses" not in seen["argv"]
    assert cli.main(["repeatability", str(graph_a), str(graph_b), "--match-diagnoses"]) == 0
    forwarded = seen["argv"]
    assert isinstance(forwarded, list)
    assert forwarded[-1] == "--match-diagnoses"


def test_kb_compare_match_flag_runs_the_matcher(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}

    def fake_match(path_a: str, path_b: str, **_kwargs: object) -> dict[str, object]:
        seen["match"] = (path_a, path_b)
        return {
            "graphs": [path_a, path_b],
            "diagnoses": {"rows": [], "decisions_applied": True},
            "summary": {
                "diagnosis_overlap": {"value": 1.0, "explanation": "matched"},
                "rule_agreement": {"value": None, "explanation": "none"},
                "threshold_agreement": {"value": None, "explanation": "none"},
                "citation_overlap": {"value": None, "explanation": "none"},
                "patient_agreement": {"value": None, "explanation": "empty"},
            },
        }

    monkeypatch.setattr("app.builder_service.match_builder_diagnoses", fake_match)
    assert cli.main(["kb", "compare", "graphs/a", "graphs/b", "--match-diagnoses", "--json"]) == 0
    assert seen["match"] == ("graphs/a", "graphs/b")
    assert json.loads(capsys.readouterr().out)["diagnoses"]["decisions_applied"] is True


def test_bad_source_flag_is_one_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("app.builder_service.start_builder_run", lambda *_a, **_k: {"id": "x"})
    code = cli.main(["kb", "start", "--agent", "V4", "--source", "missing-separator"])
    captured = capsys.readouterr()
    assert code == 1
    assert "NAME:VERSION" in captured.err
    assert "Traceback" not in captured.err


def test_signals_evaluate_passes_delineator_window_and_values(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}

    def fake_eval(**kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {
            "delineation_strategy": kwargs["delineation_strategy"],
            "diagnosis_ranking": [{"name": "Example"}],
        }

    monkeypatch.setattr("app.signal_service.evaluate_signal_against_graph", fake_eval)
    code = cli.main(
        [
            "signals",
            "evaluate",
            "--kb",
            "runs/demo/Graph.graphml",
            "--signal",
            "uploaded:p/rec",
            "--delineator",
            "ground_truth",
            "--window",
            "10:40",
            "--patient-values",
            '{"age": 70}',
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert seen["graph_relative_path"] == "runs/demo/Graph.graphml"
    assert seen["signal_id"] == "uploaded:p/rec"
    assert seen["graph_root"] == settings.graph_root_resolved
    assert seen["signal_root"] == settings.signal_root_resolved
    assert seen["uploaded_root"] == settings.uploaded_signal_root_resolved
    assert seen["delineation_strategy"] == "ground_truth"
    assert seen["window_start_sample"] == 10
    assert seen["window_end_sample"] == 40
    assert seen["patient_values"] == {"age": 70}
    assert seen["reasoning_agent"] is False
    assert seen["accept_session"] is False
    payload = json.loads(captured.out)
    assert payload["metadata"]["delineation_strategy"] == "ground_truth"
    assert payload["delineation_strategy"] == "ground_truth"


def test_signals_evaluate_rejects_a_bad_window(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "app.signal_service.evaluate_signal_against_graph",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not evaluate")),
    )
    code = cli.main(
        ["signals", "evaluate", "--kb", "g", "--signal", "uploaded:p/rec", "--window", "40:10"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "END greater than START" in captured.err
    assert "Traceback" not in captured.err


def test_signals_reason_rejects_an_unknown_agent_before_a_run_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs = tmp_path / "reasoning_runs"
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)
    code = cli.main(
        [
            "signals",
            "reason",
            "--kb",
            "runs/demo",
            "--signal",
            "uploaded:p/rec",
            "--agent",
            "V3",
            "--window",
            "0:100",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "V3" in captured.err
    assert not runs.exists() or not any(runs.rglob("*"))


def test_signals_reason_rejects_rules_only_before_a_run_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs = tmp_path / "reasoning_runs"
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)
    code = cli.main(
        [
            "signals",
            "reason",
            "--kb",
            "runs/demo",
            "--signal",
            "uploaded:p/rec",
            "--agent",
            "rules_only",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "rules_only" in captured.err
    assert not runs.exists() or not any(runs.rglob("*"))


def test_signals_reason_rejects_a_window_without_a_colon(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli.main(
        ["signals", "reason", "--kb", "g", "--signal", "uploaded:p/rec", "--window", "2-6"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "START:END" in captured.err


def test_patients_assign_passes_ids_and_can_look_up_the_owner(
    settings_roots: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _graph, _signal, uploaded = settings_roots
    seen: dict[str, object] = {}

    def fake_assign(**kwargs: object) -> dict[str, list[object]]:
        seen["kwargs"] = kwargs
        return {"assignments": [{}]}

    monkeypatch.setattr("app.patient_assignment.assign_patient_nodes", fake_assign)
    code = cli.main(
        [
            "patients",
            "assign",
            "--kb",
            "runs/demo",
            "--signal",
            "uploaded:p/rec",
            "--patient",
            "p",
            "--json",
        ]
    )
    assert code == 0
    kwargs = seen["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["graph_path"] == "runs/demo"
    assert kwargs["patient_id"] == "p"
    assert kwargs["signal_id"] == "uploaded:p/rec"
    assert kwargs["graph_root"] == settings.graph_root_resolved
    assert json.loads(capsys.readouterr().out)["assignments"] == [{}]

    (uploaded / "patients.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "patients": [
                    {
                        "id": "owner",
                        "name": "Owner",
                        "kind": "user",
                        "signal_ids": ["uploaded:owner/rec"],
                        "documents": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def fake_lookup(**kwargs: object) -> dict[str, list[object]]:
        seen["lookup"] = kwargs["patient_id"]
        return {"assignments": []}

    monkeypatch.setattr("app.patient_assignment.assign_patient_nodes", fake_lookup)
    assert cli.main(["patients", "assign", "--kb", "g", "--signal", "uploaded:owner/rec"]) == 0
    assert seen["lookup"] == "owner"

    code = cli.main(["patients", "assign", "--kb", "g", "--signal", "uploaded:missing/rec"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Pass --patient" in captured.err
    assert "Traceback" not in captured.err


def _write_upload(root: Path, dataset: str, name: str, payload: dict[str, object]) -> str:
    folder = root / dataset / name
    folder.mkdir(parents=True)
    (folder / "signal.npy").write_bytes(b"")
    (folder / "label.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return f"uploaded:{dataset}/{name}"


def test_labels_set_round_trips_and_refuses_a_dataset_recording(
    settings_roots: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _graph, _signal, uploaded = settings_roots
    signal_id = _write_upload(
        uploaded,
        "p",
        "rec",
        {"fs": 500, "channels": ["I", "II"], "diagnoses": [{"id": "old", "label": "Old"}]},
    )
    code = cli.main(
        [
            "labels",
            "set",
            "--signal",
            signal_id,
            "--remove",
            "Old",
            "--add",
            "AF",
            "--must-not-call",
            "VT",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    printed = json.loads(captured.out)
    assert [item["label"] for item in printed["diagnoses"]] == ["AF"]
    assert [item["label"] for item in printed["must_not_call"]] == ["VT"]
    stored = json.loads((uploaded / "p" / "rec" / "label.json").read_text(encoding="utf-8"))
    assert stored["fs"] == 500
    assert stored["channels"] == ["I", "II"]
    by_label = {item["label"]: item for item in stored["diagnoses"]}
    assert "Old" not in by_label
    assert by_label["AF"]["id"]
    assert "group" not in by_label["AF"]
    assert by_label["VT"]["group"] == "must_not_call"

    assert cli.main(["labels", "get", "--signal", signal_id, "--json"]) == 0
    again = json.loads(capsys.readouterr().out)
    assert [item["label"] for item in again["diagnoses"]] == ["AF"]
    assert [item["label"] for item in again["must_not_call"]] == ["VT"]

    code = cli.main(["labels", "set", "--signal", "builtin:demo/rec", "--add", "AF"])
    captured = capsys.readouterr()
    assert code == 1
    assert "dataset recording" in captured.err
    assert "upload" in captured.err
    assert "Traceback" not in captured.err
    assert not (_signal / "demo").exists()


def test_sources_commands_call_extractor_service(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}
    statuses: list[str] = []

    def fake_get(name: str) -> dict[str, object]:
        seen["get"] = name
        return {"name": name, "versions": ["v1"]}

    def fake_create(name: str, mode: str, copy_from: str | None = None, dest_name: str | None = None) -> dict[str, str]:
        seen["create"] = (name, mode, copy_from, dest_name)
        return {"name": name, "created_version": dest_name or "v2"}

    def fake_rebuild(name: str, version: str | None = None) -> dict[str, object]:
        seen["rebuild"] = (name, version)
        return {"version": version, "n_documents": 3}

    def fake_start(name: str, version: str | None = None, mode: str | None = None) -> dict[str, str]:
        seen["start"] = (name, version, mode)
        return {"id": "ex-1", "status": "running"}

    def fake_run_status(run_id: str) -> dict[str, str]:
        statuses.append(run_id)
        return {"id": run_id, "status": "completed"}

    def fake_stop(run_id: str) -> dict[str, str]:
        seen["stop"] = run_id
        return {"id": run_id, "status": "cancelling"}

    monkeypatch.setattr("app.extractor_service.get_extractor_source", fake_get)
    monkeypatch.setattr("app.extractor_service.create_package_version", fake_create)
    monkeypatch.setattr("app.extractor_service.rebuild_generated_documents", fake_rebuild)
    monkeypatch.setattr("app.extractor_service.start_run", fake_start)
    monkeypatch.setattr("app.extractor_service.run_status", fake_run_status)
    monkeypatch.setattr("app.extractor_service.stop_run", fake_stop)
    monkeypatch.setattr("ecgpipeline.cli_app._pause", lambda _seconds: None)

    assert cli.main(["sources", "versions", "pkg", "--json"]) == 0
    assert seen["get"] == "pkg"
    assert json.loads(capsys.readouterr().out)["versions"] == ["v1"]

    assert cli.main(
        ["sources", "versions", "pkg", "--create", "--mode", "copy", "--copy-from", "v1", "--dest", "v2", "--json"]
    ) == 0
    assert seen["create"] == ("pkg", "copy", "v1", "v2")
    capsys.readouterr()

    assert cli.main(["sources", "rebuild", "pkg", "--version", "v1", "--json"]) == 0
    assert seen["rebuild"] == ("pkg", "v1")
    capsys.readouterr()

    assert cli.main(["sources", "extract", "pkg", "--version", "v1", "--mode", "toc", "--wait", "--json"]) == 0
    assert seen["start"] == ("pkg", "v1", "toc")
    assert statuses == ["ex-1"]
    assert json.loads(capsys.readouterr().out)["status"] == "completed"

    assert cli.main(["sources", "extract-status", "ex-1", "--json"]) == 0
    capsys.readouterr()
    assert cli.main(["sources", "extract-stop", "ex-1", "--json"]) == 0
    assert seen["stop"] == "ex-1"
    assert json.loads(capsys.readouterr().out)["status"] == "cancelling"


def test_progress_hooks_are_noop_and_a_raising_hook_does_not_crash_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from run_records.hooks import ProgressHooks, get_progress_hooks, notify_status, set_progress_hooks

    set_progress_hooks(None)
    try:
        hooks = get_progress_hooks()
        assert isinstance(hooks, ProgressHooks)
        assert hooks.on_status(tmp_path, "running", "idle") is None
        notify_status(tmp_path, "running", "idle")

        class Boom(ProgressHooks):
            def on_status(self, *_args: object, **_kwargs: object) -> None:
                raise RuntimeError("ui disconnected")

            def on_progress(self, *_args: object, **_kwargs: object) -> None:
                raise RuntimeError("ui disconnected")

        set_progress_hooks(Boom())
        run = tmp_path / "run-a"
        run.mkdir()
        monkeypatch.setattr("app.builder_service.RUNS_DIR", tmp_path)
        code = cli.main(["kb", "status", "run-a", "--json"])
        captured = capsys.readouterr()
        assert code == 0, captured.err
        payload = json.loads(captured.out)
        assert payload["id"] == "run-a"
        assert "Traceback" not in captured.err
    finally:
        set_progress_hooks(None)


_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Patient, document, and upload routes that must have a CLI command.
_ROUTE_CLI: dict[tuple[str, str], tuple[str, ...]] = {
    ("POST", "/api/signals/reset-cache"): ("signals", "reset-cache"),
    ("POST", "/api/signals/upload"): ("signals", "upload"),
    ("GET", "/api/patients"): ("patients", "list"),
    ("POST", "/api/patients"): ("patients", "create"),
    ("PATCH", "/api/patients/{patient_id}"): ("patients", "rename"),
    ("DELETE", "/api/patients/{patient_id}"): ("patients", "delete"),
    ("POST", "/api/patients/{patient_id}/documents"): ("patients", "documents", "add"),
    ("PATCH", "/api/patients/{patient_id}/documents"): ("patients", "documents", "rename"),
    ("DELETE", "/api/patients/{patient_id}/documents"): ("patients", "documents", "remove"),
    ("PUT", "/api/patients/{patient_id}/documents/text"): ("patients", "documents", "text", "set"),
    ("POST", "/api/patients/{patient_id}/documents/text/reset"): ("patients", "documents", "text", "reset"),
    ("PATCH", "/api/patients/{patient_id}/signals"): ("signals", "rename"),
    ("DELETE", "/api/patients/{patient_id}/signals"): ("signals", "delete"),
    ("GET", "/api/patients/{patient_id}/records"): ("patients", "records"),
    ("GET", "/api/patients/{patient_id}/signals/context"): ("signals", "context", "get"),
    ("POST", "/api/patients/{patient_id}/signals/context"): ("signals", "context", "add"),
    ("PUT", "/api/patients/{patient_id}/signals/context/text"): ("signals", "context", "set"),
    ("POST", "/api/patients/{patient_id}/signals/context/text/reset"): ("signals", "context", "reset"),
    ("DELETE", "/api/patients/{patient_id}/signals/context"): ("signals", "context", "delete"),
    ("GET", "/api/patients/{patient_id}/signals/annotations"): ("signals", "annotations", "get"),
    ("PUT", "/api/patients/{patient_id}/signals/annotations"): ("signals", "annotations", "set"),
}


def _park_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import patient_assignment_cache, reasoning_cache
    from symptom_detection import delineation_cache, rule_cache

    for module in (delineation_cache, patient_assignment_cache, reasoning_cache, rule_cache):
        monkeypatch.setattr(module, "CACHE_DIR", tmp_path / "caches" / module.CACHE_DIR.name)


def _tiny_recording(folder: Path) -> tuple[Path, Path]:
    import io

    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    npy_path = folder / "rec.npy"
    meta_path = folder / "rec.json"
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((12, 40), dtype=np.float32))
    npy_path.write_bytes(buffer.getvalue())
    meta_path.write_text(json.dumps({"fs": 500, "channels": _LEADS}), encoding="utf-8")
    return npy_path, meta_path


def _mirrored_route(path: str) -> bool:
    if path in {"/api/signals/upload", "/api/signals/reset-cache"}:
        return True
    return path == "/api/patients" or path.startswith("/api/patients/")


def test_patient_document_and_upload_routes_have_cli_commands() -> None:
    import argparse
    import re

    routes_dir = Path(__file__).resolve().parents[1] / "src" / "app" / "routes"
    source = "\n".join(path.read_text(encoding="utf-8") for path in sorted(routes_dir.glob("*.py")))
    found = {
        (method.upper(), path)
        for method, path in re.findall(
            r"@router\.(get|post|put|patch|delete)\(\s*[\"']([^\"']+)[\"']",
            source,
            flags=re.IGNORECASE,
        )
        if _mirrored_route(path)
    }
    expected = set(_ROUTE_CLI)
    assert found == expected

    def choices(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                return action.choices
        return {}

    parser = cli.build_parser()
    missing: list[tuple[str, ...]] = []
    for argv in _ROUTE_CLI.values():
        current = parser
        for token in argv:
            current_choices = choices(current)
            if token not in current_choices:
                missing.append(argv)
                break
            current = current_choices[token]
        else:
            if current.get_default("func") is None:
                missing.append(argv)
            elif not any(action.dest == "json" for action in current._actions):
                missing.append(argv)
    assert missing == []


def test_patient_document_and_upload_commands_round_trip(
    settings_roots: tuple[Path, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _park_caches(tmp_path, monkeypatch)
    _graph, _signal, uploaded = settings_roots

    def run(argv: list[str]) -> tuple[int, str, str]:
        code = cli.main(argv)
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    def run_json(argv: list[str]) -> dict[str, object]:
        code, out, err = run([*argv, "--json"])
        assert code == 0, err
        assert err == ""
        payload = json.loads(out)
        assert isinstance(payload, dict)
        return payload

    code, out, err = run(["patients", "create", "--name", "Pat One"])
    assert code == 0
    assert err == ""
    assert out == "Pat_One Pat One\n"
    patient_id = "Pat_One"

    listed = run_json(["patients", "list"])
    patients = listed["patients"]
    assert isinstance(patients, list)
    assert any(item.get("id") == patient_id and item.get("name") == "Pat One" for item in patients)

    renamed = run_json(["patients", "rename", "--patient", patient_id, "--name", "Pat Two"])
    assert renamed == {"id": patient_id, "name": "Pat Two", "kind": "user"}

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    note = inputs / "note.txt"
    note.write_text("hello\n", encoding="utf-8")
    extra = inputs / "extra.md"
    extra.write_text("more\n", encoding="utf-8")
    added = run_json(["patients", "documents", "add", "--patient", patient_id, str(note), str(extra)])
    documents = added["documents"]
    assert isinstance(documents, list)
    assert {item["link"] for item in documents} == {"documents/note.txt", "documents/extra.md"}

    renamed_doc = run_json(
        [
            "patients",
            "documents",
            "rename",
            "--patient",
            patient_id,
            "--link",
            "documents/note.txt",
            "--name",
            "Visit note",
        ]
    )
    assert renamed_doc["link"] == "documents/note.txt"
    assert renamed_doc["name"] == "Visit note"

    edited = inputs / "edited.txt"
    edited.write_text("changed\n", encoding="utf-8")
    set_text = run_json(
        [
            "patients",
            "documents",
            "text",
            "set",
            "--patient",
            patient_id,
            "--link",
            "documents/note.txt",
            "--text-file",
            str(edited),
        ]
    )
    assert set_text["text"] == "changed\n"
    reset_text = run_json(
        ["patients", "documents", "text", "reset", "--patient", patient_id, "--link", "documents/note.txt"]
    )
    assert reset_text["text"] == "hello\n"
    blank = run_json(
        [
            "patients",
            "documents",
            "text",
            "set",
            "--patient",
            patient_id,
            "--link",
            "documents/note.txt",
            "--text",
            "",
        ]
    )
    assert blank["text"] == ""
    restored_doc = run_json(
        ["patients", "documents", "text", "reset", "--patient", patient_id, "--link", "documents/note.txt"]
    )
    assert restored_doc["text"] == "hello\n"

    npy_path, meta_path = _tiny_recording(inputs)
    context = inputs / "context.txt"
    context.write_text("age 70\n", encoding="utf-8")
    uploaded_payload = run_json(
        [
            "signals",
            "upload",
            "--patient",
            patient_id,
            "--npy",
            str(npy_path),
            "--metadata",
            str(meta_path),
            "--context",
            str(context),
        ]
    )
    signal_id = f"uploaded:{patient_id}/rec"
    assert uploaded_payload["signal_id"] == signal_id
    recording = uploaded / patient_id / "rec"
    assert (recording / "signal.npy").is_file()
    assert (recording / "label.json").is_file()
    assert "age 70" in (recording / "context.txt").read_text(encoding="utf-8")
    registry = json.loads((uploaded / "patients.json").read_text(encoding="utf-8"))
    owner = next(item for item in registry["patients"] if item["id"] == patient_id)
    assert signal_id in owner["signal_ids"]

    got = run_json(["signals", "context", "get", "--patient", patient_id, "--signal", signal_id])
    assert str(got["text"]).strip() == "age 70"
    changed_context = run_json(
        [
            "signals",
            "context",
            "set",
            "--patient",
            patient_id,
            "--signal",
            signal_id,
            "--text",
            "edited context",
        ]
    )
    assert changed_context["text"] == "edited context"
    restored_context = run_json(
        ["signals", "context", "reset", "--patient", patient_id, "--signal", signal_id]
    )
    assert str(restored_context["text"]).strip() == "age 70"

    other = inputs / "other.txt"
    other.write_text("chest pain\n", encoding="utf-8")
    added_context = run_json(
        ["signals", "context", "add", "--patient", patient_id, "--signal", signal_id, str(other)]
    )
    assert str(added_context["text"]).strip() == "chest pain"
    assert added_context["has_context"] is True
    removed_context = run_json(
        ["signals", "context", "delete", "--patient", patient_id, "--signal", signal_id]
    )
    assert removed_context["deleted"] == signal_id
    code, out, err = run(["signals", "context", "get", "--patient", patient_id, "--signal", signal_id])
    assert code == 1
    assert out == ""
    assert err.strip() == "This signal has no context"
    assert "Traceback" not in err

    renamed_signal = run_json(
        ["signals", "rename", "--patient", patient_id, "--signal", signal_id, "--name", "beat2"]
    )
    new_id = f"uploaded:{patient_id}/beat2"
    assert renamed_signal == {"patient_id": patient_id, "signal_id": new_id, "name": "beat2"}
    assert not recording.exists()
    assert (uploaded / patient_id / "beat2" / "signal.npy").is_file()

    code, out, err = run(["signals", "reset-cache", "--signal", new_id])
    assert code == 0
    assert err == ""
    assert out == f"reset {new_id}: 0 cached files\n"

    deleted_signal = run_json(["signals", "delete", "--patient", patient_id, "--signal", new_id])
    assert deleted_signal["deleted"] == new_id
    assert not (uploaded / patient_id / "beat2").exists()

    removed_note = run_json(
        ["patients", "documents", "remove", "--patient", patient_id, "--link", "documents/note.txt"]
    )
    assert removed_note["patient_id"] == patient_id
    remaining = removed_note["documents"]
    assert isinstance(remaining, list)
    assert {item["link"] for item in remaining} == {"documents/extra.md"}
    code, out, err = run(
        ["patients", "documents", "remove", "--patient", patient_id, "--link", "documents/extra.md"]
    )
    assert code == 0
    assert err == ""
    assert out == "removed documents/extra.md\n"

    code, out, err = run(["patients", "delete", "--patient", patient_id])
    assert code == 0
    assert err == ""
    assert out == f"deleted {patient_id}\n"
    code, out, err = run(["patients", "list"])
    assert code == 0
    assert err == ""
    assert out == "0 patients\n"


def test_patient_upload_commands_report_user_errors(
    settings_roots: tuple[Path, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.patients import upload_patient_signal

    _park_caches(tmp_path, monkeypatch)
    _graph, _signal, uploaded = settings_roots

    def run(argv: list[str]) -> tuple[int, str, str]:
        code = cli.main(argv)
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    code, out, err = run(["patients", "create", "--name", "Pat One"])
    assert code == 0
    assert out == "Pat_One Pat One\n"
    code, out, err = run(["patients", "create", "--name", "Pat One"])
    assert code == 1
    assert out == ""
    assert "already exists" in err
    assert err.count("\n") == 1
    assert "Traceback" not in err
    code, out, err = run(["patients", "create", "--name", "   "])
    assert code == 1
    assert out == ""
    assert err.strip() == "Enter a patient name"

    inputs = tmp_path / "inputs"
    npy_path, meta_path = _tiny_recording(inputs)
    empty = inputs / "empty.npy"
    empty.write_bytes(b"")
    code, out, err = run(
        [
            "signals",
            "upload",
            "--patient",
            "Pat_One",
            "--npy",
            str(empty),
            "--metadata",
            str(meta_path),
        ]
    )
    assert code == 1
    assert out == ""
    assert err.strip() == "Uploaded file is empty"
    assert "Traceback" not in err

    bad_meta = inputs / "rec.txt"
    bad_meta.write_text(meta_path.read_text(encoding="utf-8"), encoding="utf-8")
    code, out, err = run(
        [
            "signals",
            "upload",
            "--patient",
            "Pat_One",
            "--npy",
            str(npy_path),
            "--metadata",
            str(bad_meta),
        ]
    )
    assert code == 1
    assert err.strip() == "Metadata upload must be a .json file"

    code, out, err = run(
        [
            "signals",
            "upload",
            "--patient",
            "nobody",
            "--npy",
            str(npy_path),
            "--metadata",
            str(meta_path),
        ]
    )
    assert code == 1
    assert err.strip() == "Unknown patient 'nobody'"
    assert not (uploaded / "nobody").exists()

    code, out, err = run(["patients", "documents", "add", "--patient", "Pat_One", str(inputs / "missing.txt")])
    assert code == 1
    assert out == ""
    assert "Document not found" in err
    assert "Traceback" not in err

    signal_root = settings.signal_root_resolved
    uploaded_root = settings.uploaded_signal_root_resolved
    raw = npy_path.read_bytes()
    meta_bytes = meta_path.read_bytes()
    with pytest.raises(HTTPException) as empty_file:
        upload_patient_signal(
            signal_root,
            uploaded_root,
            "Pat_One",
            "rec.npy",
            b"",
            "rec.json",
            meta_bytes,
        )
    assert empty_file.value.status_code == 400
    assert empty_file.value.detail == "Uploaded file is empty"
    with pytest.raises(HTTPException) as bad_suffix:
        upload_patient_signal(
            signal_root,
            uploaded_root,
            "Pat_One",
            "rec.npy",
            raw,
            "rec.txt",
            meta_bytes,
        )
    assert bad_suffix.value.status_code == 400
    assert bad_suffix.value.detail == "Metadata upload must be a .json file"
    with pytest.raises(HTTPException) as empty_metadata:
        upload_patient_signal(
            signal_root,
            uploaded_root,
            "Pat_One",
            "rec.npy",
            raw,
            "rec.json",
            b"",
        )
    assert empty_metadata.value.status_code == 400
    assert empty_metadata.value.detail == "Uploaded metadata file is empty"
    with pytest.raises(HTTPException) as unknown:
        upload_patient_signal(
            signal_root,
            uploaded_root,
            "nobody",
            "rec.npy",
            raw,
            "rec.json",
            meta_bytes,
        )
    assert unknown.value.status_code == 404
    assert unknown.value.detail == "Unknown patient 'nobody'"
