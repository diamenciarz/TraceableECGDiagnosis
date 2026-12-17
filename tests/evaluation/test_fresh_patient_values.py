"""``evaluate run --fresh-patient-values``: a rules-only re-run that cannot be served from a cache.

The model is faked at ``ecgpipeline.llm_settings.chat_openai``, the real factory
``run_mapping_agent`` calls. Everything above it is production code: the CLI
parser, ``cmd_evaluate_run``, ``map_legacy_request``, ``start_job``,
``run_record`` and ``run_patient_mapping``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ecgpipeline.cli import build_parser

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
QUOTE = "Age is 70 years."


def _price(message, usd: float):
    message.response_metadata = {"token_usage": {"prompt_tokens": 8, "completion_tokens": 2, "cost": usd}}
    message.usage_metadata = {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10, "cost": usd}
    return message


def _tree_hashes(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture()
def rig(tmp_path: Path, monkeypatch):
    import networkx as nx
    import numpy as np

    import ecgpipeline.paths as paths
    import mapping.paths as mapping_paths
    import symptom_detection.signal_eval as signal_eval
    from app.config import settings
    from app.evaluation_job import put_setup
    from app.mapping_service import set_artifact_root
    from evaluation.datasets import DatasetSignalSource, DatasetStore
    from evaluation.splits import save_split
    from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, zero_beat_039c_fixture
    from symptom_detection.delineation_cache import CACHE

    datasets = tmp_path / "datasets"
    record = datasets / "synth" / "records" / "rec1"
    record.mkdir(parents=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nrec1\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    np.save(record / "signal.npy", np.zeros((12, 40), dtype=np.float32))
    (record / "label.json").write_text(
        json.dumps(
            {
                "fs": 500,
                "n_samples": 40,
                "channels": LEADS,
                "dataset": "synth",
                "record_id": "rec1",
                "diagnoses": [{"id": "dx", "label": "N"}],
            }
        ),
        encoding="utf-8",
    )
    (record / "context.txt").write_text(QUOTE + "\n", encoding="utf-8")
    signal_id = "dataset:synth/rec1"

    shared = SimpleNamespace(
        extract=tmp_path / "extract",
        resolve=tmp_path / "resolve",
        artifacts=tmp_path / "artifacts",
    )
    monkeypatch.setattr(paths, "GENERATED_ROOT", tmp_path / "generated")
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delin-cache")
    CACHE.clear()
    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
    monkeypatch.setattr(paths, "DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.ui_preferences.PREFERENCES_PATH", tmp_path / "prefs.json")
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", shared.extract)
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", shared.resolve)
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "map-runs")
    set_artifact_root(shared.artifacts)
    store = DatasetStore(datasets)
    monkeypatch.setattr(signal_eval, "_SOURCE_FOR", lambda _sid, **_kwargs: DatasetSignalSource(store))
    monkeypatch.setattr("app.signal_sources.source_for", lambda sid, **kwargs: DatasetSignalSource(store))

    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    built = zero_beat_039c_fixture().graph
    built.nodes["age"]["datatype"] = "number"
    built.nodes["age"]["Name"] = "Age"
    nx.write_graphml(built, graph_dir / "demo.graphml")
    features = graph_dir / "ecg_features"
    features.mkdir()
    (features / "age.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(settings, "graph_root", graph_dir)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "signals")
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")

    class _Cache:
        covered_ranges = [(0, 40)]
        stamped_strategy = "GroundTruthLudb"

        def uncovered(self, _start, _end):
            return []

    monkeypatch.setattr("symptom_detection.signal_eval.fill_delineation", lambda **_k: None)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (object(), name))
    monkeypatch.setattr("symptom_detection.delineation_cache.get_cache", lambda *_a, **_k: _Cache())
    monkeypatch.setattr(
        "symptom_detection.delineation_selection.artifact_from_cache",
        lambda _cache: {"beats": [], "delineation_status": "ok", "no_qrs_ranges": [[0, 10**9]]},
    )
    # The rules step is not under test here; the mapping stage and the job wiring are.
    rules_runs = {"n": 0}

    def _rules(**_k):
        rules_runs["n"] += 1
        return {"status": "complete", "heartbeat_count": 0, "patient_values_mode": "exact"}

    monkeypatch.setattr("app.signal_service.evaluate_signal_against_graph", _rules)

    runs = {"n": 0}

    def _worker():
        # Each run prices its calls differently, so a re-saved artifact differs in bytes.
        bump = runs["n"] * 0.1
        steps = [
            ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
            ai_tool_call(
                "submit_value",
                {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]},
                call_id="s",
            ),
            ai_tool_call(
                "submit_context_note",
                {"text": "Age is relevant.", "quotes": [QUOTE], "why_relevant": "opens Long QT"},
                call_id="n",
            ),
            ai_stop("done"),
        ]
        return ScriptedChatModel(
            responses=[_price(step, round(0.21 + bump + index * 0.01, 2)) for index, step in enumerate(steps)]
        )

    class _Lead(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            import re

            blob = "\n".join(str(getattr(item, "content", "") or "") for item in messages)
            found = re.findall(r"note_[0-9a-f]+", blob)
            note = found[-1] if found else "note_missing"
            if not self.responses:
                self.responses = [
                    _price(
                        ai_tool_call(
                            "review_note",
                            {"note_id": note, "verdict": "supported", "reason": "the quote states the age"},
                            call_id="rv",
                        ),
                        0.31,
                    ),
                    _price(ai_tool_call("finish", {}, call_id="fin"), 0.32),
                    _price(ai_stop("done"), 0.33),
                ]
            return super()._generate(messages, stop, run_manager, **kwargs)

    calls = {"n": 0}

    def chat_openai(*_args, **_kwargs):
        calls["n"] += 1
        return _worker() if calls["n"] == 1 else _Lead(responses=[])

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)

    saved = save_split("synth", ["rec1"], [])
    put_setup(
        {
            "patient_values": {"version": "V2", "model": "fake-map"},
            "reasoning": {"version": "V9", "model": "fake-reason"},
            "judge": {"version": "v1", "model": "fake-judge"},
        },
        kb="demo.graphml",
        graph_root=graph_dir,
        delineator="GroundTruthLudb",
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[signal_id],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )

    import app.evaluation_job as jobmod

    def run_cli(*extra: str) -> tuple[int, int]:
        """Drive the real parser and ``cmd_evaluate_run``. Returns (exit code, mapping client calls)."""
        jobmod._ACTIVE_JOB = None
        calls["n"] = 0
        runs["n"] += 1
        args = build_parser().parse_args(
            ["evaluate", "run", "--kb", "demo.graphml", "--tests", signal_id, "--cost-limit", "20", *extra]
        )
        code = args.func(args)
        return code, calls["n"]

    def attempts() -> list[Path]:
        root = tmp_path / "generated" / "evaluation_setups"
        found = [path.parent for path in root.rglob("attempts/*/result.json")]
        return sorted(found, key=lambda path: path.stat().st_mtime_ns)

    return SimpleNamespace(
        tmp=tmp_path,
        shared=shared,
        run_cli=run_cli,
        attempts=attempts,
        rules_runs=rules_runs,
        signal_id=signal_id,
        jobmod=jobmod,
    )


def _result(folder: Path) -> dict:
    return json.loads((folder / "result.json").read_text(encoding="utf-8"))["result"]


def _shared_hashes(rig) -> dict[str, dict[str, str]]:
    return {
        "extract": _tree_hashes(rig.shared.extract),
        "resolve": _tree_hashes(rig.shared.resolve),
        "artifacts": _tree_hashes(rig.shared.artifacts),
    }


def test_without_the_flag_the_second_run_is_a_cache_hit(rig, capsys) -> None:
    _code, first = rig.run_cli()
    assert first > 0
    _code, second = rig.run_cli()
    assert second == 0
    result = _result(rig.attempts()[-1])
    assert result["stages"]["mapping"]["cache_hit"] is True
    assert "fresh_patient_values" not in result


def test_fresh_second_run_reaches_the_client_and_leaves_shared_stores_alone(rig, capsys) -> None:
    code, first = rig.run_cli()
    assert code == 0 and first > 0
    first_result = _result(rig.attempts()[-1])
    before = _shared_hashes(rig)
    assert before["extract"] and before["artifacts"]

    code, second = rig.run_cli("--fresh-patient-values")
    assert code == 0
    assert second == first, "the flagged re-run makes the same number of client calls as a first run"
    attempt = rig.attempts()[-1]
    result = _result(attempt)
    assert result["fresh_patient_values"] is True
    assert result["stages"]["mapping"]["cache_hit"] is False
    assert result["stages"]["rules"]["cache_hit"] is False
    # B3: the flag is not part of any key.
    assert result["stages"]["mapping"]["key"] == first_result["stages"]["mapping"]["key"]
    # B2: the shared extraction cache, resolution cache and artifact store are byte-identical.
    assert _shared_hashes(rig) == before
    # The attempt keeps its own copies.
    work = Path(result["work"]["mapping"])
    assert list((work / "extraction_cache").glob("*.json"))
    assert list((work / "resolution_cache").glob("*.json"))

    code, third = rig.run_cli("--fresh-patient-values")
    assert third == first
    assert _shared_hashes(rig) == before
    # A later normal run still hits the artifact the first run stored.
    code, fourth = rig.run_cli()
    assert fourth == 0
    assert _result(rig.attempts()[-1])["stages"]["mapping"]["cache_hit"] is True


def test_rules_cell_is_recomputed_even_with_an_identical_mapping_digest(rig, capsys) -> None:
    rig.run_cli()
    rig.run_cli()  # a plain re-run reuses the rules cell
    assert _result(rig.attempts()[-1])["stages"]["rules"]["cache_hit"] is True
    runs = rig.rules_runs["n"]
    rig.run_cli("--fresh-patient-values")
    fresh = _result(rig.attempts()[-1])
    assert fresh["stages"]["rules"]["cache_hit"] is False
    assert rig.rules_runs["n"] == runs + 1
    # The mapping output is the same as the first run's, so only the force reaches the rules cell.
    assert fresh["stages"]["mapping"]["digest"] == _result(rig.attempts()[0])["stages"]["mapping"]["digest"]


def test_cli_help_lists_the_flag_and_cells_carry_it(capsys) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["evaluate", "run", "--help"])
    assert "--fresh-patient-values" in capsys.readouterr().out
    args = build_parser().parse_args(
        ["evaluate", "run", "--kb", "x", "--tests", "dataset:demo/039c-t644", "--fresh-patient-values"]
    )
    assert args.fresh_patient_values is True
    from app.evaluation_job import map_legacy_request

    cells = map_legacy_request(["dataset:demo/039c-t644"], fresh_patient_values=args.fresh_patient_values)
    assert cells and all(cell["fresh_patient_values"] is True for cell in cells)
    plain = map_legacy_request(["dataset:demo/039c-t644"])
    assert all("fresh_patient_values" not in cell for cell in plain)
    default = build_parser().parse_args(["evaluate", "run", "--kb", "x", "--tests", "dataset:demo/a"])
    assert default.fresh_patient_values is False


def test_http_cells_and_rerun_keep_the_flag(rig, capsys) -> None:
    from app.evaluation_job import _cells_for_rerun, parse_cells
    from app.models import EvaluationCell

    posted = [EvaluationCell(signal_id="dataset:demo/039c-t644", step="rules", fresh_patient_values=True)]
    parsed = parse_cells([item.model_dump() for item in posted])
    assert parsed == [{"signal_id": "dataset:demo/039c-t644", "step": "rules", "fresh_patient_values": True}]
    assert parse_cells([{"signal_id": "dataset:demo/a", "step": "rules"}]) == [
        {"signal_id": "dataset:demo/a", "step": "rules"}
    ]

    rig.run_cli("--fresh-patient-values")
    job = next((rig.tmp / "generated" / "evaluation_setups" / "runs").iterdir())
    request = json.loads((job / "request.json").read_text(encoding="utf-8"))
    assert all(cell.get("fresh_patient_values") is True for cell in request["cells"])
    cells = _cells_for_rerun(
        job.name, kb_hash=request["kb_hash"], setup_digest=request["setup_digest"]
    )
    assert cells and all(cell["fresh_patient_values"] is True and cell["force"] is False for cell in cells)


# --- STA-505: --fresh-reasoning bypasses the reasoning-result cache -------------------


@pytest.fixture()
def reasoning_calls(rig, monkeypatch):
    """Stub the reasoning transport (``compute_reasoning``); count real lead invocations."""
    calls = {"n": 0}

    def _compute(**_kwargs):
        calls["n"] += 1
        return {"status": "complete", "diagnoses": [], "run_id": f"stub-{calls['n']}"}

    monkeypatch.setattr(rig.jobmod, "compute_reasoning", _compute)
    return calls


def test_fresh_reasoning_reruns_the_lead_and_plain_repeat_is_cached(rig, reasoning_calls, capsys) -> None:
    code, _ = rig.run_cli("--reasoning")
    assert code == 0 and reasoning_calls["n"] == 1
    assert _result(rig.attempts()[-1])["stages"]["reasoning"]["cache_hit"] is False

    rig.run_cli("--reasoning")
    assert reasoning_calls["n"] == 1, "a plain repeat is served from the reasoning cache"
    assert _result(rig.attempts()[-1])["stages"]["reasoning"]["cache_hit"] is True

    code, _ = rig.run_cli("--reasoning", "--fresh-reasoning")
    assert code == 0 and reasoning_calls["n"] == 2
    result = _result(rig.attempts()[-1])
    assert result["stages"]["reasoning"]["cache_hit"] is False
    # Reasoning-only: mapping and rules still come from their caches.
    assert result["stages"]["mapping"]["cache_hit"] is True
    assert "fresh_patient_values" not in result


def test_fresh_reasoning_flag_is_parsed_and_marks_only_reasoning_cells(capsys) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["evaluate", "run", "--help"])
    assert "--fresh-reasoning" in capsys.readouterr().out
    args = build_parser().parse_args(
        ["evaluate", "run", "--kb", "x", "--tests", "dataset:demo/a", "--reasoning", "--fresh-reasoning"]
    )
    assert args.fresh_reasoning is True
    from app.evaluation_job import map_legacy_request

    cells = map_legacy_request(["dataset:demo/a"], reasoning=True, fresh_reasoning=True)
    assert {c["step"] for c in cells if c.get("fresh_reasoning")} == {"reasoning"}
    assert all("fresh_reasoning" not in c for c in map_legacy_request(["dataset:demo/a"], reasoning=True))
