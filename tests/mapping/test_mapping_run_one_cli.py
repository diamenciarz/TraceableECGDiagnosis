"""mapping run-one installs a job budget and records spend on the CLI ledger."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ecgpipeline import cli
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call

QUOTE = "Plan: repeat troponin after the procedure."


def _expected_note_id(signal: str, tmp_path: Path) -> str:
    """The note id merge will assign to the scripted document-level note."""
    from app.patients import documents_for_signal
    from mapping.merge import note_id_for
    from mapping.quotes import document_id_of, resolve_quotes

    documents = documents_for_signal(signal, tmp_path / "signals", tmp_path / "uploaded")
    quotes, spans, error = resolve_quotes([QUOTE], documents)
    if error or not documents:
        raise AssertionError(error or "mapping documents were not loaded")
    return note_id_for(
        {
            "text": "free note",
            "quotes": quotes,
            "spans": spans,
            "document_id": document_id_of(documents[0]),
            "subject_keys": [],
            "origin": "agent",
        }
    )


def _graph(root: Path) -> str:
    import networkx as nx

    g = nx.DiGraph()
    g.add_node("age", type="Patient", datatype="number", Name="Age")
    rel = "demo.graphml"
    nx.write_graphml(g, root / rel)
    return rel


def _signal(uploaded: Path) -> str:
    patient = "p_run_one"
    folder = uploaded / patient / "ecg_test"
    folder.mkdir(parents=True)
    np.save(folder / "signal.npy", np.zeros((12, 40), dtype=np.float32))
    (folder / "context.txt").write_text(f"{QUOTE}\n", encoding="utf-8")
    (folder / "label.json").write_text(
        json.dumps({"fs": 500, "n_samples": 40, "channels": ["II"]}),
        encoding="utf-8",
    )
    return f"uploaded:{patient}/ecg_test"


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import ecgpipeline.paths as paths
    import mapping.paths as mapping_paths
    from app.mapping_service import set_artifact_root

    generated = tmp_path / "generated"
    monkeypatch.setattr(paths, "GENERATED_ROOT", generated)
    monkeypatch.setattr("app.config.settings.graph_root", tmp_path / "graphs")
    monkeypatch.setattr("app.config.settings.signal_root", tmp_path / "signals")
    monkeypatch.setattr("app.config.settings.uploaded_signal_root", tmp_path / "uploaded")
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", generated / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", generated / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", generated / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", generated / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", generated / "runs")
    set_artifact_root(generated / "artifacts")
    (tmp_path / "graphs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "uploaded").mkdir(parents=True, exist_ok=True)


def test_mapping_run_one_cli_reaches_lead_and_writes_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate(monkeypatch, tmp_path)
    graph = _graph(tmp_path / "graphs")
    signal = _signal(tmp_path / "uploaded")
    note_id = _expected_note_id(signal, tmp_path)
    calls = {"n": 0}

    def worker() -> ScriptedChatModel:
        return ScriptedChatModel(
            responses=[
                ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
                ai_tool_call(
                    "submit_context_note",
                    {"text": "free note", "quotes": [QUOTE], "nodes": []},
                    call_id="n",
                ),
                ai_stop("worker"),
            ]
        )

    def lead() -> ScriptedChatModel:
        return ScriptedChatModel(
            responses=[
                ai_tool_call(
                    "review_note",
                    {
                        "note_id": note_id,
                        "verdict": "supported",
                        "reason": "the quote states the fact",
                    },
                    call_id="review-note",
                ),
                ai_tool_call("finish", {}, call_id="finish"),
                ai_stop("finished"),
            ]
        )

    def chat_openai(use_case: str, **kwargs) -> ScriptedChatModel:
        del kwargs
        calls["n"] += 1
        if use_case == "patient_assignment" and calls["n"] == 1:
            return worker()
        return lead()

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)

    code = cli.main(
        [
            "mapping",
            "run-one",
            "--json",
            "--model",
            "scripted-cli",
            "--patient",
            "p_run_one",
            "--signal",
            signal,
            "--graph",
            graph,
            "--cost-limit",
            "0.50",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "scripted-cli"
    assert payload["cost_limit_usd"] == 0.5
    ledger = Path(payload["cost_ledger_path"])
    assert ledger.is_file()
    rows = [line for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows
    assert payload["lead_invoked"] is True
    assert payload["status"] == "complete"
    assert calls["n"] >= 2
    assert code == 0


def _priced(message, usd: float):
    meta = dict(getattr(message, "response_metadata", None) or {})
    usage = dict(meta.get("token_usage") or {})
    usage["prompt_tokens"] = 8
    usage["completion_tokens"] = 4
    usage["cost"] = float(usd)
    return message.model_copy(update={"response_metadata": {**meta, "token_usage": usage}})


def test_mapping_run_one_cost_cap_blocks_the_next_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate(monkeypatch, tmp_path)
    graph = _graph(tmp_path / "graphs")
    signal = _signal(tmp_path / "uploaded")
    seen = {"invokes": 0}

    class Counting(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen["invokes"] += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    model = Counting(
        responses=[
            _priced(ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r1"), 0.40),
            _priced(ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r2"), 0.40),
            _priced(ai_stop("should-not-run"), 0.40),
        ]
    )

    def chat_openai(use_case: str, **kwargs):
        del use_case, kwargs
        return model

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)
    code = cli.main(
        [
            "mapping",
            "run-one",
            "--json",
            "--model",
            "scripted-cli",
            "--patient",
            "p_run_one",
            "--signal",
            signal,
            "--graph",
            graph,
            "--cost-limit",
            "0.30",
        ]
    )
    assert seen["invokes"] == 1
    assert model.cursor == 1
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["status"] == "incomplete"
    ledger = Path(payload["cost_ledger_path"])
    assert ledger.is_file()
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    priced = [row for row in rows if isinstance(row.get("usd") or row.get("cost_usd"), (int, float))]
    total = sum(float(row.get("usd") if row.get("usd") is not None else row.get("cost_usd")) for row in priced)
    assert total == pytest.approx(0.40)
    assert total < 0.80


def test_mapping_run_one_cli_prints_unavailable_version_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import shutil

    import mapping.paths as mapping_paths
    from ecgpipeline.paths import REPO_ROOT

    _isolate(monkeypatch, tmp_path)
    graph = _graph(tmp_path / "graphs")
    signal = _signal(tmp_path / "uploaded")
    name = "UNREG"
    agents_root = tmp_path / "mapping_agents"
    shutil.copytree(REPO_ROOT / "data" / "mapping_agents" / "V2", agents_root / name)
    monkeypatch.setattr(mapping_paths, "MAPPING_AGENTS_ROOT", agents_root)
    calls = {"n": 0}

    def chat_openai(*_args, **_kwargs):
        calls["n"] += 1
        return ScriptedChatModel(responses=[ai_stop("done")])

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)

    code = cli.main(
        [
            "mapping",
            "run-one",
            "--json",
            "--model",
            "scripted-cli",
            "--patient",
            "p_run_one",
            "--signal",
            signal,
            "--graph",
            graph,
            "--version",
            name,
            "--cost-limit",
            "0.50",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert captured.err.strip() == f"mapping version {name} is unavailable"
    assert "Traceback" not in captured.err
    assert calls["n"] == 0


def test_mapping_run_one_cli_rejects_non_numeric_cost_limit(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["mapping", "run-one", "--cost-limit", "abc", "--json"])
    err = capsys.readouterr().err
    assert code == 2
    assert "cost" in err.lower()
