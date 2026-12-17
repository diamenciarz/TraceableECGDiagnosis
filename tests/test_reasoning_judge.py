"""Reasoning-check table. The judge client is a fake. No model is called."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest

from app.evaluation_service import check_result
from app.reasoning_judge import (
    PROMPT_PATH,
    JudgeReply,
    list_judges,
    load_prompt,
    run_reasoning_judge,
    show_judge_table,
    split_trace,
)
from ecgpipeline import cli, llm_settings


REPORT_TOKEN = "report-body-token"
SECRET = "sk-test-secret-value"
QUOTE = "alpha-quote-sentence"


def _clock() -> datetime:
    return datetime(2026, 10, 23, 12, 0, tzinfo=timezone.utc)


def _write_graph(root: Path) -> None:
    graph = nx.DiGraph()
    graph.add_node("DxA", type="Diagnosis", Name="DxA")
    graph.add_node("R1", type="Rule", Name="R1")
    graph.add_node(
        "F1",
        type="ECG",
        Name="F1",
        quote=json.dumps({
            "section_id": "sec",
            "start": 0,
            "end": 20,
            "span_kind": "prose",
            "text": QUOTE,
        }),
    )
    graph.add_edge("R1", "DxA", relationship="results_in")
    graph.add_edge("F1", "R1", relationship="input")
    path = root / "demo" / "Graph.graphml"
    path.parent.mkdir(parents=True)
    nx.write_graphml(graph, path)


def _reason(cited: bool) -> dict:
    citations = [{"kind": "node", "id": "DxA"}] if cited else []
    report = [{"type": "text", "markdown": REPORT_TOKEN}]
    return {
        "api_key": SECRET,
        "log": {
            "report": report,
            "diagnoses": [{
                "name": "DxA",
                "overlay_active": True,
                "motivations": [{"citations": citations}] if cited else [],
            }],
            "allowed_links": [],
            "window_ordinals": [0],
            "cost": {"usd": 0.1},
        },
        "diagnosis_ranking": [{
            "name": "DxA",
            "active": True,
            "citations": citations,
        }],
    }


def _history(*tools: str) -> str:
    lines = []
    for name in tools:
        lines.append(json.dumps({
            "kind": "tool",
            "content": {"name": name, "args": {"id": "F1"}},
        }))
        lines.append(json.dumps({
            "kind": "tool_result",
            "content": {"name": name, "output": f"mean 1.5 {SECRET}"},
        }))
    return "\n".join(lines) + "\n"


def _write_test(
    folder: Path,
    test_id: str,
    signal_id: str,
    *,
    cited: bool,
    tools: tuple[str, ...],
    set_name: str,
) -> None:
    test_dir = folder / "tests" / test_id
    test_dir.mkdir(parents=True)
    (test_dir / "expected.json").write_text(json.dumps({
        "signal_id": signal_id,
        "diagnoses": [{"label": "DxA"}],
        "must_not_call": [{"label": "Blocked"}],
        "set": set_name,
    }), encoding="utf-8")
    (test_dir / "free.json").write_text(json.dumps({
        "result": {"rules": {"visualization": [{
            "rule_name": "R1",
            "satisfied": True,
            "resulting_diagnoses": ["DxA"],
            "features": [{"id": "F1", "value": 1.5}],
        }]}},
        "api_key": SECRET,
    }), encoding="utf-8")
    (test_dir / "reasoning.json").write_text(json.dumps({
        "result": _reason(cited),
        "status": "ran",
    }), encoding="utf-8")
    (test_dir / "run.jsonl").write_text(_history(*tools), encoding="utf-8")
    (test_dir / "report.json").write_text(json.dumps({
        "report": [{"type": "text", "markdown": REPORT_TOKEN}],
        "errors": [],
        "pass": True,
    }), encoding="utf-8")


def _evaluation(root: Path) -> tuple[Path, str]:
    _write_graph(root / "graphs")
    folder = root / "evaluation" / "demo" / "Graph" / "20261020T120000000000Z"
    folder.mkdir(parents=True)
    _write_test(
        folder,
        "uploaded_ptb__one",
        "uploaded:ptb/one",
        cited=True,
        tools=("inspect_feature", "inspect_feature"),
        set_name="tune",
    )
    _write_test(
        folder,
        "uploaded_ptb__two",
        "uploaded:ptb/two",
        cited=False,
        tools=("inspect_rule",),
        set_name="held-out",
    )
    (folder / "tests" / "uploaded_ptb__free").mkdir(parents=True)
    (folder / "tests" / "uploaded_ptb__free" / "free.json").write_text("{}", encoding="utf-8")
    (folder / "evaluation.json").write_text(json.dumps({
        "kb": "demo/Graph.graphml",
        "folder": "demo/Graph/20261020T120000000000Z",
        "created_at": "2026-10-20T12:00:00+00:00",
        "modes": ["free", "reasoning"],
        "tests": [
            {"id": "uploaded_ptb__one", "signal_id": "uploaded:ptb/one", "set": "tune", "order": 0},
            {"id": "uploaded_ptb__two", "signal_id": "uploaded:ptb/two", "set": "held-out", "order": 1},
            {"id": "uploaded_ptb__free", "signal_id": "uploaded:ptb/free", "set": "tune", "order": 2},
        ],
    }), encoding="utf-8")
    return folder, "demo/Graph/20261020T120000000000Z"


def _client(calls: list[str], *, cost: float | None = 0.01, invalid_step: str | None = None) -> object:
    state = {"bad": 0}

    def complete(messages: list[dict[str, str]]) -> JudgeReply:
        calls.append(messages[-1]["content"])
        user = next(message["content"] for message in messages if message.get("role") == "user")
        if invalid_step and user.startswith("Request: step") and f'"id": "{invalid_step}"' in user:
            state["bad"] += 1
            if state["bad"] == 1:
                return JudgeReply(text="not json", cost_usd=cost, prompt_tokens=1, completion_tokens=1)
        body = json.loads(user.split("\n", 1)[1])
        if body["request"] == "trace":
            completeness = "incomplete" if str(body["test_id"]).endswith("two") else "complete"
            return JudgeReply(
                text=json.dumps({
                    "efficiency": None,
                    "efficiency_reason": None,
                    "factuality": None,
                    "factuality_reason": None,
                    "completeness": completeness,
                    "completeness_reason": "Checked the reference.",
                }),
                cost_usd=cost,
                prompt_tokens=3,
                completion_tokens=2,
            )
        efficiency = "redundant" if body["step"]["id"] == "2" else "efficient"
        payload = {
            "efficiency": efficiency,
            "efficiency_reason": "Adds a finding.",
            "factuality": "factual",
            "factuality_reason": "Matches the excerpt.",
            "completeness": None,
            "completeness_reason": None,
        }
        return JudgeReply(
            text="```json\n" + json.dumps(payload) + "\n```",
            cost_usd=cost,
            prompt_tokens=4,
            completion_tokens=2,
        )

    return complete


def _run(root: Path, folder: str, calls: list[str], **kwargs):
    return run_reasoning_judge(
        folder,
        evaluation_root_path=root / "evaluation",
        graph_root=root / "graphs",
        clock=_clock,
        client=_client(calls, cost=kwargs.pop("cost", 0.01), invalid_step=kwargs.pop("invalid_step", None)),
        judge_model=kwargs.pop("judge_model", "anthropic/claude-sonnet-4.5"),
        reasoning_model=kwargs.pop("reasoning_model", "openai/gpt-4o"),
        **{"cost_limit_usd": kwargs.pop("cost_limit_usd", 10.0), **kwargs},
    )


def test_prompt_is_general_and_versioned() -> None:
    body, version, digest = load_prompt()
    raw = PROMPT_PATH.read_text(encoding="utf-8").lower()
    assert version == "reasoning-judge-1"
    assert digest
    for banned in ("stemi", "ptb", "aha", "gpt-4", "medr", "qiu", "openai", "anthropic"):
        assert banned not in raw
    assert "efficiency" in body and "factuality" in body and "completeness" in body
    labels = {item["id"]: item["label"] for item in llm_settings.USE_CASES}
    assert labels["reasoning_judge"] == "Reasoning judge (evaluation)"


def test_split_pairs_a_tool_call_with_its_result_and_adds_the_report() -> None:
    steps = split_trace(
        [
            {"kind": "thought", "content": {"text": "Look at the feature."}},
            {"kind": "tool", "content": {"name": "inspect_feature", "args": {"id": "F1"}}},
            {"kind": "tool_result", "content": {"name": "inspect_feature", "output": "1"}},
            {"kind": "tool_result", "content": {"name": "orphan", "output": "left"}},
        ],
        [{"type": "text", "markdown": "done"}],
    )
    assert [step.id for step in steps] == ["1", "2", "report"]
    assert steps[0].tool == "inspect_feature"
    assert steps[0].thought == "Look at the feature."
    assert steps[0].output == "1"
    assert steps[1].tool == "orphan"
    assert steps[2].kind == "report"


def test_table_micro_averages_steps_and_never_overwrites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", SECRET)
    _folder, relative = _evaluation(tmp_path)
    calls: list[str] = []
    payload = _run(tmp_path, relative, calls)
    assert SECRET not in json.dumps(calls)
    assert REPORT_TOKEN in json.dumps(calls)
    assert QUOTE in json.dumps(calls)
    assert any('"request": "trace"' in text and "F1" in text and "R1" in text for text in calls)
    assert REPORT_TOKEN not in json.dumps({key: value for key, value in payload.items() if key != "text"})
    assert SECRET not in json.dumps(payload)

    by_id = {row["test_id"]: row for row in payload["tests"]}
    assert set(by_id) == {"uploaded_ptb__one", "uploaded_ptb__two"}
    one = by_id["uploaded_ptb__one"]
    two = by_id["uploaded_ptb__two"]
    assert one["set"] == "tune" and two["set"] == "held-out"
    assert one["steps"] == 3 and two["steps"] == 2
    assert one["efficiency"] == pytest.approx(2 / 3)
    assert two["efficiency"] == pytest.approx(1)
    assert one["completeness"] == "complete"
    assert two["completeness"] == "incomplete"
    assert [item["id"] for item in one["reference"][0]["criteria"]] == ["R1", "F1"]
    direct = check_result(
        {"diagnoses": [{"label": "DxA"}], "must_not_call": [{"label": "Blocked"}]},
        _reason(True),
        mode="reasoning",
        graph=nx.read_graphml(tmp_path / "graphs" / "demo" / "Graph.graphml"),
    )
    assert one["checks"]["expected_present"] is direct["checks"]["expected_present"]["pass"]
    assert one["checks"]["every_call_cited"] is True
    assert two["checks"]["every_call_cited"] is False
    assert one["verdict"] == "pass" and two["verdict"] == "fail"

    table = {row["test_id"]: row for row in payload["table"]["rows"]}
    assert table["uploaded_ptb__one"]["efficiency"] == "0.667"
    assert table["uploaded_ptb__two"]["completeness"] == "incomplete"
    assert table["total"]["efficiency"] == "0.800"
    assert table["total"]["factuality"] == "1.000"
    assert table["total"]["completeness"] == "0.500"
    assert table["total"]["steps"] == "5"
    assert table["total"]["expected_present"] == "2/2"
    assert table["total"]["every_call_cited"] == "1/2"
    assert table["total"]["verdict"] == "1/2"
    assert payload["aggregation"]["efficiency"].startswith("Micro-average")
    assert payload["step_split"]["id"] == "tool-call-plus-report-v1"
    assert payload["prompt"]["version"] == "reasoning-judge-1"
    assert payload["cost"]["calls"] == 7
    assert payload["cost"]["usd"] == pytest.approx(0.07)
    assert payload["human_spot_check"].startswith("open question")

    judge_dir = tmp_path / "evaluation" / payload["folder"]
    before = (judge_dir / "judge.json").read_text(encoding="utf-8")
    assert (judge_dir / "table.csv").is_file()
    assert "total" in (judge_dir / "table.md").read_text(encoding="utf-8")
    assert SECRET not in before and REPORT_TOKEN not in before
    again = _run(tmp_path, relative, [])
    assert again["folder"] != payload["folder"]
    assert (judge_dir / "judge.json").read_text(encoding="utf-8") == before
    listed = list_judges(relative, tmp_path / "evaluation")
    assert listed["latest"]["folder"] == again["folder"]
    shown = show_judge_table(payload["folder"], tmp_path / "evaluation")
    assert "0.667" in shown["text"]
    assert REPORT_TOKEN not in shown["text"]


def test_invalid_output_is_retried_once_then_left_unscored(tmp_path: Path) -> None:
    _folder, relative = _evaluation(tmp_path)
    calls: list[str] = []
    payload = _run(tmp_path, relative, calls, tests=["uploaded:ptb/one"], invalid_step="2")
    one = payload["tests"][0]
    scored = {item["id"]: item for item in one["step_scores"]}
    assert scored["2"]["status"] == "scored"
    assert scored["2"]["attempts"] == 2
    assert any("invalid" in text.lower() for text in calls)

    def always_bad(_messages: list[dict[str, str]]) -> JudgeReply:
        return JudgeReply(text="nope", cost_usd=0.0, prompt_tokens=1, completion_tokens=1)

    bad = run_reasoning_judge(
        relative,
        tests=["uploaded_ptb__one"],
        cost_limit_usd=10,
        evaluation_root_path=tmp_path / "evaluation",
        graph_root=tmp_path / "graphs",
        clock=_clock,
        client=always_bad,
        judge_model="anthropic/claude-sonnet-4.5",
        reasoning_model="openai/gpt-4o",
    )
    row = bad["tests"][0]
    assert row["judged_steps"] == 0
    assert row["unscored_steps"] == 3
    assert row["efficiency"] is None
    assert row["completeness"] == "unscored"
    assert all(item["efficiency"] is None for item in row["step_scores"])
    assert "efficient" not in json.dumps(row["step_scores"])


def test_budget_skips_later_tests_and_same_model_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _folder, relative = _evaluation(tmp_path)
    calls: list[str] = []
    limited = _run(tmp_path, relative, calls, cost=0.03, cost_limit_usd=0.02)
    assert [row["status"] for row in limited["tests"]] == ["judged", "skipped (budget)"]
    assert limited["table"]["rows"][1]["completeness"] == "skipped (budget)"
    assert all("uploaded_ptb__two" not in text for text in calls)
    assert limited["tests"][1]["checks"]["expected_present"] is True

    unknown_calls: list[str] = []

    def unknown(messages: list[dict[str, str]]) -> JudgeReply:
        unknown_calls.append(messages[-1]["content"])
        body = json.loads(messages[-1]["content"].split("\n", 1)[1])
        if body["request"] == "trace":
            text = json.dumps({
                "completeness": "complete",
                "completeness_reason": "Enough.",
            })
        else:
            text = json.dumps({
                "efficiency": "efficient",
                "efficiency_reason": "New.",
                "factuality": "factual",
                "factuality_reason": "Matches.",
            })
        return JudgeReply(text=text, cost_usd=None, prompt_tokens=1, completion_tokens=1)

    blinded = run_reasoning_judge(
        relative,
        evaluation_root_path=tmp_path / "evaluation",
        graph_root=tmp_path / "graphs",
        clock=_clock,
        client=unknown,
        judge_model="anthropic/claude-sonnet-4.5",
        reasoning_model="openai/gpt-4o",
        cost_limit_usd=1,
    )
    assert blinded["cost"]["usd_known"] is False
    assert [row["status"] for row in blinded["tests"]] == ["judged", "skipped (budget)"]

    before = list((tmp_path / "evaluation").rglob("judge.json"))
    with pytest.raises(ValueError, match="ye2025justice"):
        run_reasoning_judge(
            relative,
            evaluation_root_path=tmp_path / "evaluation",
            graph_root=tmp_path / "graphs",
            client=lambda _messages: (_ for _ in ()).throw(AssertionError("client must not be called")),
            judge_model="openai/gpt-4o",
            reasoning_model="openai/gpt-4o",
        )
    assert list((tmp_path / "evaluation").rglob("judge.json")) == before

    reasoning_path = tmp_path / "evaluation" / relative / "tests" / "uploaded_ptb__one" / "reasoning.json"
    stored = json.loads(reasoning_path.read_text(encoding="utf-8"))
    stored["result"]["log"]["model"] = "anthropic/claude-sonnet-4.5"
    reasoning_path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="recorded"):
        run_reasoning_judge(
            relative,
            tests=["uploaded_ptb__one"],
            evaluation_root_path=tmp_path / "evaluation",
            graph_root=tmp_path / "graphs",
            client=lambda _messages: (_ for _ in ()).throw(AssertionError("client must not be called")),
            judge_model="anthropic/claude-sonnet-4.5",
            reasoning_model="openai/gpt-4o",
        )
    with pytest.raises(ValueError, match="Set a model"):
        run_reasoning_judge(
            relative,
            evaluation_root_path=tmp_path / "evaluation",
            graph_root=tmp_path / "graphs",
            judge_model="",
            reasoning_model="openai/gpt-4o",
        )
    monkeypatch.setattr(
        "app.reasoning_judge.build_judge_client",
        lambda: (_ for _ in ()).throw(AssertionError("default client must not be built")),
    )
    injected: list[str] = []
    run_reasoning_judge(
        relative,
        tests=["uploaded_ptb__one"],
        cost_limit_usd=10,
        evaluation_root_path=tmp_path / "evaluation",
        graph_root=tmp_path / "graphs",
        clock=_clock,
        client=_client(injected),
        judge_model="google/gemini-2.5-pro",
        reasoning_model="openai/gpt-4o",
    )
    assert injected


def test_cli_and_api_print_the_table_without_the_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder, relative = _evaluation(tmp_path)
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", tmp_path / "evaluation")
    monkeypatch.setattr("app.config.settings.graph_root", tmp_path / "graphs")
    calls: list[str] = []

    def connection_for(use_case: str, settings: object = None) -> SimpleNamespace:
        models = {
            "reasoning_judge": "anthropic/claude-sonnet-4.5",
            "diagnosis_reasoning": "openai/gpt-4o",
        }
        return SimpleNamespace(model=models[use_case], api_key=SECRET)

    monkeypatch.setattr("ecgpipeline.llm_settings.connection_for", connection_for)
    monkeypatch.setattr("app.reasoning_judge.build_judge_client", lambda: _client(calls))
    code = cli.main(["evaluate", "judge", relative, "--cost-limit", "1", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    body = json.loads(captured.out)
    assert body["judge_model"] == "anthropic/claude-sonnet-4.5"
    assert REPORT_TOKEN not in captured.out
    assert SECRET not in captured.out
    assert captured.err == ""

    shown = cli.main(["evaluate", "judge-show", body["folder"]])
    text = capsys.readouterr().out
    assert shown == 0
    assert "uploaded_ptb__one" in text
    assert "total" in text
    assert REPORT_TOKEN not in text

    missing = cli.main(["evaluate", "judge", relative, "--tests", "uploaded:ptb/free"])
    assert missing == 1
    assert "reasoning result" in capsys.readouterr().err

    bad_cost = cli.main(["evaluate", "judge", relative, "--cost-limit", "abc"])
    assert bad_cost == 2
    assert "usd amount" in capsys.readouterr().err.lower()

    monkeypatch.setattr(
        "ecgpipeline.llm_settings.connection_for",
        lambda use_case, settings=None: SimpleNamespace(model="openai/gpt-4o", api_key=SECRET),
    )
    refused = cli.main(["evaluate", "judge", relative])
    assert refused == 1
    assert "ye2025justice" in capsys.readouterr().err

    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    response = client.get("/api/evaluation/judge", params={"folder": relative})
    assert response.status_code == 200
    latest = response.json()["latest"]
    assert latest["table"]["rows"][-1]["test_id"] == "total"
    assert REPORT_TOKEN not in response.text
    assert SECRET not in response.text
    absent = client.get("/api/evaluation/judge", params={"folder": "missing/run"})
    assert absent.status_code == 404
    assert folder.is_dir()
