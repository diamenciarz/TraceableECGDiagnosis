"""Finding-claim judge. No live model calls."""

from __future__ import annotations

import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from graph_building.cost import load_cost_series
from graph_building.finding_check import (
    FINDING_CHECK_ROLE,
    FINDING_CHECK_USE_CASE,
    check_finding_quotes,
    default_finding_judge,
    normalize_judge_verdict,
)
from graph_building.workers import attach_worker_costs, is_subagent_row
from ecgpipeline import llm_settings
from run_records.context import bound_agent


def test_normalize_judge_verdict_reads_supported_and_reason():
    assert normalize_judge_verdict('{"supported": true, "reason": "ok"}') == {
        "supported": True,
        "reason": "ok",
    }
    wrapped = normalize_judge_verdict('prefix {"supported": false, "reason": "too thin"} suffix')
    assert wrapped == {"supported": False, "reason": "too thin"}


def test_check_finding_quotes_uses_injected_judge():
    def judge(claim: str, quotes: list[str]) -> dict:
        assert claim == "The interval is prolonged."
        assert quotes == ["The zedq interval is prolonged."]
        return {"supported": False, "reason": "Different measure."}

    verdict = check_finding_quotes(
        "The interval is prolonged.",
        ["The zedq interval is prolonged."],
        judge=judge,
    )
    assert verdict == {"supported": False, "reason": "Different measure."}


def test_default_judge_uses_kb_finding_check(monkeypatch):
    seen: list[str] = []

    class _Reply:
        content = json.dumps({"supported": True, "reason": "ok"})

    class _Model:
        def invoke(self, _messages, **_kwargs):
            return _Reply()

    def fake_chat(use_case, **_kwargs):
        seen.append(use_case)
        return _Model()

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", fake_chat)
    verdict = default_finding_judge("A zedq token is named.", ["QUOTEBODYTOKEN"])
    assert seen == [FINDING_CHECK_USE_CASE]
    assert verdict["supported"] is True


def test_finding_check_appends_cost_row_tagged_with_worker(tmp_path, monkeypatch):
    fake = FakeListChatModel(
        responses=['{"supported": true, "reason": "quotes support the claim."}']
    )
    monkeypatch.setattr(
        "ecgpipeline.llm_settings.chat_openai",
        lambda use_case, **_kwargs: fake,
    )
    with bound_agent(
        tmp_path,
        agent_id="worker-001",
        parent_id="lead-1",
        role="worker",
        checkpoint_index=0,
        turn=2,
    ):
        verdict = default_finding_judge("A zedq token is named.", ["QUOTEBODYTOKEN"])
    assert verdict["supported"] is True
    rows = load_cost_series(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["agent_id"] == "worker-001"
    assert row["parent_id"] == "lead-1"
    assert row["role"] == FINDING_CHECK_ROLE
    assert is_subagent_row(row)
    workers = attach_worker_costs([{"id": "worker-001"}], rows)
    assert workers[0]["prompt_tokens"] == row["prompt_tokens"]
    assert workers[0]["completion_tokens"] == row["completion_tokens"]


def test_use_case_is_selectable():
    assert "kb_finding_check" in llm_settings.USE_CASE_IDS
    row = next(item for item in llm_settings.USE_CASES if item["id"] == "kb_finding_check")
    assert row["label"] == "Build Knowledge Base finding check"
    assert "quotes support its claim" in row["description"]
    assert "cheaper" in row["description"]
    assert row["catalog"] == "chat"
    assert row["empty_means_default"] is True
    assert "kb_finding_check" in llm_settings.EMPTY_MEANS_DEFAULT
    assert llm_settings.settings_status()["models"]["kb_finding_check"] == ""
    assert any(
        item["id"] == "kb_finding_check"
        for item in llm_settings.settings_status()["use_cases"]
    )
