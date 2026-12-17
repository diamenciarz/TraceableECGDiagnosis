import json
from types import SimpleNamespace

from literature.extractor.agent import ExtractorState, llm_transform_page
from literature.extractor.cost import (
    append_cost,
    cost_summary,
    load_cost_series,
    reset_cost_log,
    usage_from_response,
)


def _message(*, cost: float | str | None, prompt: int = 1000, completion: int = 40) -> SimpleNamespace:
    token_usage: dict = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
    }
    if cost is not None:
        token_usage["cost"] = cost
    return SimpleNamespace(
        usage_metadata={"input_tokens": prompt, "output_tokens": completion},
        response_metadata={"token_usage": token_usage},
        llm_output=None,
    )


def test_usage_from_response_reads_openrouter_cost():
    usage = usage_from_response(_message(cost=0.00123456))
    assert usage["prompt"] == 1000
    assert usage["completion"] == 40
    assert usage["cost"] == 0.00123456


def test_usage_from_response_reads_cost_from_raw_payload():
    usage = usage_from_response({"parsed": {"body": "x"}, "raw": _message(cost=0.42, prompt=12, completion=3)})
    assert usage == {
        "prompt": 12,
        "completion": 3,
        "reasoning": 0,
        "cached": 0,
        "cache_write": 0,
        "cost": 0.42,
    }


def test_usage_from_response_without_cost_keeps_tokens():
    usage = usage_from_response(_message(cost=None, prompt=250, completion=12))
    assert usage["prompt"] == 250
    assert usage["completion"] == 12
    assert usage["cost"] is None


def test_append_cost_writes_provider_source(tmp_path):
    path = tmp_path / "cost.jsonl"
    row = append_cost(
        path,
        model="openai/gpt-5.6-luna",
        prompt_tokens=1000,
        completion_tokens=40,
        phase="page-1",
        usd=0.00123456,
    )
    assert row["cost_usd"] == 0.00123456
    assert row["usd_source"] == "provider"
    stored = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert stored["cost_usd"] == 0.00123456
    assert stored["usd_source"] == "provider"
    assert "input_usd_per_million" not in stored
    assert "output_usd_per_million" not in stored


def test_append_cost_without_usd_records_tokens_only(tmp_path):
    path = tmp_path / "cost.jsonl"
    append_cost(path, model="local", prompt_tokens=250, completion_tokens=12, phase="page-1")
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert "cost_usd" not in row
    assert "usd_source" not in row
    summary = cost_summary(load_cost_series(path))
    assert summary["cost_known"] is False
    assert summary["total_usd"] is None
    assert summary["prompt_tokens"] == 250
    assert summary["completion_tokens"] == 12


def test_estimated_rows_are_not_treated_as_a_charge(tmp_path):
    path = tmp_path / "cost.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({
                    "prompt_tokens": 3000,
                    "completion_tokens": 90,
                    "usd": 0.8,
                    "input_usd_per_million": 0.2,
                    "output_usd_per_million": 1.2,
                }),
                json.dumps({
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "usd": 0.01,
                    "usd_source": "provider",
                }),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary = cost_summary(load_cost_series(path))
    assert summary["cost_known"] is True
    assert summary["total_usd"] == 0.01
    assert summary["prompt_tokens"] == 100
    assert summary["completion_tokens"] == 10


def test_provider_cost_shown_when_some_calls_omit_usd(tmp_path):
    path = tmp_path / "cost.jsonl"
    append_cost(path, model="openai/gpt-6-luna-pro", prompt_tokens=10, completion_tokens=1, usd=0.1, phase="page-1")
    append_cost(path, model="openai/gpt-6-luna-pro", prompt_tokens=20, completion_tokens=2, phase="page-2")
    summary = cost_summary(load_cost_series(path))
    assert summary["cost_known"] is True
    assert summary["total_usd"] == 0.1
    assert summary["prompt_tokens"] == 30
    assert summary["completion_tokens"] == 3


def test_reset_cost_log_keeps_toc_rows(tmp_path):
    path = tmp_path / "cost.jsonl"
    append_cost(path, model="m", prompt_tokens=1, completion_tokens=1, usd=0.01, phase="plan-page-1")
    append_cost(path, model="m", prompt_tokens=2, completion_tokens=2, usd=0.02, phase="outline")
    append_cost(path, model="m", prompt_tokens=3, completion_tokens=3, usd=0.03, phase="page-1")
    reset_cost_log(path, keep_toc=True)
    summary = cost_summary(load_cost_series(path))
    assert summary["prompt_tokens"] == 3
    assert summary["total_usd"] == 0.03
    phases = [row["phase"] for row in summary["points"]]
    assert phases == ["plan-page-1", "outline"]


def test_reset_cost_log_clears_for_new_toc(tmp_path):
    path = tmp_path / "cost.jsonl"
    append_cost(path, model="m", prompt_tokens=1, completion_tokens=1, usd=0.01, phase="page-1")
    reset_cost_log(path, keep_toc=False)
    assert path.is_file() is False


def test_provider_charges_sum(tmp_path):
    path = tmp_path / "cost.jsonl"
    append_cost(path, model="openai/gpt-5.6-luna", prompt_tokens=10, completion_tokens=1, usd=0.1)
    append_cost(path, model="openai/gpt-5.6-luna", prompt_tokens=20, completion_tokens=2, usd=0.25)
    summary = cost_summary(load_cost_series(path))
    assert summary["cost_known"] is True
    assert summary["total_usd"] == 0.35
    assert summary["prompt_tokens"] == 30
    assert summary["completion_tokens"] == 3


def test_zero_provider_cost_is_a_real_charge(tmp_path):
    path = tmp_path / "cost.jsonl"
    append_cost(path, model="openai/gpt-5.6-luna", prompt_tokens=8, completion_tokens=1, usd=0)
    summary = cost_summary(load_cost_series(path))
    assert summary["cost_known"] is True
    assert summary["total_usd"] == 0.0


class _FakeStructured:
    def invoke(self, _messages):
        return {
            "parsed": {"body": "copied"},
            "raw": _message(cost=0.003, prompt=10, completion=2),
        }


class _FakeLlm:
    def with_structured_output(self, _model_cls, include_raw=True):
        return _FakeStructured()


def test_llm_transform_page_returns_provider_cost():
    parsed, prompt, completion, usd = llm_transform_page(
        page_number=1,
        raw="hello",
        instructions="copy",
        state=ExtractorState(),
        llm=_FakeLlm(),
    )
    assert parsed.body == "copied"
    assert prompt == 10
    assert completion == 2
    assert usd == 0.003
