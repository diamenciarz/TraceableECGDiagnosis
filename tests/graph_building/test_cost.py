from tests.helpers.step_fixtures import builder_cost_rows, write_builder_cost_rows
from types import SimpleNamespace

from ecgpipeline.llm_cost import usage_from_response
from graph_building.cost import RunCostCallback, cost_breakdowns, load_cost_series


def _response(*, cost: float | str | None, prompt: int = 1000, completion: int = 40) -> SimpleNamespace:
    token_usage: dict = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "prompt_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 120},
    }
    if cost is not None:
        token_usage["cost"] = cost
    message = SimpleNamespace(
        tool_calls=[{"name": "get_section"}],
        usage_metadata={"input_tokens": prompt, "output_tokens": completion},
        response_metadata={},
    )
    return SimpleNamespace(
        llm_output={"token_usage": token_usage},
        generations=[[SimpleNamespace(message=message)]],
    )


def test_callback_stores_provider_cost_and_ignores_list_price(tmp_path):
    RunCostCallback(tmp_path, "openai/gpt-5.6-luna").on_llm_end(
        _response(cost=0.00123456)
    )
    row = builder_cost_rows(tmp_path)[0]
    assert row["cost_usd"] == 0.00123456
    assert row["usd_source"] == "provider"
    assert row["prompt_tokens"] == 1000
    assert row["completion_tokens"] == 40
    assert row["cached_tokens"] == 800
    assert row["cache_write_tokens"] == 120
    assert "input_usd_per_million" not in row
    assert "output_usd_per_million" not in row


def test_callback_without_cost_records_tokens_only(tmp_path):
    RunCostCallback(tmp_path, "local").on_llm_end(_response(cost=None, prompt=250, completion=12))
    row = builder_cost_rows(tmp_path)[0]
    assert "cost_usd" not in row
    assert "usd" not in row
    assert row["usd_known"] is False
    assert row["usd_source"] == "unknown"
    assert row["prompt_tokens"] == 250
    assert row["completion_tokens"] == 12
    loaded = load_cost_series(tmp_path)
    breakdown = cost_breakdowns(loaded)
    assert breakdown["cost_known"] is False
    assert breakdown["total_usd"] is None
    assert breakdown["prompt_tokens"] == 250
    assert breakdown["completion_tokens"] == 12
    assert row["cached_tokens"] == 800
    assert row["cache_write_tokens"] == 120
    assert breakdown["cached_tokens"] == 250
    assert breakdown["cache_write_tokens"] == 0


def test_estimated_rows_are_not_treated_as_a_charge(tmp_path):
    write_builder_cost_rows(
        tmp_path,
        [
            {
                "prompt_tokens": 3000,
                "completion_tokens": 90,
                "usd": 0.8,
                "input_usd_per_million": 0.2,
                "output_usd_per_million": 1.2,
            },
            {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "usd": 0.01,
                "usd_source": "provider",
            },
        ],
    )
    breakdown = cost_breakdowns(load_cost_series(tmp_path))
    assert breakdown["cost_known"] is False
    assert breakdown["total_usd"] is None
    assert breakdown["prompt_tokens"] == 3100
    assert breakdown["completion_tokens"] == 100


def test_provider_charges_sum(tmp_path):
    callback = RunCostCallback(tmp_path, "openai/gpt-5.6-luna")
    callback.on_llm_end(_response(cost=0.1, prompt=10, completion=1))
    callback.on_llm_end(_response(cost=0.25, prompt=20, completion=2))
    breakdown = cost_breakdowns(load_cost_series(tmp_path))
    assert breakdown["cost_known"] is True
    assert breakdown["total_usd"] == 0.35
    assert breakdown["prompt_tokens"] == 30
    assert breakdown["completion_tokens"] == 3
    assert breakdown["cached_tokens"] == 30
    assert breakdown["cache_write_tokens"] == 0
    assert breakdown["tools"][0]["name"] == "get_section"
    assert breakdown["tools"][0]["usd"] == 0.35


def test_usage_reads_langchain_reasoning_key(tmp_path):
    message = SimpleNamespace(
        tool_calls=[],
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 4,
            "output_token_details": {"reasoning": 7},
        },
        response_metadata={},
    )
    response = SimpleNamespace(
        llm_output={"token_usage": {"prompt_tokens": 10, "completion_tokens": 4}},
        generations=[[SimpleNamespace(message=message)]],
    )
    usage = usage_from_response(response)
    assert usage["reasoning"] == 7
    RunCostCallback(tmp_path, "openai/gpt-5.6").on_llm_end(response)
    row = builder_cost_rows(tmp_path)[0]
    assert row["reasoning_tokens"] == 7


def test_usage_reads_cache_tokens_from_provider_details_or_message_metadata():
    preferred = usage_from_response(_response(cost=0.1))
    assert preferred["cached"] == 800
    assert preferred["cache_write"] == 120
    fallback = SimpleNamespace(
        llm_output=None,
        generations=[[SimpleNamespace(
            message=SimpleNamespace(
                tool_calls=[],
                usage_metadata={
                    "input_tokens": 80,
                    "output_tokens": 4,
                    "input_token_details": {"cache_read": 30, "cache_creation": 5},
                },
                response_metadata={},
            ),
        )]],
    )
    usage = usage_from_response(fallback)
    assert usage["cached"] == 30
    assert usage["cache_write"] == 5
    assert usage["prompt"] == 80
