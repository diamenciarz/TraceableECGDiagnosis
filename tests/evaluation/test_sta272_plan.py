"""STA-272 plan unit tests: cache keys and PHASE_ORDER."""

from __future__ import annotations

from evaluation.plan import (
    PHASE_ORDER,
    STEP_IDS,
    step_cache_key,
)


def test_changed_agent_kb_strategy_context_make_new_keys() -> None:
    base_rules = {
        "values_key": "ck1:v",
        "kb_hash": "kb1:aaaa",
        "scripts_hash": "sc1",
        "delineation_key": "dk1:d",
        "strategy": "NeurokitProminence",
    }
    base_reason = {
        "signal_content": "sh1:aaa",
        "documents_hash": "dh1:docs",
        "kb_hash": "kb1:aaaa",
        "model_id": "m1",
        "prompt_version": "V5",
        "delineation_key": "dk1:d",
        "values_key": "ck1:v",
    }
    rules = step_cache_key("rules", base_rules)
    reason = step_cache_key("reasoning", base_reason)
    assert step_cache_key("rules", {**base_rules, "kb_hash": "kb1:bbbb"}) != rules
    assert step_cache_key("rules", {**base_rules, "strategy": "dwt"}) != rules
    assert step_cache_key("reasoning", {**base_reason, "prompt_version": "V6"}) != reason
    assert step_cache_key("reasoning", {**base_reason, "documents_hash": "dh1:other"}) != reason
    judge = step_cache_key(
        "judge",
        {
            "reasoning_key": reason,
            "reasoning_result_hash": "ck1:ra",
            "judge_model_id": "jg1",
            "judge_prompt_version": "v1",
        },
    )
    assert (
        step_cache_key(
            "judge",
            {
                "reasoning_key": reason,
                "reasoning_result_hash": "ck1:ra",
                "judge_model_id": "jg2",
                "judge_prompt_version": "v1",
            },
        )
        != judge
    )
    assert (
        step_cache_key(
            "judge",
            {
                "reasoning_key": reason,
                "reasoning_result_hash": "ck1:ra",
                "judge_model_id": "jg1",
                "judge_prompt_version": "v2",
            },
        )
        != judge
    )
    assert (
        step_cache_key(
            "judge",
            {
                "reasoning_key": reason,
                "reasoning_result_hash": "ck1:rb",
                "judge_model_id": "jg1",
                "judge_prompt_version": "v1",
            },
        )
        != judge
    )


def test_ground_truth_edit_keeps_keys_except_gt_delineation() -> None:
    delin = step_cache_key(
        "delineation",
        {"signal_content": "sh1:aaa", "strategy": "NeurokitProminence", "ground_truth_hash": "gt1", "loading": "ld1:x"},
    )
    assert (
        step_cache_key(
            "delineation",
            {"signal_content": "sh1:aaa", "strategy": "NeurokitProminence", "ground_truth_hash": "gt2", "loading": "ld1:x"},
        )
        == delin
    )
    gt = step_cache_key(
        "delineation",
        {"signal_content": "sh1:aaa", "strategy": "ground_truth", "ground_truth_hash": "gt1", "loading": "ld1:x"},
    )
    assert (
        step_cache_key(
            "delineation",
            {"signal_content": "sh1:aaa", "strategy": "ground_truth", "ground_truth_hash": "gt2", "loading": "ld1:x"},
        )
        != gt
    )
    rules = step_cache_key(
        "rules",
        {
            "values_key": "ck1:v",
            "kb_hash": "kb1:aaaa",
            "scripts_hash": "sc1",
            "delineation_key": "dk1:d",
            "strategy": "NeurokitProminence",
        },
    )
    assert "ground_truth" not in (
        "values_key",
        "kb_hash",
        "scripts_hash",
        "delineation_key",
        "strategy",
    )
    assert rules == step_cache_key(
        "rules",
        {
            "values_key": "ck1:v",
            "kb_hash": "kb1:aaaa",
            "scripts_hash": "sc1",
            "delineation_key": "dk1:d",
            "strategy": "NeurokitProminence",
            "ground_truth_hash": "ignored",
        },
    )


def test_phase_order_is_exactly_four() -> None:
    assert PHASE_ORDER == (
        ("delineation", False),
        ("rules", True),
        ("reasoning", True),
        ("judge", True),
    )
    assert [step for step, _paid in PHASE_ORDER] == list(STEP_IDS)
    assert [paid for _step, paid in PHASE_ORDER] == [False, True, True, True]
    assert "patient_values" not in STEP_IDS

