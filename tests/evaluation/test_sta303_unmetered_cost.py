"""STA-303: unrecorded per-call cost is charged and stops the job."""

from __future__ import annotations


import pytest

from app.evaluation_cost import (
    CostLimitReached,
    job_budget,
    raise_if_spent,
)

UNMETERED_USD = 0.42
UNMETERED_REASON = "cost not recorded per call"
ROW_USD = 0.17


def test_charge_unmetered_is_in_spent_and_blocks_new_calls(tmp_path) -> None:
    with job_budget(10, run_path=tmp_path) as budget:
        budget.begin_call()
        extra = budget.charge_unmetered(UNMETERED_USD, reason=UNMETERED_REASON)
        budget.finish_call()
        assert extra["usd"] == pytest.approx(UNMETERED_USD)
        assert extra["calls"] == 0
        assert budget.unmetered_usd == pytest.approx(UNMETERED_USD)
        assert budget.spent()["usd"] == pytest.approx(UNMETERED_USD)
        assert budget.in_flight == 0
        assert budget.blocks()
        assert budget.stop_reason == UNMETERED_REASON
        with pytest.raises(CostLimitReached):
            raise_if_spent()
        with pytest.raises(CostLimitReached):
            budget.begin_call()


