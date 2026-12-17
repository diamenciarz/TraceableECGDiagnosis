"""live-update-fixes: the worker deadline binds tree workers, is retried once, then the tree is undetermined."""

import time
from pathlib import Path

import openai
import pytest
from langchain_core.messages import HumanMessage

from ecgpipeline import llm_settings
from ecgpipeline.paid_attempt import DEADLINE_MESSAGE_PREFIX
from run_records.context import bound_agent
from tests.test_llm_call_deadline import _client, _trickle_forever, serve  # noqa: F401


@pytest.fixture()
def small_worker_deadline(monkeypatch):
    monkeypatch.setattr(llm_settings, "WORKER_CALL_DEADLINE_S", 0.5)
    monkeypatch.setitem(llm_settings.ROLE_CALL_DEADLINE_S, "worker", 0.5)


def test_tree_worker_without_a_role_is_cut_at_the_worker_deadline_and_retried_once(
    serve, small_worker_deadline, tmp_path
):
    server = serve(_trickle_forever)
    # Client built like the shared builder client: deadline 600, per-read timeout far away.
    llm = _client(server.url, deadline=600.0, retries=6)
    started = time.monotonic()
    # TREE_SPEC workers bind worker_kind="tree" and NO role (lead_worker._kind_bound_role).
    with bound_agent(tmp_path, agent_id="tree:x", worker_kind="tree"):
        with pytest.raises(Exception) as caught:
            llm.invoke([HumanMessage(content="hi")])
    elapsed = time.monotonic() - started
    assert DEADLINE_MESSAGE_PREFIX in str(caught.value) or isinstance(caught.value, openai.APITimeoutError)
    assert server.hits == 2  # one call + exactly one retry, not 1 + 6 transport retries
    assert elapsed < 6.0


def test_tree_ends_undetermined_with_a_reason_when_the_deadline_is_hit_twice(tmp_path):
    from reasoning.lead_worker import STATUS_FINISHED
    from reasoning.workers import run_worker
    from reasoning.run_state import discard_reasoning_run_state
    from tests.reasoning.test_reasoning_workers import ScriptedChatModel, _seed_linked, RHYTHM_ID
    from ecgpipeline.paid_attempt import _deadline_error

    class _DeadlineModel(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            import httpx

            raise _deadline_error(httpx.Request("POST", "http://x/v1"), 120.0)

    state, graph = _seed_linked(tmp_path)
    try:
        outcome = run_worker(state, RHYTHM_ID, llm=_DeadlineModel(responses=[]), graph=graph)
        assert outcome.status == STATUS_FINISHED
        assert outcome.verdict == "undetermined"
        assert "deadline" in (outcome.reasoning or "").lower()
    finally:
        discard_reasoning_run_state(state.run_dir)
