"""Judge whether a worker's quotes support its claim.

The judge is a callable so tests pass a fake and never call a model.
Production uses the ``kb_finding_check`` LLM use case and writes
one ``model_call`` step record per call, tagged with the worker that submitted
the finding.
"""

from __future__ import annotations

import inspect
import json
from typing import Any, Callable

FindingJudge = Callable[..., dict[str, Any]]

FINDING_CHECK_USE_CASE = "kb_finding_check"
FINDING_CHECK_ROLE = "finding_check"

FINDING_CHECK_PROMPT = (
    "You check whether the quoted passages support one claim. "
    "You see the claim, the quotes, and any existing graph nodes that already "
    "say something similar. Answer JSON "
    '{"supported": true or false, "reason": "one short sentence", '
    '"overlap": true or false}. '
    "Set overlap true when a listed existing node already covers the claim. "
    "Overlap is a flag only; it does not reject the finding."
)


def normalize_judge_verdict(raw: Any) -> dict[str, Any]:
    """Turn a judge reply into ``{supported: bool, reason: str, overlap?: bool}``."""
    payload = raw
    if isinstance(raw, str):
        payload = _parse_json_object(raw)
    if not isinstance(payload, dict):
        return {"supported": False, "reason": "Finding check reply was not JSON."}
    supported = payload.get("supported")
    if supported is None:
        supported = payload.get("supports")
    if isinstance(supported, str):
        supported = supported.strip().lower() in {"true", "yes", "1"}
    reason = str(payload.get("reason") or "").strip()
    if not reason:
        reason = (
            "The quotes support the claim."
            if supported
            else "The quotes do not support the claim."
        )
    verdict: dict[str, Any] = {"supported": bool(supported), "reason": reason}
    if "overlap" in payload:
        overlap = payload.get("overlap")
        if isinstance(overlap, str):
            overlap = overlap.strip().lower() in {"true", "yes", "1"}
        verdict["overlap"] = bool(overlap)
    return verdict


def check_finding_quotes(
    claim: str,
    quotes: list[str],
    *,
    judge: FindingJudge | None = None,
    overlap_nodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return whether ``quotes`` support ``claim``. Tests pass ``judge``."""
    nodes = list(overlap_nodes or [])
    if judge is not None:
        return normalize_judge_verdict(_call_judge(judge, claim, list(quotes), nodes))
    return default_finding_judge(claim, quotes, overlap_nodes=nodes)


def default_finding_judge(
    claim: str,
    quotes: list[str],
    overlap_nodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Production judge: one ``kb_finding_check`` model call."""
    payload: dict[str, Any] = {"claim": claim, "quotes": list(quotes)}
    if overlap_nodes:
        payload["existing_nodes"] = list(overlap_nodes)
    return normalize_judge_verdict(_default_finding_llm_reply(payload))


def _call_judge(
    judge: FindingJudge,
    claim: str,
    quotes: list[str],
    overlap_nodes: list[dict[str, Any]],
) -> Any:
    kwargs: dict[str, Any] = {}
    try:
        params = inspect.signature(judge).parameters
    except (TypeError, ValueError):
        params = {}
    names = set(params)
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in params.values()):
        kwargs["overlap_nodes"] = overlap_nodes
    elif "overlap_nodes" in names:
        kwargs["overlap_nodes"] = overlap_nodes
    elif "overlap" in names:
        kwargs["overlap"] = overlap_nodes
    return judge(claim, quotes, **kwargs)


def _llm_model_name(llm: Any) -> str:
    value = getattr(llm, "model_name", None) or getattr(llm, "model", None)
    text = str(value or "").strip()
    return text if text else FINDING_CHECK_USE_CASE


def _default_finding_llm_reply(payload: dict[str, Any]) -> Any:
    from langchain_core.messages import HumanMessage, SystemMessage
    from ecgpipeline.llm_settings import chat_openai
    from graph_building.cost import RunCostCallback
    from run_records.context import bound_agent, current_agent

    llm = chat_openai(FINDING_CHECK_USE_CASE, role=FINDING_CHECK_ROLE)
    messages = [
        SystemMessage(content=FINDING_CHECK_PROMPT),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ]
    agent = current_agent()
    if agent is None or not agent.run_dir:
        response = llm.invoke(messages)
        return getattr(response, "content", None) or response
    callback = RunCostCallback(agent.run_dir, _llm_model_name(llm))
    with bound_agent(
        agent.run_dir,
        agent_id=agent.agent_id,
        parent_id=agent.parent_id,
        role=FINDING_CHECK_ROLE,
        checkpoint_index=agent.checkpoint_index,
        turn=agent.turn,
    ):
        response = llm.invoke(messages, config={"callbacks": [callback]})
    return getattr(response, "content", None) or response


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = str(text or "").strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(stripped[start : end + 1])
            except json.JSONDecodeError:
                return {}
        else:
            return {}
    return payload if isinstance(payload, dict) else {}
