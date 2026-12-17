"""kb_matching V1: diagnoses, then one rule worker per matched pair.

This is a composition of the shared harness (WorkerSpec, ToolContract,
stream_worker_messages, WorkerPool). It does not cap card text and it does
not write the earlier matcher's cache.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import yaml
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from ecgpipeline.paid_attempt import scope_each_call
from agent_harness.tool_contracts import ToolContract, ToolContractSpec
from agent_harness.worker_pool import WorkerPool
from agent_harness.worker_spec import WorkerPrompt, WorkerSpec, WorkerTaskMessage, WorkerTools, WorkerOutput
from agent_harness.worker_stream import stream_worker_messages
from run_records.context import bound_agent

AGENT_PATH = Path(__file__).resolve().parent
_STOP_NAMES = frozenset({
    "CostLimitReached",
    "PriceUnknown",
    "UnscopedPaidCall",
    "StreamingNotSupported",
})


def _load_config() -> dict[str, Any]:
    path = AGENT_PATH / "config.yaml"
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return loaded if isinstance(loaded, dict) else {}


def _spec(name: str, prompt_file: str) -> WorkerSpec:
    return WorkerSpec(
        name=name,
        prompt=WorkerPrompt(file=prompt_file),
        skills=("match",),
        tools=WorkerTools(),
        output=WorkerOutput(),
        task_message=WorkerTaskMessage(),
        include_shared_case=False,
    )


class OneToOneLedger:
    """Ids are used at most once. Leftovers stay undecided, never unmatched."""

    def __init__(self, ids_a: list[str], ids_b: list[str]) -> None:
        self.left = [str(item) for item in ids_a if str(item).strip()]
        self.right = [str(item) for item in ids_b if str(item).strip()]
        self.used_a: set[str] = set()
        self.used_b: set[str] = set()
        self.pairs: list[dict[str, str]] = []

    def record(self, action: str, a: str, b: str, reason: str) -> dict[str, Any]:
        left = str(a or "").strip()
        right = str(b or "").strip()
        if str(action or "").strip() != "match":
            return {"ok": False, "error": "action must be match", **self.leftovers()}
        if left not in self.left or right not in self.right:
            return {"ok": False, "error": "unknown id", **self.leftovers()}
        if left in self.used_a or right in self.used_b:
            return {"ok": False, "error": "already used", **self.leftovers()}
        self.used_a.add(left)
        self.used_b.add(right)
        self.pairs.append({"a": left, "b": right, "reason": str(reason or "")})
        return {"ok": True, "error": "", **self.leftovers()}

    def leftovers(self) -> dict[str, list[str]]:
        return {
            "undecided_a": [item for item in self.left if item not in self.used_a],
            "undecided_b": [item for item in self.right if item not in self.used_b],
        }

    def finish(self) -> str | dict[str, Any]:
        left = self.leftovers()
        if left["undecided_a"] or left["undecided_b"]:
            return {"ok": False, **left}
        return "done"


def _tools(ledger: OneToOneLedger) -> list[Any]:
    @tool
    def record_match(action: str, a: str, b: str, reason: str) -> str:
        """Record one accepted pair. a and b are ids from the task."""
        return json.dumps(ledger.record(action, a, b, reason), ensure_ascii=False)

    @tool
    def finish() -> str:
        """Finish this task. Returns leftovers, or done when every id is decided."""
        result = ledger.finish()
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False)

    return ToolContract.apply([record_match, finish], ToolContractSpec())


def _is_stop(exc: BaseException) -> bool:
    return any(name in _STOP_NAMES for name in (cls.__name__ for cls in type(exc).__mro__))


def _default_llm() -> Any:
    from ecgpipeline.llm_settings import chat_openai

    return chat_openai("diagnosis_matching", timeout=120, max_retries=2)


def _too_large(text: str, context_length: int) -> bool:
    if context_length <= 0:
        return False
    return len(text.encode("utf-8")) > int(context_length)


def _run_worker(
    *,
    spec: WorkerSpec,
    task_text: str,
    ledger: OneToOneLedger,
    llm_factory: Callable[[], Any],
    run_root: Path,
    worker_id: str,
    recursion_limit: int,
    pool: WorkerPool | None,
) -> dict[str, Any]:
    llm = scope_each_call(llm_factory())
    if pool is not None:
        pool.bind(llm)
    agent = create_agent(llm, _tools(ledger), system_prompt=spec.system_prompt_text(AGENT_PATH))
    try:
        with bound_agent(run_root, agent_id=worker_id, parent_id="kb_matching", role="worker"):
            stream_worker_messages(
                agent,
                [HumanMessage(content=task_text)],
                run_path=run_root,
                skip_system=True,
                stream_config={"recursion_limit": int(recursion_limit)},
            )
    except Exception as exc:
        if _is_stop(exc):
            raise
        if type(exc).__name__ == "GraphRecursionError":
            return {
                "status": "incomplete_decisions",
                "pairs": list(ledger.pairs),
                **ledger.leftovers(),
            }
        raise
    left = ledger.leftovers()
    if left["undecided_a"] or left["undecided_b"]:
        return {"status": "incomplete_decisions", "pairs": list(ledger.pairs), **left}
    return {"status": "complete", "pairs": list(ledger.pairs), **left}


def _diagnosis_text(open_a: list[dict[str, Any]], open_b: list[dict[str, Any]]) -> str:
    def block(side: str, rows: list[dict[str, Any]]) -> str:
        lines = [f"{side}:"]
        for row in rows:
            lines.append(f"- id: {row.get('id')} name: {row.get('name')}")
            description = str(row.get("description") or "").strip()
            if description:
                lines.append(description)
        return "\n".join(lines)

    return "Match these diagnoses.\n" + block("A", open_a) + "\n" + block("B", open_b)


def _rule_text(pair: dict[str, str], rules_a: list[dict[str, Any]], rules_b: list[dict[str, Any]]) -> str:
    def block(side: str, rows: list[dict[str, Any]]) -> str:
        lines = [f"{side}:"]
        for row in rows:
            lines.append(
                f"- id: {row.get('id')} formula: {row.get('formula')} text: {row.get('text')}"
            )
        return "\n".join(lines)

    return (
        f"Rule pair a={pair.get('a')} b={pair.get('b')}.\n"
        + block("A", rules_a)
        + "\n"
        + block("B", rules_b)
    )


def _rules_for(cards: list[dict[str, Any]], node_id: str) -> list[dict[str, Any]]:
    for card in cards:
        if str(card.get("id") or "") == node_id:
            rules = card.get("rules")
            return [item for item in rules if isinstance(item, dict)] if isinstance(rules, list) else []
    return []


def run(
    packet: dict[str, Any],
    *,
    llm_factory: Callable[[], Any] | None = None,
    run_root: Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Diagnoses first, then rule workers. Exact pairs are already closed."""
    cfg = dict(_load_config())
    if isinstance(config, dict):
        cfg.update(config)
    factory = llm_factory or _default_llm
    root = Path(run_root) if run_root is not None else AGENT_PATH
    recursion = int(cfg.get("recursion_limit") or 40)
    context_length = int(cfg.get("context_length") or 0)
    open_a = [item for item in (packet.get("open_a") or []) if isinstance(item, dict)]
    open_b = [item for item in (packet.get("open_b") or []) if isinstance(item, dict)]
    diagnosis_text = _diagnosis_text(open_a, open_b)
    if _too_large(diagnosis_text, context_length):
        return {
            "status": "incomplete",
            "incomplete_decisions": True,
            "reason": "input_too_large",
            "pairs": [],
            "rules": [],
            "undecided_a": [str(item.get("id") or "") for item in open_a],
            "undecided_b": [str(item.get("id") or "") for item in open_b],
        }
    if not open_a and not open_b:
        return {"status": "complete", "pairs": [], "rules": [], "undecided_a": [], "undecided_b": []}

    pool = WorkerPool.from_config(cfg)
    diagnosis = _spec("kb_match_diagnosis", "diagnoses")
    ledger = OneToOneLedger(
        [str(item.get("id") or "") for item in open_a],
        [str(item.get("id") or "") for item in open_b],
    )
    try:
        diagnosed = _run_worker(
            spec=diagnosis,
            task_text=diagnosis_text,
            ledger=ledger,
            llm_factory=factory,
            run_root=root,
            worker_id="kb-match:diagnoses",
            recursion_limit=recursion,
            pool=pool,
        )
        if diagnosed["status"] != "complete":
            return {
                "status": "incomplete",
                "incomplete_decisions": True,
                "reason": diagnosed["status"],
                "pairs": diagnosed["pairs"],
                "rules": [],
                "undecided_a": diagnosed["undecided_a"],
                "undecided_b": diagnosed["undecided_b"],
            }
        rule_spec = _spec("kb_match_rules", "rules")
        rule_results: list[dict[str, Any]] = []
        futures = []
        for pair in diagnosed["pairs"]:
            rules_a = _rules_for(open_a, pair["a"])
            rules_b = _rules_for(open_b, pair["b"])
            if not rules_a or not rules_b:
                continue
            text = _rule_text(pair, rules_a, rules_b)
            if _too_large(text, context_length):
                rule_results.append({
                    "diagnosis_a": pair["a"],
                    "diagnosis_b": pair["b"],
                    "status": "input_too_large",
                    "pairs": [],
                })
                continue
            rule_ledger = OneToOneLedger(
                [str(item.get("id") or "") for item in rules_a],
                [str(item.get("id") or "") for item in rules_b],
            )
            worker_id = f"kb-match:rules:{pair['a']}:{pair['b']}"

            def _one(
                ledger: OneToOneLedger = rule_ledger,
                task_text: str = text,
                worker_id: str = worker_id,
                pair: dict[str, str] = pair,
            ) -> dict[str, Any]:
                outcome = _run_worker(
                    spec=rule_spec,
                    task_text=task_text,
                    ledger=ledger,
                    llm_factory=factory,
                    run_root=root,
                    worker_id=worker_id,
                    recursion_limit=recursion,
                    pool=pool,
                )
                return {"diagnosis_a": pair["a"], "diagnosis_b": pair["b"], **outcome}

            if pool is None:
                rule_results.append(_one())
            else:
                futures.append(pool.submit(_one))
        for future in futures:
            rule_results.append(future.result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    incomplete = [
        item for item in rule_results
        if item.get("status") not in {"complete", "input_too_large"}
    ]
    return {
        "status": "incomplete" if incomplete else "complete",
        "incomplete_decisions": bool(incomplete),
        "pairs": diagnosed["pairs"],
        "rules": rule_results,
        "undecided_a": [],
        "undecided_b": [],
    }
