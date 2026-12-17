"""Score saved reasoning traces with an LLM judge and write a check table.

The judge is a separate model from the one that wrote the trace. Tests inject
a fake client. This module does not call a model unless ``client`` is omitted.
"""

from __future__ import annotations

import contextvars
import csv
import hashlib
import io
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import HTTPException, status

from app.evaluation_service import (
    _read_json,
    _redact,
    _stamp,
    _write_json,
    check_result,
)
from app.reasoning_trace import NON_STEP_KINDS, RUN_LOG_NAME, read_run_log

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "reasoning_judge.md"
PROMPT_VERSION_FALLBACK = "reasoning-judge-1"
STEP_SPLIT_ID = "tool-call-plus-report-v1"
STEP_SPLIT_DESCRIPTION = (
    "One step per reasoning tool call in run.jsonl: a tool or tool_call "
    "event, plus the following tool_result when that result is next (a thought "
    "in between stays on the same step). model_call, stage, rejection, and "
    "submission events are not steps. A rejection stays with that call through "
    "its tool_result. A tool_result with no paired call is its own step. A thought "
    "is not a step. The report in report.json is one more step after the tool steps."
)
SKIPPED_BUDGET = "skipped (budget)"
TABLE_COLUMNS = (
    "test_id",
    "set",
    "steps",
    "efficiency",
    "factuality",
    "completeness",
    "unscored_steps",
    "expected_present",
    "must_not_call_absent",
    "every_call_cited",
    "report_valid",
    "verdict",
)
_EFFICIENCY = {"efficient", "redundant"}
_FACTUALITY = {"factual", "inconsistent"}
_COMPLETENESS = {"complete", "incomplete"}
_MODEL_KEYS = ("reasoning_model", "model", "model_name")
_FEATURE_TYPES = {"ECG", "Symptom", "Patient", "Feature"}
_CHECK_NAMES = (
    "expected_present",
    "must_not_call_absent",
    "every_call_cited",
    "report_valid",
)
RUBRIC = {
    "method": "qiu2025medrbench",
    "efficiency": (
        "A step is efficient when it adds something new toward the final diagnosis "
        "in the trace. A step is redundant when it repeats an earlier step or does "
        "not move toward that diagnosis."
    ),
    "factuality": (
        "A step is factual when it is consistent with the KB nodes and quotes it "
        "uses and with the signal findings it was given. Otherwise it is inconsistent."
    ),
    "completeness": (
        "The trace is complete when it checked the criteria and features the KB "
        "links to the expected diagnoses. Otherwise it is incomplete."
    ),
    "reference": (
        "Own choice: for each expected diagnosis, Rule nodes that result in it, "
        "ECG, Symptom, Patient, and Feature nodes that feed those rules or the "
        "diagnosis, and Qualifier nodes that qualify them."
    ),
    "validation_literature": [
        "zheng2023judging",
        "croxford2025judges",
        "szymanski2025limitations",
    ],
    "different_model": "ye2025justice",
    "human_spot_check": "open question; this judge is not claimed to be validated by a human",
}
AGGREGATION = {
    "efficiency": (
        "Micro-average over judged steps: efficient steps divided by steps judged "
        "efficient or redundant. Unscored steps are excluded. The total row sums "
        "steps across tests, then divides once."
    ),
    "factuality": (
        "Micro-average over judged steps: factual steps divided by steps judged "
        "factual or inconsistent. Unscored steps are excluded. The total row sums "
        "steps across tests, then divides once."
    ),
    "completeness": (
        "Mean over tests: complete is 1, incomplete is 0. Unscored and "
        "skipped (budget) tests are excluded."
    ),
}


@dataclass(frozen=True)
class JudgeReply:
    text: str
    cost_usd: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


JudgeClient = Callable[[list[dict[str, str]]], Any]


@dataclass
class _Step:
    id: str
    kind: str
    tool: str | None
    args: Any
    output: Any
    thought: str | None
    report: Any


def load_prompt() -> tuple[str, str, str]:
    """Return the prompt body, its version line, and the SHA-256 of the file."""
    raw = PROMPT_PATH.read_text(encoding="utf-8")
    version = PROMPT_VERSION_FALLBACK
    for line in raw.splitlines():
        if line.lower().startswith("version:"):
            version = line.split(":", 1)[1].strip() or version
            break
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    lines = raw.splitlines()
    if lines and lines[0].lower().startswith("version:"):
        lines = lines[1:]
    body = "\n".join(lines).strip() + "\n"
    return body, version, digest


_JUDGE_RUN_DIR: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "judge_run_dir",
    default=None,
)


@contextmanager
def judge_run_scope(run_dir: Path):
    """Bind the judge model to ``<attempt>/work/judge`` for ``RunCostCallback``."""
    token = _JUDGE_RUN_DIR.set(Path(run_dir))
    try:
        yield
    finally:
        _JUDGE_RUN_DIR.reset(token)


def build_judge_client() -> JudgeClient:
    """One chat completion on the reasoning_judge connection, with provider cost."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from ecgpipeline.llm_cost import usage_from_response
    from ecgpipeline.llm_settings import chat_openai, connection_for
    from app.evaluation_job import frozen_route

    route = frozen_route("reasoning_judge")
    connection = connection_for("reasoning_judge")
    llm = chat_openai(
        "reasoning_judge",
        model=route.get("model") or connection.model,
        provider=route.get("provider") or None,
        base_url=route.get("base_url") or None,
    )

    def complete(messages: list[dict[str, str]]) -> JudgeReply:
        converted = []
        for message in messages:
            content = str(message.get("content") or "")
            if message.get("role") == "system":
                converted.append(SystemMessage(content=content))
            else:
                converted.append(HumanMessage(content=content))
        run_dir = _JUDGE_RUN_DIR.get()
        if run_dir is not None:
            from graph_building.cost import RunCostCallback
            from run_records import bound_agent

            model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "") or connection.model
            callback = RunCostCallback(run_dir, str(model_name or ""), step_ledger=True)
            with bound_agent(run_dir, agent_id="judge", role="judge"):
                response = llm.invoke(converted, config={"callbacks": [callback]})
        else:
            response = llm.invoke(converted)
        usage = usage_from_response(response)
        content = getattr(response, "content", "")
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    parts.append(str(block.get("text") or ""))
            content = "".join(parts)
        elif not isinstance(content, str):
            content = str(content or "")
        cost = usage.get("cost")
        return JudgeReply(
            text=content,
            cost_usd=None if cost is None else float(cost),
            prompt_tokens=int(usage.get("prompt") or 0),
            completion_tokens=int(usage.get("completion") or 0),
        )

    del connection
    return complete


def run_reasoning_judge(
    folder: str,
    *,
    tests: list[str] | None = None,
    cost_limit_usd: float | None = None,
    evaluation_root_path: Path | None = None,
    graph_root: Path | None = None,
    clock: Callable[[], datetime] | None = None,
    client: JudgeClient | None = None,
    judge_model: str | None = None,
    reasoning_model: str | None = None,
) -> dict[str, Any]:
    """Judge one evaluation folder. A new ``judge/<timestamp>/`` folder is always created.

    ``client`` is a callable from chat messages to a ``JudgeReply``. When it is
    omitted, the reasoning_judge connection is used. Pass a fake in tests.
    """
    from app.evaluation_service import confine_evaluation_folder

    if evaluation_root_path is not None:
        path, relative = confine_evaluation_folder(folder, "internal", root=evaluation_root_path)
    else:
        path, relative = confine_evaluation_folder(folder, "judge")
    if cost_limit_usd is not None and cost_limit_usd < 0:
        raise ValueError("--cost-limit must be zero or greater.")
    if not (path / "evaluation.json").is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="evaluation not found")
    payload = _read_json(path / "evaluation.json") or {}
    cases = _select_cases(path, payload, tests)
    graph = _load_graph(payload, graph_root)
    judge_name, fallback = _connection_models(judge_model, reasoning_model)
    compared, source = _comparison_models(cases, fallback)
    _refuse_same_model(judge_name, compared, source)
    if client is None:
        client = build_judge_client()
    from app.evaluation_cost import bind_paid_client

    client = bind_paid_client(client)
    system, version, digest = load_prompt()
    messages_system = system
    out_dir, out_relative = _allocate_judge(path, relative, clock)
    from app.evaluation_cost import phase_run_budget

    with phase_run_budget("judge", out_dir, requested=cost_limit_usd) as opened:
        effective_limit = opened.limit_usd
        cost = _Cost()
        rows: list[dict[str, Any]] = []
        blocked = False
        for case in cases:
            if _judge_budget_blocks(cost, effective_limit) or blocked:
                blocked = True
                rows.append(_skipped_row(case, graph))
                continue
            judged_row = _judge_case(case, graph=graph, client=client, system=messages_system, cost=cost)
            if judged_row.pop("_cap_hit", False):
                blocked = True
            rows.append(judged_row)
            if effective_limit is not None and not cost.known:
                blocked = True
        table = _table(rows)
        stored = {
        "folder": out_relative,
        "evaluation_folder": relative,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": judge_name,
        "reasoning_models": sorted(compared),
        "reasoning_model_source": source,
        "prompt": {
            "path": "src/app/prompts/reasoning_judge.md",
            "version": version,
            "sha256": digest,
        },
        "rubric": RUBRIC,
        "step_split": {"id": STEP_SPLIT_ID, "description": STEP_SPLIT_DESCRIPTION},
        "case_set": {
            "rule": (
                "Every test in the evaluation folder that has reasoning.json, "
                "run.jsonl, and report.json, in evaluation.json order, "
                "unless --tests narrows the list."
            ),
            "tests": [case["test_id"] for case in cases],
        },
        "aggregation": AGGREGATION,
        "reference_choice": RUBRIC["reference"],
        "budget": {
            "limit_usd": effective_limit,
            "stopped": blocked,
        },
        "cost": cost.public(effective_limit),
        "human_spot_check": RUBRIC["human_spot_check"],
        "tests": rows,
        "table": {"columns": list(TABLE_COLUMNS), "rows": table},
    }
    stored = _scrub_obj(_redact(stored))
    markdown = _markdown(stored)
    _write_table(out_dir, table, markdown)
    _write_json(out_dir / "judge.json", stored)
    stored["text"] = markdown
    return stored


def list_judges(folder: str, root: Path | None = None) -> dict[str, Any]:
    """Read judge runs stored under an evaluation folder. Nothing is written."""
    from app.evaluation_service import confine_evaluation_folder

    if root is not None:
        path, relative = confine_evaluation_folder(folder, "internal", root=root)
    else:
        path, relative = confine_evaluation_folder(folder, "read")
    if (path / "judge.json").is_file() and not (path / "evaluation.json").is_file():
        stored = _read_json(path / "judge.json") or {}
        stored["folder"] = str(stored.get("folder") or relative)
        return _scrub_obj(_redact({
            "folder": relative,
            "judges": [_judge_summary(stored)],
            "latest": stored,
        }))
    if not (path / "evaluation.json").is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="evaluation not found")
    runs: list[dict[str, Any]] = []
    judge_root = path / "judge"
    if judge_root.is_dir():
        for child in judge_root.iterdir():
            if not child.is_dir():
                continue
            payload = _read_json(child / "judge.json")
            if payload is None:
                continue
            try:
                child.resolve().relative_to(path.resolve())
            except ValueError:
                continue
            payload["folder"] = str(payload.get("folder") or f"{relative}/judge/{child.name}")
            runs.append(payload)
    runs.sort(
        key=lambda item: (str(item.get("created_at") or ""), str(item.get("folder") or "")),
        reverse=True,
    )
    latest = runs[0] if runs else None
    return _scrub_obj(_redact({
        "folder": relative,
        "judges": [_judge_summary(item) for item in runs],
        "latest": latest,
    }))


def show_judge_table(folder: str, root: Path | None = None) -> dict[str, Any]:
    """Print data for one judge folder, or the latest judge under an evaluation folder."""
    from app.evaluation_service import confine_evaluation_folder

    if root is not None:
        resolved, relative = confine_evaluation_folder(folder, "internal", root=root)
    else:
        resolved, relative = confine_evaluation_folder(folder, "read")
    if (resolved / "judge.json").is_file():
        payload = _read_json(resolved / "judge.json") or {}
        payload["folder"] = str(payload.get("folder") or relative)
        markdown_path = resolved / "table.md"
        if markdown_path.is_file():
            payload["text"] = markdown_path.read_text(encoding="utf-8")
        else:
            payload["text"] = _markdown(payload)
        return _scrub_obj(_redact(payload))
    if (resolved / "evaluation.json").is_file():
        listing = list_judges(relative, root)
        latest = listing.get("latest")
        if not isinstance(latest, dict):
            return {"folder": relative, "text": "no judge table", "table": {"columns": list(TABLE_COLUMNS), "rows": []}}
        return latest if isinstance(latest.get("text"), str) else {**latest, "text": _markdown(latest)}
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="No judge table.",
    )


class _Cost:
    def __init__(self) -> None:
        self.usd = 0.0
        self.known = True
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def add(self, reply: JudgeReply) -> None:
        self.calls += 1
        self.prompt_tokens += int(reply.prompt_tokens or 0)
        self.completion_tokens += int(reply.completion_tokens or 0)
        if reply.cost_usd is None:
            self.known = False
            return
        self.usd += float(reply.cost_usd)

    def public(self, limit: float | None) -> dict[str, Any]:
        return {
            "usd": None if not self.known else round(self.usd, 8),
            "usd_known": self.known,
            "usd_reported": round(self.usd, 8),
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "limit_usd": limit,
        }


def _budget_blocks(cost: _Cost, limit: float | None) -> bool:
    if limit is None or float(limit) <= 0:
        return True
    if not cost.known:
        return True
    return cost.usd >= limit


def _judge_budget_blocks(cost: _Cost, limit: float | None) -> bool:
    from app.evaluation_cost import current_budget

    budget = current_budget()
    if budget is not None:
        return budget.blocks()
    return _budget_blocks(cost, limit)


def _connection_models(judge_model: str | None, reasoning_model: str | None) -> tuple[str, str]:
    if judge_model is None or reasoning_model is None:
        from ecgpipeline.llm_settings import connection_for

        if judge_model is None:
            judge_model = connection_for("reasoning_judge").model
        if reasoning_model is None:
            reasoning_model = connection_for("diagnosis_reasoning").model
    return str(judge_model or "").strip(), str(reasoning_model or "").strip()


def _comparison_models(cases: list[dict[str, Any]], fallback: str) -> tuple[set[str], str]:
    recorded = [str(case.get("recorded_model") or "").strip() for case in cases]
    found = [item for item in recorded if item]
    if not cases or not found:
        return {fallback} if fallback else set(), "diagnosis_reasoning"
    compared = set(found)
    if any(not item for item in recorded):
        if fallback:
            compared.add(fallback)
        return compared, "mixed"
    return compared, "recorded"


def _refuse_same_model(judge_model: str, compared: set[str], source: str) -> None:
    if not judge_model:
        raise ValueError(
            "Set a model for the reasoning_judge use case. "
            "It must differ from the model that produced the reasoning trace."
        )
    if judge_model not in compared:
        return
    if source == "diagnosis_reasoning":
        where = "no reasoning model was recorded, and this is the current diagnosis_reasoning model"
    elif source == "mixed":
        where = "it matches a recorded reasoning model, or the current diagnosis_reasoning model where none was recorded"
    else:
        where = "it matches the model recorded for the reasoning run"
    raise ValueError(
        f"Refusing to judge with {judge_model}: {where} "
        "(self-preference bias; Ye et al. 2025, ye2025justice). "
        "Set reasoning_judge to a different model."
    )


def _select_cases(
    folder: Path,
    payload: dict[str, Any],
    tests: list[str] | None,
) -> list[dict[str, Any]]:
    listed = [item for item in (payload.get("tests") or []) if isinstance(item, dict)]
    by_key: dict[str, dict[str, Any]] = {}
    cases: list[dict[str, Any]] = []
    for row in listed:
        case = _case_from_row(folder, row, payload)
        if case is None:
            continue
        cases.append(case)
        for key in (case["test_id"], case["signal_id"]):
            by_key.setdefault(key, case)
    if tests is None:
        return [case for case in cases if case["complete"]]
    chosen: list[dict[str, Any]] = []
    missing: list[str] = []
    seen: set[str] = set()
    for raw in tests:
        key = str(raw or "").strip()
        if not key or key in seen:
            continue
        seen.add(key)
        case = by_key.get(key)
        if case is None or not case["complete"]:
            missing.append(key)
            continue
        chosen.append(case)
    if missing:
        raise ValueError(
            "No reasoning result (reasoning.json, run.jsonl, and report.json) for "
            + ", ".join(missing)
            + "."
        )
    if not chosen:
        raise ValueError("Pass --tests with recording ids that have a reasoning result.")
    return chosen


def _case_from_row(folder: Path, row: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any] | None:
    signal_id = str(row.get("signal_id") or "").strip()
    test_id = str(row.get("id") or "").strip()
    if not test_id and signal_id:
        from app.evaluation_service import test_dir_name

        test_id = test_dir_name(signal_id)
    if not test_id:
        return None
    test_dir = folder / "tests" / test_id
    reasoning_path = test_dir / "reasoning.json"
    history_path = test_dir / RUN_LOG_NAME
    report_path = test_dir / "report.json"
    expected_path = test_dir / "expected.json"
    complete = reasoning_path.is_file() and history_path.is_file() and report_path.is_file()
    reasoning = _read_json(reasoning_path) if reasoning_path.is_file() else None
    expected = _read_json(expected_path) if expected_path.is_file() else {}
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    return {
        "test_id": test_id,
        "signal_id": signal_id or test_id,
        "set": str(row.get("set") or (expected or {}).get("set") or "tune"),
        "complete": complete,
        "test_dir": test_dir,
        "expected": expected or {},
        "recorded_model": _recorded_model(reasoning, meta, payload),
    }


def _model_from(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    for key in _MODEL_KEYS:
        text = str(value.get(key) or "").strip()
        if text:
            return text
    return ""


def _recorded_model(
    reasoning: dict[str, Any] | None,
    metadata: dict[str, Any],
    payload: dict[str, Any],
) -> str:
    result = reasoning.get("result") if isinstance(reasoning, dict) and isinstance(reasoning.get("result"), dict) else {}
    log = result.get("log") if isinstance(result.get("log"), dict) else {}
    for source in (reasoning, result, log):
        found = _model_from(source)
        if found:
            return found
    return _model_from(metadata) or _model_from(payload)


def _load_graph(payload: dict[str, Any], graph_root: Path | None) -> Any | None:
    kb = str(payload.get("kb") or "").strip()
    if not kb:
        return None
    if graph_root is None:
        from app.evaluation_service import _settings_roots

        graph_root, _signal, _uploaded = _settings_roots()
    path = Path(graph_root) / kb
    if not path.is_file():
        return None
    try:
        from graph_building.graph_saving import load_graphml

        return load_graphml(path)
    except Exception:
        return None


def _allocate_judge(folder: Path, relative: str, clock: Callable[[], datetime] | None) -> tuple[Path, str]:
    parent = folder / "judge"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = _stamp(clock)
    target = parent / stamp
    suffix = 2
    while target.exists():
        target = parent / f"{stamp}-{suffix}"
        suffix += 1
    target.mkdir()
    return target, f"{relative}/judge/{target.name}"


def _skipped_row(case: dict[str, Any], graph: Any | None) -> dict[str, Any]:
    steps = _steps_for(case)
    checked = _deterministic(case, graph)
    return _row(
        case,
        steps=steps,
        scores=[_unjudged_step(step, SKIPPED_BUDGET) for step in steps],
        completeness=SKIPPED_BUDGET,
        completeness_reason="",
        completeness_status=SKIPPED_BUDGET,
        checked=checked,
        status=SKIPPED_BUDGET,
    )


def _judge_case(
    case: dict[str, Any],
    *,
    graph: Any | None,
    client: JudgeClient,
    system: str,
    cost: _Cost,
) -> dict[str, Any]:
    steps = _steps_for(case)
    checked = _deterministic(case, graph)
    findings = _signal_findings(case)
    reference = _reference(graph, case)
    expected = _expected_view(case)
    report_text = _clip(_report_body(case).get("report"))
    scores: list[dict[str, Any]] = []
    prior: list[dict[str, str]] = []
    from app.evaluation_cost import CostLimitReached

    capped = False
    for step in steps:
        excerpts = _excerpts_for_step(step, graph, case)
        request = {
            "request": "step",
            "test_id": case["test_id"],
            "step": _step_public(step),
            "prior_steps": prior,
            "final_report": report_text,
            "kb_excerpts": excerpts,
            "signal_findings": findings,
            "expected_labels": expected,
        }
        if capped:
            scores.append(_unjudged_step(step, "unscored"))
            continue
        try:
            parsed, attempts = _ask(client, system, request, "step", cost)
        except CostLimitReached:
            capped = True
            scores.append(_unjudged_step(step, "unscored"))
            continue
        if parsed is None:
            scores.append(_unjudged_step(step, "unscored"))
        else:
            scores.append({
                "id": step.id,
                "kind": step.kind,
                "tool": step.tool,
                "status": "scored",
                "attempts": attempts,
                **parsed,
            })
        prior.append({
            "id": step.id,
            "kind": step.kind,
            "tool": step.tool or "",
            "summary": _clip(_step_summary(step), 500),
        })
    trace_request = {
        "request": "trace",
        "test_id": case["test_id"],
        "steps": [_step_public(step) for step in steps],
        "final_report": report_text,
        "reference": reference,
        "signal_findings": findings,
        "expected_labels": expected,
    }
    parsed = None
    attempts = 0
    if not capped:
        try:
            parsed, attempts = _ask(client, system, trace_request, "trace", cost)
        except CostLimitReached:
            parsed = None
    if parsed is None:
        completeness = "unscored"
        reason = ""
        status = "unscored"
    else:
        completeness = str(parsed["completeness"])
        reason = str(parsed["completeness_reason"])
        status = "scored"
    row = _row(
        case,
        steps=steps,
        scores=scores,
        completeness=completeness,
        completeness_reason=reason,
        completeness_status=status,
        checked=checked,
        status="judged",
    )
    row["completeness_attempts"] = attempts
    if capped:
        row["_cap_hit"] = True
    row["reference"] = [
        {
            "expected": item.get("expected"),
            "node": item.get("node"),
            "criteria": [
                {"id": crit.get("id"), "type": crit.get("type"), "name": crit.get("name")}
                for crit in (item.get("criteria") or [])
                if isinstance(crit, dict)
            ],
        }
        for item in reference
    ]
    return row


def _ask(
    client: JudgeClient,
    system: str,
    request: dict[str, Any],
    kind: str,
    cost: _Cost,
) -> tuple[dict[str, Any] | None, int]:
    user = f"Request: {kind}\n{_dumps(_scrub_obj(_redact(request)))}"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    error = "invalid judge output"
    for attempt in (1, 2):
        try:
            reply = _as_reply(client(messages))
        except Exception as exc:
            from app.evaluation_cost import CostLimitReached

            if isinstance(exc, CostLimitReached):
                raise
            error = "judge call failed"
            if attempt == 1:
                continue
            return None, attempt
        cost.add(reply)
        parsed = _parse_object(reply.text)
        if parsed is None:
            error = "reply was not a JSON object"
        else:
            checked, problem = (_validate_step(parsed) if kind == "step" else _validate_trace(parsed))
            if checked is not None:
                return checked, attempt
            error = problem or error
        if attempt == 1:
            messages = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        f"The previous reply was invalid ({error}). "
                        "Reply with only the JSON object requested."
                    ),
                },
            ]
    return None, 2


def _as_reply(value: Any) -> JudgeReply:
    if isinstance(value, JudgeReply):
        return value
    if isinstance(value, dict):
        cost = value.get("cost_usd")
        try:
            parsed_cost = None if cost is None else float(cost)
        except (TypeError, ValueError):
            parsed_cost = None
        return JudgeReply(
            text=str(value.get("text") or ""),
            cost_usd=parsed_cost,
            prompt_tokens=int(value.get("prompt_tokens") or 0),
            completion_tokens=int(value.get("completion_tokens") or 0),
        )
    raise TypeError("Judge client must return a JudgeReply.")


def _parse_object(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        if start < 0:
            return None
        try:
            value, _end = json.JSONDecoder().raw_decode(raw[start:])
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    return value


def _reason_text(value: Any) -> str | None:
    if value is None:
        return ""
    if not isinstance(value, str):
        return None
    return " ".join(value.split())


def _validate_step(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    efficiency = payload.get("efficiency")
    factuality = payload.get("factuality")
    if efficiency not in _EFFICIENCY or factuality not in _FACTUALITY:
        return None, "efficiency must be efficient or redundant and factuality must be factual or inconsistent"
    efficiency_reason = _reason_text(payload.get("efficiency_reason"))
    factuality_reason = _reason_text(payload.get("factuality_reason"))
    if efficiency_reason is None or factuality_reason is None:
        return None, "reasons must be strings"
    return {
        "efficiency": efficiency,
        "efficiency_reason": efficiency_reason,
        "factuality": factuality,
        "factuality_reason": factuality_reason,
    }, None


def _validate_trace(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    completeness = payload.get("completeness")
    if completeness not in _COMPLETENESS:
        return None, "completeness must be complete or incomplete"
    reason = _reason_text(payload.get("completeness_reason"))
    if reason is None:
        return None, "completeness_reason must be a string"
    return {"completeness": completeness, "completeness_reason": reason}, None


def _steps_for(case: dict[str, Any]) -> list[_Step]:
    if not case.get("complete"):
        return []
    events = _history_events(case["test_dir"] / RUN_LOG_NAME)
    report = _report_body(case).get("report")
    return split_trace(events, report)


def split_trace(events: list[dict[str, Any]], report: Any) -> list[_Step]:
    """Split a stored trace. See ``STEP_SPLIT_DESCRIPTION``."""
    steps: list[_Step] = []
    index = 0
    position = 0
    pending_thought: str | None = None
    while position < len(events):
        event = events[position]
        kind = str(event.get("kind") or "")
        content = event.get("content") if isinstance(event.get("content"), dict) else {}
        if kind in NON_STEP_KINDS:
            position += 1
            continue
        if kind == "thought":
            text = str(content.get("text") or "").strip()
            if text:
                pending_thought = text
            position += 1
            continue
        if kind in {"tool", "tool_call"}:
            tool = str(content.get("name") or "").strip() or None
            args = content.get("args")
            output = None
            cursor = position + 1
            thought = pending_thought
            while cursor < len(events) and str(events[cursor].get("kind") or "") in {"thought", *NON_STEP_KINDS}:
                if str(events[cursor].get("kind") or "") == "thought":
                    extra = events[cursor].get("content") if isinstance(events[cursor].get("content"), dict) else {}
                    text = str(extra.get("text") or "").strip()
                    if text:
                        thought = text
                cursor += 1
            if cursor < len(events) and str(events[cursor].get("kind") or "") == "tool_result":
                result = events[cursor].get("content") if isinstance(events[cursor].get("content"), dict) else {}
                result_name = str(result.get("name") or "").strip()
                if not result_name or result_name == (tool or ""):
                    output = result.get("output", result)
                    position = cursor + 1
                else:
                    position += 1
            else:
                position = cursor
            index += 1
            steps.append(_Step(str(index), "tool", tool, args, output, thought, None))
            pending_thought = None
            continue
        if kind == "tool_result":
            index += 1
            tool = str(content.get("name") or "").strip() or None
            steps.append(_Step(str(index), "tool", tool, None, content.get("output", content), pending_thought, None))
            pending_thought = None
            position += 1
            continue
        position += 1
    steps.append(_Step("report", "report", None, None, None, pending_thought, report))
    return steps


def _history_events(path: Path) -> list[dict[str, Any]]:
    return read_run_log(path)


def _report_body(case: dict[str, Any]) -> dict[str, Any]:
    payload = _read_json(case["test_dir"] / "report.json") or {}
    return payload if isinstance(payload, dict) else {}


def _reasoning_payload(case: dict[str, Any]) -> dict[str, Any]:
    stored = _read_json(case["test_dir"] / "reasoning.json") or {}
    result = stored.get("result") if isinstance(stored.get("result"), dict) else {}
    payload = dict(result)
    report = _report_body(case).get("report")
    if report is not None and "report" not in payload:
        payload["report"] = report
    log = payload.get("log") if isinstance(payload.get("log"), dict) else None
    if isinstance(log, dict) and report is not None and "report" not in log:
        log = dict(log)
        log["report"] = report
        payload["log"] = log
    return payload


def _deterministic(case: dict[str, Any], graph: Any | None) -> dict[str, Any]:
    expected = case.get("expected") if isinstance(case.get("expected"), dict) else {}
    try:
        return check_result(
            {
                "diagnoses": list(expected.get("diagnoses") or []),
                "must_not_call": list(expected.get("must_not_call") or []),
            },
            _reasoning_payload(case),
            mode="reasoning",
            graph=graph,
        )
    except Exception:
        return {"verdict": "fail", "called": [], "checks": None}


def _signal_findings(case: dict[str, Any]) -> list[dict[str, Any]]:
    free = _read_json(case["test_dir"] / "free.json") or {}
    result = free.get("result") if isinstance(free.get("result"), dict) else {}
    rules = result.get("rules") if isinstance(result.get("rules"), dict) else {}
    visualization = rules.get("visualization") if isinstance(rules.get("visualization"), list) else None
    if visualization is None:
        visualization = result.get("visualization") if isinstance(result.get("visualization"), list) else []
    findings = [_rule_finding(item) for item in visualization if isinstance(item, dict)]
    if findings:
        return findings
    reasoning = _reasoning_payload(case)
    log = reasoning.get("log") if isinstance(reasoning.get("log"), dict) else {}
    math = log.get("math") if isinstance(log.get("math"), dict) else {}
    if math:
        return [{"source": "reasoning math", "order": math.get("order") or []}]
    return []


def _rule_finding(rule: dict[str, Any]) -> dict[str, Any]:
    return {
        "rule": rule.get("rule_name"),
        "satisfied": rule.get("satisfied"),
        "resulting_diagnoses": rule.get("resulting_diagnoses"),
        "features": _feature_bits(rule)[:20],
    }


def _feature_bits(value: Any, depth: int = 0) -> list[dict[str, Any]]:
    if depth > 4:
        return []
    found: list[dict[str, Any]] = []
    if isinstance(value, list):
        for item in value[:30]:
            found.extend(_feature_bits(item, depth + 1))
        return found
    if not isinstance(value, dict):
        return []
    if any(key in value for key in ("node_name", "feature", "value")):
        kept = {
            key: value.get(key)
            for key in ("id", "node_name", "feature", "name", "value", "mean", "min", "max")
            if key in value
        }
        if kept:
            found.append(kept)
    for key in ("traces", "features", "inputs", "rules"):
        if key in value:
            found.extend(_feature_bits(value.get(key), depth + 1))
    return found


def _reference(graph: Any | None, case: dict[str, Any]) -> list[dict[str, Any]]:
    expected = case.get("expected") if isinstance(case.get("expected"), dict) else {}
    names: list[str] = []
    for item in expected.get("diagnoses") or []:
        if isinstance(item, dict):
            label = str(item.get("label") or "").strip()
        else:
            label = str(item or "").strip()
        if label and label not in names:
            names.append(label)
    log_quotes = _log_quotes(case)
    rows: list[dict[str, Any]] = []
    for name in names:
        node = _resolve_diagnosis(graph, name)
        criteria: list[dict[str, Any]] = []
        if graph is not None and node is not None:
            for item_id in _linked_criteria(graph, node):
                data = graph.nodes[item_id] if graph.has_node(item_id) else {}
                data = data if isinstance(data, dict) else {}
                criteria.append({
                    "id": item_id,
                    "type": str(data.get("type") or ""),
                    "name": _display_name(data, item_id),
                    "quotes": _node_quote_texts(data) or list(log_quotes.get(item_id) or []),
                })
        rows.append({"expected": name, "node": node, "criteria": criteria})
    return rows


def _linked_criteria(graph: Any, diagnosis_id: str) -> list[str]:
    include: list[str] = []

    def add(node_id: str) -> None:
        if node_id and node_id not in include and node_id != diagnosis_id:
            include.append(node_id)

    try:
        predecessors = list(graph.predecessors(diagnosis_id))
    except Exception:
        return []
    for pred in predecessors:
        pred_type = _node_type(graph, pred)
        rel = _edge_rel(graph, pred, diagnosis_id)
        if pred_type == "Rule" and rel in {"", "results_in"}:
            add(pred)
            try:
                upstream = list(graph.predecessors(pred))
            except Exception:
                upstream = []
            for item in upstream:
                item_type = _node_type(graph, item)
                if item_type in _FEATURE_TYPES or item_type in {"Qualifier", "Rule"}:
                    add(item)
        elif pred_type in _FEATURE_TYPES or pred_type == "Qualifier":
            add(pred)
    targets = set(include) | {diagnosis_id}
    try:
        edges = list(graph.edges())
    except Exception:
        edges = []
    for src, dst in edges:
        if dst not in targets or _node_type(graph, src) != "Qualifier":
            continue
        if _edge_rel(graph, src, dst) in {"", "qualifies"}:
            add(src)
    return include


def _resolve_diagnosis(graph: Any | None, name: str) -> str | None:
    if graph is None or not name:
        return None
    try:
        if graph.has_node(name):
            return name
    except Exception:
        return None
    owners: list[str] = []
    try:
        nodes = list(graph.nodes(data=True))
    except Exception:
        return None
    for node, data in nodes:
        if not isinstance(data, dict) or str(data.get("type") or "") != "Diagnosis":
            continue
        for key in ("Name", "label"):
            if str(data.get(key) or "").strip() == name:
                owners.append(str(node))
                break
    unique = list(dict.fromkeys(owners))
    if len(unique) == 1:
        return unique[0]
    return None


def _node_type(graph: Any, node_id: str) -> str:
    try:
        data = graph.nodes[node_id]
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("type") or "")


def _edge_rel(graph: Any, src: str, dst: str) -> str:
    try:
        data = graph.get_edge_data(src, dst) or {}
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("relationship") or data.get("relation") or "")


def _display_name(data: dict[str, Any], node_id: str) -> str:
    return str(data.get("Name") or data.get("label") or node_id)


def _node_quote_texts(data: dict[str, Any]) -> list[str]:
    raw = data.get("quote")
    if isinstance(raw, str) and raw.strip() and not raw.strip()[:1] in "[{":
        return [raw.strip()]
    try:
        from kb.quote_spans import (
            format_span_display,
            spans_from,
        )

        return [text for text in (format_span_display(span) for span in spans_from(raw)) if text]
    except Exception:
        return []


def _log_quotes(case: dict[str, Any]) -> dict[str, list[str]]:
    payload = _reasoning_payload(case)
    log = payload.get("log") if isinstance(payload.get("log"), dict) else {}
    raw = payload.get("node_quotes") if isinstance(payload.get("node_quotes"), dict) else log.get("node_quotes")
    found: dict[str, list[str]] = {}
    if not isinstance(raw, dict):
        return found
    for node, rows in raw.items():
        if not isinstance(rows, list):
            continue
        texts: list[str] = []
        for row in rows:
            if isinstance(row, dict):
                text = str(row.get("sentence") or row.get("text") or "").strip()
            else:
                text = str(row or "").strip()
            if text and text not in texts:
                texts.append(text)
        if texts:
            found[str(node)] = texts
    return found


def _excerpts_for_step(step: _Step, graph: Any | None, case: dict[str, Any]) -> list[dict[str, Any]]:
    blob = _dumps({
        "tool": step.tool,
        "args": step.args,
        "output": step.output,
        "thought": step.thought,
        "report": step.report,
    })
    quotes = _log_quotes(case)
    if graph is None:
        return [
            {"id": node, "quotes": rows}
            for node, rows in quotes.items()
            if node and node in blob
        ]
    excerpts: list[dict[str, Any]] = []
    try:
        nodes = list(graph.nodes(data=True))
    except Exception:
        return excerpts
    for node, data in nodes:
        node_id = str(node)
        if not isinstance(data, dict):
            continue
        name = _display_name(data, node_id)
        if node_id not in blob and name not in blob:
            continue
        excerpts.append({
            "id": node_id,
            "type": str(data.get("type") or ""),
            "name": name,
            "quotes": _node_quote_texts(data) or list(quotes.get(node_id) or []),
        })
    return excerpts


def _expected_view(case: dict[str, Any]) -> dict[str, Any]:
    expected = case.get("expected") if isinstance(case.get("expected"), dict) else {}
    return {
        "diagnoses": expected.get("diagnoses") or [],
        "must_not_call": expected.get("must_not_call") or [],
    }


def _step_public(step: _Step) -> dict[str, Any]:
    if step.kind == "report":
        return {
            "id": step.id,
            "kind": "report",
            "thought": _clip(step.thought, 1000),
            "report": _clip(step.report),
        }
    return {
        "id": step.id,
        "kind": "tool",
        "tool": step.tool,
        "args": _clip(step.args, 2000),
        "output": _clip(step.output),
        "thought": _clip(step.thought, 1000),
    }


def _step_summary(step: _Step) -> str:
    if step.kind == "report":
        return "final report"
    return f"{step.tool or 'tool'}: {_clip(step.output, 300)}"


def _unjudged_step(step: _Step, status: str) -> dict[str, Any]:
    return {
        "id": step.id,
        "kind": step.kind,
        "tool": step.tool,
        "status": status,
        "attempts": 0,
        "efficiency": None,
        "efficiency_reason": "",
        "factuality": None,
        "factuality_reason": "",
    }


def _row(
    case: dict[str, Any],
    *,
    steps: list[_Step],
    scores: list[dict[str, Any]],
    completeness: str,
    completeness_reason: str,
    completeness_status: str,
    checked: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    judged = [item for item in scores if item.get("status") == "scored"]
    efficient = sum(1 for item in judged if item.get("efficiency") == "efficient")
    factual = sum(1 for item in judged if item.get("factuality") == "factual")
    unscored = sum(1 for item in scores if item.get("status") == "unscored")
    checks = checked.get("checks") if isinstance(checked.get("checks"), dict) else {}
    completeness_score: float | None
    if completeness == "complete":
        completeness_score = 1.0
    elif completeness == "incomplete":
        completeness_score = 0.0
    else:
        completeness_score = None
    return {
        "test_id": case["test_id"],
        "signal_id": case["signal_id"],
        "set": case["set"],
        "status": status,
        "steps": len(steps),
        "efficient_steps": efficient,
        "factual_steps": factual,
        "judged_steps": len(judged),
        "unscored_steps": unscored,
        "efficiency": _ratio(efficient, len(judged)),
        "factuality": _ratio(factual, len(judged)),
        "completeness": completeness,
        "completeness_score": completeness_score,
        "completeness_reason": completeness_reason,
        "completeness_status": completeness_status,
        "verdict": checked.get("verdict"),
        "called": checked.get("called") or [],
        "checks": {name: _pass_bit(checks, name) for name in _CHECK_NAMES},
        "step_scores": scores,
    }


def _pass_bit(checks: dict[str, Any], name: str) -> bool | None:
    item = checks.get(name)
    if not isinstance(item, dict) or "pass" not in item:
        return None
    return bool(item.get("pass"))


def _ratio(numer: int, denom: int) -> float | None:
    if denom == 0:
        return None
    return numer / denom


def _table(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    display = [_display_row(row) for row in rows]
    display.append(_total_row(rows))
    return display


def _display_row(row: dict[str, Any]) -> dict[str, str]:
    checks = row.get("checks") if isinstance(row.get("checks"), dict) else {}
    return {
        "test_id": str(row.get("test_id") or ""),
        "set": str(row.get("set") or ""),
        "steps": str(int(row.get("steps") or 0)),
        "efficiency": _fmt_share(row.get("efficiency")),
        "factuality": _fmt_share(row.get("factuality")),
        "completeness": _fmt_completeness(row.get("completeness")),
        "unscored_steps": str(int(row.get("unscored_steps") or 0)),
        "expected_present": _fmt_check(checks.get("expected_present")),
        "must_not_call_absent": _fmt_check(checks.get("must_not_call_absent")),
        "every_call_cited": _fmt_check(checks.get("every_call_cited")),
        "report_valid": _fmt_check(checks.get("report_valid")),
        "verdict": str(row.get("verdict") or ""),
    }


def _total_row(rows: list[dict[str, Any]]) -> dict[str, str]:
    judged = sum(int(row.get("judged_steps") or 0) for row in rows)
    efficient = sum(int(row.get("efficient_steps") or 0) for row in rows)
    factual = sum(int(row.get("factual_steps") or 0) for row in rows)
    scores = [float(row["completeness_score"]) for row in rows if isinstance(row.get("completeness_score"), (int, float))]
    mean = None if not scores else sum(scores) / len(scores)
    return {
        "test_id": "total",
        "set": "",
        "steps": str(sum(int(row.get("steps") or 0) for row in rows)),
        "efficiency": _fmt_share(_ratio(efficient, judged)),
        "factuality": _fmt_share(_ratio(factual, judged)),
        "completeness": _fmt_share(mean),
        "unscored_steps": str(sum(int(row.get("unscored_steps") or 0) for row in rows)),
        "expected_present": _count_checks(rows, "expected_present"),
        "must_not_call_absent": _count_checks(rows, "must_not_call_absent"),
        "every_call_cited": _count_checks(rows, "every_call_cited"),
        "report_valid": _count_checks(rows, "report_valid"),
        "verdict": _count_verdicts(rows),
    }


def _count_checks(rows: list[dict[str, Any]], name: str) -> str:
    values = []
    for row in rows:
        checks = row.get("checks") if isinstance(row.get("checks"), dict) else {}
        bit = checks.get(name)
        if isinstance(bit, bool):
            values.append(bit)
    if not values:
        return "n/a"
    return f"{sum(1 for bit in values if bit)}/{len(values)}"


def _count_verdicts(rows: list[dict[str, Any]]) -> str:
    verdicts = [str(row.get("verdict") or "") for row in rows if row.get("verdict")]
    if not verdicts:
        return "n/a"
    return f"{sum(1 for item in verdicts if item == 'pass')}/{len(verdicts)}"


def _fmt_share(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):.3f}"


def _fmt_completeness(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.3f}"
    text = str(value or "").strip()
    return text or "n/a"


def _fmt_check(value: Any) -> str:
    if value is True:
        return "pass"
    if value is False:
        return "fail"
    if value is None or value == "":
        return "n/a"
    return str(value)


def _markdown(payload: dict[str, Any]) -> str:
    rows = (payload.get("table") or {}).get("rows") if isinstance(payload.get("table"), dict) else None
    if not isinstance(rows, list):
        rows = []
    cost = payload.get("cost") if isinstance(payload.get("cost"), dict) else {}
    usd = cost.get("usd")
    cost_text = "unknown" if usd is None else f"{float(usd):.8f}"
    prompt = payload.get("prompt") if isinstance(payload.get("prompt"), dict) else {}
    lines = [
        "# Reasoning-check table",
        "",
        f"Judge: {payload.get('judge_model') or ''}",
        f"Cost USD: {cost_text}",
        f"Prompt: {prompt.get('version') or ''}",
        "",
        (
            "Efficiency and factuality are shares of judged steps. The total row "
            "micro-averages those shares over steps. Completeness is complete or "
            "incomplete per test; the total is the mean of those scores "
            "(complete = 1, incomplete = 0). Unscored steps and skipped tests are "
            "left out of the averages."
        ),
        "",
        "| " + " | ".join(TABLE_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in TABLE_COLUMNS) + " |",
    ]
    for row in rows:
        if not isinstance(row, dict):
            continue
        cells = [_md_cell(row.get(column)) for column in TABLE_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return _scrub("\n".join(lines))


def _md_cell(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


def _write_table(folder: Path, rows: list[dict[str, str]], markdown: str) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(TABLE_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in TABLE_COLUMNS})
    (folder / "table.csv").write_text(_scrub(buffer.getvalue()), encoding="utf-8")
    (folder / "table.md").write_text(markdown, encoding="utf-8")


def _judge_summary(payload: dict[str, Any]) -> dict[str, Any]:
    cost = payload.get("cost") if isinstance(payload.get("cost"), dict) else {}
    return {
        "folder": payload.get("folder"),
        "created_at": payload.get("created_at"),
        "judge_model": payload.get("judge_model"),
        "cost": {
            "usd": cost.get("usd"),
            "usd_known": cost.get("usd_known"),
            "limit_usd": cost.get("limit_usd"),
        },
    }


def _clip(value: Any, limit: int = 4000) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else _dumps(value)
    if len(text) <= limit:
        return text
    return text[:limit] + "…[truncated]"


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _secret() -> str:
    return str(os.environ.get("API_KEY") or "").strip().strip('"').strip("'")


def _scrub(text: str) -> str:
    secret = _secret()
    if secret and secret in text:
        return text.replace(secret, "***")
    return text


def _scrub_obj(value: Any) -> Any:
    if isinstance(value, str):
        return _scrub(value)
    if isinstance(value, list):
        return [_scrub_obj(item) for item in value]
    if isinstance(value, dict):
        return {key: _scrub_obj(item) for key, item in value.items()}
    return value
