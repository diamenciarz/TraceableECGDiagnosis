"""Headless evaluation commands. Same functions as the Evaluation page."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from ecgpipeline.cli_app import _print


CLI_DEFAULT_COST_LIMIT_USD = 2.0


def _bound(command):
    """Install the app-layer resolvers once, before the command touches the engine."""

    def run(args: argparse.Namespace) -> int:
        from app.app_bind import bind_app_layer

        bind_app_layer()
        return command(args)

    run.__name__ = getattr(command, "__name__", "run")
    return run


def _cost_exit(payload: object) -> int:
    import json

    if not isinstance(payload, dict):
        return 0
    status = str(payload.get("status") or "")
    blob = json.dumps(payload, default=str)
    if status == "stopped_cost_cap":
        return 1
    if any(phrase in blob for phrase in ("needs a cost limit", "cost limit 0", "price unknown", "cost limit $")):
        return 1
    if _review_open(payload):
        return 1
    return 0


def _review_open(payload: dict) -> bool:
    """A record left incomplete because its mapping review is open (STA-341)."""
    for row in payload.get("tests") or []:
        if not isinstance(row, dict):
            continue
        failure = str(row.get("failure") or "")
        if failure in {"needs review", "stale picks"} or str(row.get("review_state") or ""):
            return True
    return False


def _parse_cost_limit(raw: str | None) -> float | None:
    from app.evaluation_cost import CostLimitInvalid, validate_cost_limit

    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return validate_cost_limit(text)
    except CostLimitInvalid as exc:
        raise CostLimitInvalid() from exc


def _delineator(raw: str | None) -> str | None:
    text = str(raw or "").strip()
    return text or None


def cmd_evaluate_confirm(args: argparse.Namespace) -> int:
    from app.evaluation_job import put_setup

    manifest = put_setup(
        {
            "patient_values": {"version": str(args.patient_version), "model": str(args.patient_model)},
            "reasoning": {"version": str(args.reasoning_version), "model": str(args.reasoning_model)},
            "judge": {"version": "v1", "model": str(args.judge_model)},
        },
        kb=str(args.kb),
        delineator=_delineator(args.delineator),
        reasoning=bool(args.reasoning),
        preclose_enabled=str(args.preclose) != "off",
        dataset_namespace=str(args.dataset),
        cohort_record_ids=list(args.record or []),
        execution_profile=str(args.profile),
        split_id=str(args.split_id),
        split_fingerprint=str(args.split_fingerprint),
    )
    delineator = manifest.get("delineator") if isinstance(manifest.get("delineator"), dict) else {}
    from delineation.delineator_identity import delineator_identity

    resolved = delineator_identity(manifest)
    text = " ".join((
        str(manifest.get("setup_id") or ""),
        str(resolved.get("strategy") or delineator.get("strategy") or ""),
        str(resolved.get("model_sha256") or delineator.get("model_sha256") or delineator.get("model_checksum") or ""),
        str(resolved.get("digest") or ""),
        str(resolved.get("cpu_class") or delineator.get("cpu_class") or ""),
    )).strip()
    _print(manifest, args.json, text)
    return 0


def _es2_catalog() -> dict:
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json

    path = GENERATED_ROOT / "evaluation_setups" / "index.json"
    payload = read_json(path) if path.is_file() else {}
    setups = payload.get("setups") if isinstance(payload, dict) else {}
    return setups if isinstance(setups, dict) else {}


def cmd_evaluate_run(args: argparse.Namespace) -> int:
    from app.evaluation_job import get_setup, map_legacy_request, start_job
    from app.evaluation_service import confine_evaluation_folder, parse_test_ids

    rerun = str(getattr(args, "rerun_stopped", "") or "").strip() or None
    if rerun:
        confine_evaluation_folder(rerun, "runs")
    kb = str(args.kb)
    tests = parse_test_ids(list(args.tests or []))
    cells = map_legacy_request(
        tests,
        reasoning=bool(args.reasoning),
        fresh_patient_values=bool(getattr(args, "fresh_patient_values", False)),
        fresh_reasoning=bool(getattr(args, "fresh_reasoning", False)),
    )
    accepted = get_setup(kb=kb)
    if not accepted.get("setup_id"):
        raise ValueError(f"KB {kb} has no accepted setup")
    if str(accepted.get("schema_version") or "") != "es2":
        raise ValueError("confirm an experiment first")
    payload = start_job(
        cells,
        setup_id=str(accepted.get("setup_id") or ""),
        delineator=_delineator(args.delineator),
        cost_limit_usd=_parse_cost_limit(args.cost_limit),
        splits=None,
        kb=kb,
        rerun_of=rerun,
    )
    _print(payload, args.json, str(payload.get("folder") or payload.get("setup_id") or ""))
    return _cost_exit(payload)


def cmd_evaluate_list(args: argparse.Namespace) -> int:
    from app.evaluation_job import list_public_evaluations

    path = str(args.kb or "").strip()
    payload = list_public_evaluations(path or None)
    if args.json:
        _print(payload, True, "")
        return 0
    rows = payload.get("evaluations") or []
    setups = payload.get("experiment_setups") or []
    if not rows and not setups:
        print("no evaluations")
        return 0
    for row in rows:
        if isinstance(row, dict):
            print(f"{row.get('folder')} {row.get('kb') or ''}".rstrip())
    for row in payload.get("experiment_setups") or []:
        if isinstance(row, dict):
            print(f"es2 {row.get('setup_digest')} {row.get('path') or ''}".rstrip())
    return 0


def _show_es2(folder: str) -> dict | None:
    from app.evaluation_service import confine_evaluation_folder
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.portable_paths import digests_match
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import load_setup

    text = str(folder or "").strip()
    root = GENERATED_ROOT / "evaluation_setups"
    digest = text
    if not digests_match(text, text):
        resolved, _label = confine_evaluation_folder(text, "setups")
        candidate = resolved / "setup.json"
        if not candidate.is_file():
            return None
        payload = read_json(candidate) or {}
        digest = str(payload.get("setup_digest") or "")
    if digest not in _es2_catalog() and not (root / "by-digest").exists():
        return None
    folder = root / "by-digest" / digest[:2] / digest
    payload = read_json(folder / "setup.json") if folder.is_dir() else None
    if not isinstance(payload, dict):
        return None
    try:
        manifest = load_setup(root, digest, actual_kb_hash=str(payload.get("kb_hash") or ""))
    except Exception:
        return None
    attempts = []
    records = root / "by-digest" / digest[:2] / digest / "records"
    if records.is_dir():
        for index_path in sorted(records.glob("*/index.json")):
            index = read_json(index_path) or {}
            attempt_id = str(index.get("selected_attempt") or "")
            result = read_json(index_path.parent / "attempts" / attempt_id / "result.json") if attempt_id else {}
            attempts.append({
                "record_id": index.get("record_id"),
                "attempt_id": attempt_id,
                "status": (result or {}).get("status"),
                "selected": bool(attempt_id),
            })
    return {"schema_version": "es2", "setup": manifest, "attempts": attempts, "folder": str(root)}


def _comparison_error(exc: Exception) -> int:
    detail = getattr(exc, "detail", None) or str(exc)
    print(detail, file=sys.stderr)
    return 2


def cmd_evaluate_compare_arms(args: argparse.Namespace) -> int:
    from fastapi import HTTPException

    from app.evaluation_job import compare_arms_public

    ids = [item.strip() for item in str(args.setups or "").split(",") if item.strip()]
    try:
        payload = compare_arms_public(ids, str(args.out))
    except (ValueError, HTTPException) as exc:
        return _comparison_error(exc)
    _print(payload, args.json, str(payload.get("folder") or args.out))
    return 0 if payload.get("status") != "refused" else 2


def cmd_evaluate_compare_kb(args: argparse.Namespace) -> int:
    from fastapi import HTTPException

    from app.evaluation_job import compare_kb_public

    try:
        payload = compare_kb_public(str(args.left), str(args.right), str(args.out))
    except (ValueError, HTTPException) as exc:
        return _comparison_error(exc)
    _print(payload, args.json, str(payload.get("folder") or args.out))
    return 0 if payload.get("status") != "refused" else 2


def cmd_evaluate_show(args: argparse.Namespace) -> int:
    from app.evaluation_job import show_public_evaluation

    # The CLI waits for an expert-fiducial check inline; the viewer polls instead.
    experiment = show_public_evaluation(str(args.folder), wait_for_checks=True)
    if str((experiment or {}).get("schema_version") or "") != "es2":
        raise ValueError("confirm an experiment first")
    if args.json:
        _print(experiment, True, "")
        return 0
    setup = experiment.get("setup") or {}
    print(f"{setup.get('setup_id')} {setup.get('setup_digest')}")
    for row in experiment.get("attempts") or []:
        print(f"{row.get('record_id')} {row.get('status')} {row.get('attempt_id')}")
    totals = experiment.get("totals") if isinstance(experiment.get("totals"), dict) else {}
    refusal = totals.get("delineator_identity_refusal") if isinstance(totals, dict) else None
    if isinstance(refusal, dict):
        fields = ",".join(str(item) for item in (refusal.get("differing_fields") or []))
        print(f"identity_flag {refusal.get('type')} {fields}")
    for row in (totals.get("agreement_by_diagnosis") or []) if isinstance(totals, dict) else []:
        flag = row.get("identity_flag") if isinstance(row, dict) else None
        if isinstance(flag, dict):
            fields = ",".join(str(item) for item in (flag.get("differing_fields") or []))
            print(f"identity_flag {row.get('diagnosis')} {flag.get('type')} {fields}")
    return 0


def _rerun_answers(args: argparse.Namespace, kb: str) -> dict[str, Any] | None:
    """Validate ``--answers`` before any run. Returns None when none were given."""
    raw = getattr(args, "answers", None)
    if not raw:
        if getattr(args, "override_mapped", False):
            raise ValueError("--override-mapped needs --answers")
        return None
    from app.graph_service import validate_graph_path
    from app.patient_assignment import leaf_patient_nodes
    from app.rerun_answers import AnswersError, load_answers
    from ecgpipeline.cli_app import _roots

    graph_root, _signal_root, _uploaded_root = _roots()
    names = [str(n.get("node_name") or "") for n in leaf_patient_nodes(validate_graph_path(kb, graph_root))]
    try:
        values = load_answers(str(raw), names)
    except AnswersError as exc:
        raise ValueError(str(exc)) from exc
    return {"values": values, "override_mapped": bool(getattr(args, "override_mapped", False))}


def cmd_evaluate_rerun(args: argparse.Namespace) -> int:
    from app.evaluation_job import start_job

    experiment = _show_es2(str(args.folder))
    if experiment is None:
        raise ValueError("confirm an experiment first")
    setup = experiment.get("setup") or {}
    kb = str(setup.get("kb_locator") or setup.get("kb") or "")
    answers = _rerun_answers(args, kb)
    # An answers rerun is rules-only: no paid model runs on this path.
    step = "rules" if answers else ("reasoning" if setup.get("mode") == "reasoning" else "rules")
    cells = [{"signal_id": str(args.test), "step": step, "force": True}]
    if getattr(args, "fresh_delineation", False):
        # STA-500: delineate into a private in-memory cache (the on-disk delineation cache is
        # neither read nor written), so this run's timings.jsonl logs delineation cache_hit=false.
        cells.append({"signal_id": str(args.test), "step": "delineation", "force": True})
    payload = start_job(
        cells,
        setup_id=str(setup.get("setup_id") or ""),
        delineator=None,
        cost_limit_usd=getattr(args, "cost_limit", None),
        splits=None,
        kb=kb,
        answers=answers,
    )
    _print(payload, args.json, str(payload.get("folder") or ""))
    return 0


def judge_requested_limit(raw: str | None) -> float | None:
    text = str(raw if raw is not None else "").strip()
    if not text:
        return CLI_DEFAULT_COST_LIMIT_USD
    return _parse_cost_limit(text)


def cmd_evaluate_judge(args: argparse.Namespace) -> int:
    from app.evaluation_service import parse_test_ids
    from app.reasoning_judge import run_reasoning_judge

    limit = judge_requested_limit(getattr(args, "cost_limit", ""))
    chosen = list(args.tests or [])
    payload = run_reasoning_judge(
        str(args.folder),
        tests=parse_test_ids(chosen) if chosen else None,
        cost_limit_usd=limit,
    )
    _print(payload, args.json, str(payload.get("text") or payload.get("folder") or ""))
    if payload.get("budget", {}).get("stopped") if isinstance(payload, dict) else False:
        return 1
    return _cost_exit(payload)


def cmd_evaluate_judge_show(args: argparse.Namespace) -> int:
    from app.reasoning_judge import show_judge_table

    payload = show_judge_table(str(args.folder))
    if args.json:
        _print(payload, True, "")
        return 0
    print(payload.get("text") or payload.get("folder") or "")
    return 0


def add_evaluate_commands(
    sub: argparse._SubParsersAction,
    json_parent: argparse.ArgumentParser,
    guard,
) -> None:
    evaluate = sub.add_parser("evaluate", help="Evaluate a KB on labelled tests")
    evaluate_sub = evaluate.add_subparsers(dest="evaluate_cmd", required=True)

    run = evaluate_sub.add_parser(
        "run",
        parents=[json_parent],
        help="Evaluate tests. An empty --cost-limit refuses paid steps.",
    )
    run.add_argument("--kb", required=True, help="Graph path")
    run.add_argument(
        "--tests",
        action="append",
        default=[],
        metavar="ID",
        help="Recording id, comma-separated ids, or @file (one id per line). Repeatable.",
    )
    run.add_argument("--delineator", default="", help="Delineator name, or ground_truth")
    run.add_argument("--reasoning", action="store_true", help="Also run reasoning until the cost limit")
    run.add_argument("--cost-limit", default="", help="USD limit for the whole evaluation. Empty: paid steps refuse.")
    run.add_argument(
        "--fresh-patient-values",
        action="store_true",
        help=(
            "Recompute the patient-value mapping and the rules cell for a determinism re-run. "
            "The mapping uses empty extraction and resolution caches inside the attempt folder and "
            "does not write the shared mapping artifact. CLI only; there is no UI toggle."
        ),
    )
    run.add_argument(
        "--fresh-reasoning",
        action="store_true",
        help=(
            "Bypass the reasoning-result cache so a repeat re-runs the lead (cache_hit=false). "
            "Needs --reasoning. --fresh-patient-values only refreshes mapping and rules."
        ),
    )
    run.add_argument(
        "--rerun-stopped",
        default="",
        help="Resume this job folder. Finished tests are not forced.",
    )
    run.add_argument("--preclose", choices=("on", "off"), default="", help="Pre-close for a confirmed setup")
    run.set_defaults(func=guard(_bound(cmd_evaluate_run)))

    confirm = evaluate_sub.add_parser(
        "confirm",
        parents=[json_parent],
        help="Confirm an immutable experiment setup. Nothing is computed.",
    )
    confirm.add_argument("--kb", required=True, help="Graph path")
    confirm.add_argument("--delineator", default=None)
    confirm.add_argument("--reasoning", action="store_true", help="Reasoning mode. Omit for rules-only.")
    confirm.add_argument("--preclose", choices=("on", "off"), default="on")
    confirm.add_argument("--dataset", required=True, help="Dataset namespace")
    confirm.add_argument("--record", action="append", required=True, help="Canonical record id. Repeatable.")
    confirm.add_argument("--patient-version", required=True, help="Patient-values agent version, e.g. V2")
    confirm.add_argument("--patient-model", required=True)
    confirm.add_argument("--reasoning-version", required=True, help="Reasoning agent version, e.g. V9")
    confirm.add_argument("--reasoning-model", required=True)
    confirm.add_argument("--judge-model", required=True)
    confirm.add_argument("--profile", choices=("standard", "free"), default="standard")
    confirm.add_argument("--split-id", required=True, help="Frozen split id")
    confirm.add_argument("--split-fingerprint", required=True, help="Fingerprint of the frozen split")
    confirm.set_defaults(func=guard(_bound(cmd_evaluate_confirm)))

    listing = evaluate_sub.add_parser("list", parents=[json_parent], help="List evaluation folders")
    listing.add_argument("--kb", default="", help="Only evaluations of this graph")
    listing.set_defaults(func=guard(_bound(cmd_evaluate_list)))

    compare_arms = evaluate_sub.add_parser(
        "compare-arms",
        parents=[json_parent],
        help="Agree selected attempts across confirmed arms and write a folder show can read",
    )
    compare_arms.add_argument("--setups", required=True, help="Comma-separated setup ids")
    compare_arms.add_argument("--out", required=True, help="Folder for evaluation.json")
    compare_arms.set_defaults(func=guard(_bound(cmd_evaluate_compare_arms)))

    compare_kb = evaluate_sub.add_parser(
        "compare-kb",
        parents=[json_parent],
        help="Compare two evaluation folders and write a folder show can read",
    )
    compare_kb.add_argument("left", help="Left evaluation folder")
    compare_kb.add_argument("right", help="Right evaluation folder")
    compare_kb.add_argument("--out", required=True, help="Folder for evaluation.json")
    compare_kb.set_defaults(func=guard(_bound(cmd_evaluate_compare_kb)))

    show = evaluate_sub.add_parser("show", parents=[json_parent], help="Read one evaluation")
    show.add_argument(
        "folder",
        help="es2 run, comparison (comparisons/<name> or the bare name), or setup id",
    )
    show.set_defaults(func=guard(_bound(cmd_evaluate_show)))

    rerun = evaluate_sub.add_parser(
        "rerun",
        parents=[json_parent],
        help="Run reasoning again on one test in a new folder",
    )
    rerun.add_argument("folder", help="Original evaluation folder")
    rerun.add_argument("--test", required=True, help="Recording id or test folder name")
    rerun.add_argument(
        "--cost-limit",
        type=float,
        default=None,
        help="New cost limit in USD (default: the original run's limit; none skips paid cells)",
    )
    rerun.add_argument(
        "--answers",
        default=None,
        metavar="PATH",
        help=(
            'JSON {"values": {"<Patient node>": true|false}} with a doctor\'s yes/no answers. '
            "Rules-only, no model. Windows paths are accepted. The run is stamped answered."
        ),
    )
    rerun.add_argument(
        "--override-mapped",
        action="store_true",
        help="Let an answer replace a value the mapper already set (recorded in the stamp).",
    )
    rerun.add_argument(
        "--fresh-delineation",
        action="store_true",
        help=(
            "Force one uncached delineation into a private in-memory cache, leaving the real "
            "delineation cache untouched, so timings.jsonl logs delineation cache_hit=false."
        ),
    )
    rerun.set_defaults(func=guard(_bound(cmd_evaluate_rerun)))

    judge = evaluate_sub.add_parser(
        "judge",
        parents=[json_parent],
        help="Score saved reasoning traces with an LLM judge and write a table",
    )
    judge.add_argument("folder", help="Evaluation folder under data/evaluation")
    judge.add_argument(
        "--tests",
        action="append",
        default=[],
        metavar="ID",
        help="Recording id, comma-separated ids, or @file. Default: every test with a reasoning result.",
    )
    judge.add_argument(
        "--cost-limit",
        default=str(CLI_DEFAULT_COST_LIMIT_USD),
        help="USD limit for judging (default 2.0). 0 refuses every paid call.",
    )
    judge.set_defaults(func=guard(_bound(cmd_evaluate_judge)))

    judge_show = evaluate_sub.add_parser(
        "judge-show",
        parents=[json_parent],
        help="Print a saved reasoning-check table",
    )
    judge_show.add_argument(
        "folder",
        help="Judge folder under data/evaluation, or an evaluation folder",
    )
    judge_show.set_defaults(func=guard(_bound(cmd_evaluate_judge_show)))
