"""Headless evaluation of one KB on labelled recordings.

Free rule evaluation always runs. Reasoning is optional and stops when the
evaluation cost limit is used. Nothing here calls a model itself: assignment,
rule evaluation, and reasoning are the same service functions the CLI already
uses. Tests replace those functions.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Literal, Mapping

from fastapi import HTTPException, status

from app.signal_labels import load_companion_json
from ecgpipeline.signal_labels import MUST_NOT_CALL_GROUP, parse_signal_labels
from evaluation.scoring import (
    SubtypeIndex,
    diagnosis_pool,
    metric_block,
    score,
    score_diagnoses,
)
from evaluation.ground_truth import GroundTruth

REASONING_SKIPPED = "reasoning skipped (budget)"
SETS = ("tune", "held-out")
DEFAULT_SET = "tune"
DEFAULT_AGENT = "V10"

_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")
_SKIP_DATASETS = {"documents", "processed"}
_SECRET_KEYS = {
    "api_key",
    "apikey",
    "api_token",
    "access_token",
    "authorization",
    "local_api_key",
    "openrouter_key",
    "openai_api_key",
}


def evaluation_root(root: Path | None = None) -> Path:
    if root is not None:
        return Path(root)
    from ecgpipeline.paths import EVAL_DATA

    return EVAL_DATA


def _stamp(clock: Callable[[], datetime] | None) -> str:
    moment = clock() if clock is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _settings_roots() -> tuple[Path, Path, Path]:
    from app.config import settings

    return (
        settings.graph_root_resolved,
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
    )




def test_dir_name(signal_id: str) -> str:
    text = str(signal_id or "").strip()
    if not text or ".." in text.replace("\\", "/"):
        raise ValueError(f"Invalid test id {signal_id!r}.")
    slug = text.replace(":", "_").replace("\\", "__").replace("/", "__")
    if not slug or slug in {".", ".."}:
        raise ValueError(f"Invalid test id {signal_id!r}.")
    return slug


def parse_test_ids(values: list[str] | None) -> list[str]:
    ids: list[str] = []
    for value in values or []:
        text = str(value or "").strip()
        if not text:
            continue
        if text.startswith("@"):
            path = Path(text[1:])
            if not path.is_file():
                raise FileNotFoundError(f"Test list not found: {text[1:]}")
            for line in path.read_text(encoding="utf-8").splitlines():
                item = line.strip()
                if item and not item.startswith("#"):
                    ids.append(item)
            continue
        for part in text.split(","):
            item = part.strip()
            if item:
                ids.append(item)
    ordered: list[str] = []
    seen: set[str] = set()
    for item in ids:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    if not ordered:
        raise ValueError("Pass --tests with recording ids or @file.")
    return ordered


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _label_rows(path: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    raw = _read_json(path)
    parsed = parse_signal_labels(raw)
    positive: list[dict[str, str]] = []
    blocked: list[dict[str, str]] = []
    for row in parsed.get("diagnoses") or []:
        if not isinstance(row, dict) or not row.get("label"):
            continue
        if row.get("group") == MUST_NOT_CALL_GROUP:
            blocked.append(dict(row))
        else:
            positive.append(dict(row))
    return positive, blocked


def _walk_recordings(root: Path) -> list[tuple[str, str, Path]]:
    rows: list[tuple[str, str, Path]] = []
    if not root.is_dir():
        return rows
    from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME

    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        dataset = dataset_dir.name
        if dataset in _SKIP_DATASETS or not _SAFE.match(dataset):
            continue
        for signal_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
            name = signal_dir.name
            if not _SAFE.match(name):
                continue
            npy = signal_dir / SIGNAL_FILENAME
            labels = signal_dir / LABEL_FILENAME
            if npy.is_file() and labels.is_file():
                rows.append((dataset, name, labels))
    return rows


def _expected_from_file(signal_id: str, path: Path, source: str) -> dict[str, Any] | None:
    positive, blocked = _label_rows(path)
    if not positive and not blocked:
        return None
    return {
        "signal_id": signal_id,
        "label": signal_id,
        "source": source,
        "editable": source == "uploaded",
        "diagnoses": positive,
        "must_not_call": blocked,
        "set": DEFAULT_SET,
    }


def list_datasets(datasets_root: Path | None = None) -> dict[str, Any]:
    """Dataset summaries for the Evaluation Datasets section (STA-273)."""
    from evaluation.datasets import dataset_format_help, summarize_datasets

    return {
        "datasets": summarize_datasets(datasets_root),
        "format_help": dataset_format_help(),
    }


def list_evaluation_coverage(
    kb: str,
    datasets: list[str],
    *,
    graph_root: Path | None = None,
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    """Read-only uncovered labels for a setup KB and the datasets picked at setup (STA-283, STA-295)."""
    from app.config import settings
    from app.evaluation_job import _score_graph, _score_index
    from app.graph_service import validate_graph_path
    from evaluation.coverage import coverage_report
    from graph_building.paths import GRAPH_NAME

    names = [_require_dataset(item) for item in datasets if str(item or "").strip()]
    text = str(kb or "").strip().replace("\\", "/")
    if not text:
        raise ValueError("Pass a KB path.")
    if not text.lower().endswith(".graphml"):
        text = f"{text.rstrip('/')}/{GRAPH_NAME.as_posix()}"
    root = Path(graph_root) if graph_root is not None else settings.graph_root_resolved
    validate_graph_path(text, root)
    # The graph and the label map come from the scorer's own readers, so a label is
    # covered here exactly when the scorer would map it.
    graph = _score_graph(text, root)
    if graph is None:
        raise ValueError("The KB graph could not be read.")
    return coverage_report(graph, _dataset_store(datasets_root), names, _score_index(text, root))


def upload_dataset_zip(
    data: bytes,
    filename: str,
    datasets_root: Path | None = None,
    max_upload_mb: int | None = None,
) -> dict[str, Any]:
    """Save an uploaded zip and import it. Raises DatasetImportError."""
    import tempfile
    from dataclasses import asdict

    from evaluation.dataset_import import DatasetImportError, import_dataset
    from ecgpipeline.signal_labels import Problem

    name = str(filename or "dataset.zip")
    if not name.lower().endswith(".zip"):
        raise DatasetImportError(
            400,
            [Problem(path="file", message="only .zip uploads are accepted")],
        )
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as handle:
        handle.write(data)
        tmp_path = Path(handle.name)
    try:
        summary, warnings = import_dataset(
            tmp_path,
            root=datasets_root,
            max_upload_mb=max_upload_mb,
        )
        return {
            "dataset": summary,
            "warnings": [asdict(item) for item in warnings],
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def _dataset_store(datasets_root: Path | None = None) -> "DatasetStore":
    from evaluation.datasets import DatasetStore

    return DatasetStore(datasets_root)


def _require_dataset(dataset: str) -> str:
    from ecgpipeline.signal_ids import is_safe_component

    name = str(dataset or "").strip()
    if not name or not is_safe_component(name):
        raise ValueError(f"Invalid dataset name {dataset!r}.")
    return name


def list_dataset_splits(dataset: str, datasets_root: Path | None = None) -> dict[str, Any]:
    from evaluation.splits import default_split_column, editor_columns, list_splits

    name = _require_dataset(dataset)
    store = _dataset_store(datasets_root)
    try:
        default_column, columns = editor_columns(store, name)
        versions = list_splits(name, store=store)
    except FileNotFoundError as exc:
        raise ValueError(str(exc)) from exc
    return {
        "splits": versions,
        "default_column": default_column or default_split_column(store, name),
        "columns": columns,
    }


def propose_dataset_split(
    dataset: str,
    column: str,
    held_out_values: list[str],
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    from evaluation.splits import SplitError, propose_split

    name = _require_dataset(dataset)
    store = _dataset_store(datasets_root)
    try:
        return propose_split(store, name, str(column or "").strip() or "record_id", list(held_out_values))
    except (SplitError, FileNotFoundError) as exc:
        raise ValueError(str(exc)) from exc


def save_dataset_split(
    dataset: str,
    tune: list[str],
    held_out: list[str],
    *,
    made_from: dict[str, Any] | None = None,
    note: str = "",
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    from evaluation.splits import (
        SplitError,
        load_split,
        save_split,
        split_version,
        validate_split_payload,
    )

    name = _require_dataset(dataset)
    store = _dataset_store(datasets_root)
    record_ids = {
        str(row.get("record_id") or "")
        for row in store.records_rows(name)
        if row.get("record_id")
    }
    version = split_version(list(tune), list(held_out))
    existed = False
    existing = load_split(name, version)
    if existing is not None:
        try:
            validate_split_payload(existing, name, record_ids)
            existed = True
        except SplitError:
            existed = False
    try:
        payload = save_split(
            name,
            list(tune),
            list(held_out),
            made_from=made_from,
            note=note,
            store=store,
        )
    except (SplitError, FileNotFoundError) as exc:
        raise ValueError(str(exc)) from exc
    return {"version": str(payload["version"]), "created": not existed}


def resolve_dataset_splits(
    splits: dict[str, str | None] | None,
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    from evaluation.splits import resolve_payload

    store = _dataset_store(datasets_root)
    return resolve_payload(store, splits)


def list_tests(
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    """Dataset records only: ground truth and ``record_hash``. Patients are omitted."""
    from ecgpipeline.content_hash import record_hash, signal_content_hash
    from evaluation.datasets import DatasetStore
    from evaluation.ground_truth import load_ground_truth
    from ecgpipeline.signal_source import UNKNOWN

    store = DatasetStore(datasets_root)
    tests: list[dict[str, Any]] = []
    for name in store.list_names():
        try:
            manifest = store.load_manifest(name)
        except Exception:
            continue
        patient_col = manifest.patient_id_column
        for row in store.records_rows(name):
            record_id = str(row.get("record_id") or "").strip()
            if not record_id:
                continue
            record_dir = store.record_dir(name, record_id)
            try:
                truth = load_ground_truth(record_dir)
            except Exception:
                continue
            npy = store.npy_path(name, record_id)
            try:
                content = signal_content_hash(npy)
            except Exception:
                continue
            ctx_path = store.context_path(name, record_id)
            context = ctx_path.read_text(encoding="utf-8") if ctx_path.is_file() else None
            patient_id = str(row.get(patient_col) or record_id) if patient_col else record_id
            signal_id = f"dataset:{name}/{record_id}"
            tests.append(
                {
                    "signal_id": signal_id,
                    "dataset": name,
                    "patient_id": patient_id,
                    "record_id": record_id,
                    "split": None,
                    "ground_truth": truth.as_canonical(),
                    "record_hash": record_hash(content, truth, row, context),
                }
            )
    return {"tests": tests}


def _locate(
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
) -> tuple[Path, str]:
    """Return the upload root the existing loader should read, and the source."""
    from symptom_detection.signal_catalog import find_record

    try:
        find_record(signal_id, signal_root, uploaded_root)
        return uploaded_root, "uploaded"
    except HTTPException:
        pass
    if signal_root.resolve() == uploaded_root.resolve():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No labelled recording {signal_id}.",
        )
    try:
        find_record(signal_id, signal_root, signal_root)
    except HTTPException as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No labelled recording {signal_id}.",
        ) from exc
    return signal_root, "dataset"


def load_expected(
    signal_id: str,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
) -> dict[str, Any]:
    if signal_root is None or uploaded_root is None:
        _graph, signal_root, uploaded_root = _settings_roots()
    from symptom_detection.signal_catalog import find_record

    loader_root, source = _locate(signal_id, signal_root, uploaded_root)
    record = find_record(signal_id, signal_root, loader_root)
    if record.json_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No labelled recording {signal_id}.",
        )
    row = _expected_from_file(signal_id, record.json_path, source)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{signal_id} has no diagnosis labels.",
        )
    return row


def _names(rows: list[Any]) -> list[str]:
    names: list[str] = []
    for item in rows:
        if isinstance(item, dict):
            label = str(item.get("label") or "").strip()
        else:
            label = str(item or "").strip()
        if label and label not in names:
            names.append(label)
    return names


_metric_block = metric_block
_diagnosis_pool = diagnosis_pool


def _called_from_ranking(ranking: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(ranking, list):
        return names
    for item in ranking:
        if not isinstance(item, dict):
            continue
        peaks = item.get("active_r_peaks") or []
        if item.get("active") or item.get("overlay_active") or peaks:
            name = str(item.get("name") or "").strip()
            if name and name not in names:
                names.append(name)
    return names


def _result_log(result: dict[str, Any]) -> dict[str, Any]:
    log = result.get("log")
    return log if isinstance(log, dict) else {}


def _v5_store(result: dict[str, Any], key: str) -> dict[str, Any]:
    payload = result.get(key)
    if isinstance(payload, dict):
        return payload
    payload = _result_log(result).get(key)
    return payload if isinstance(payload, dict) else {}


def _v5_report_store(result: dict[str, Any]) -> dict[str, Any] | None:
    for source in (result, _result_log(result)):
        report = source.get("report")
        if isinstance(report, dict) and isinstance(report.get("sections"), dict):
            return report
    return None


def _is_v5_result(result: dict[str, Any]) -> bool:
    return _v5_report_store(result) is not None


def _v5_section_markdown(payload: Any) -> str:
    if isinstance(payload, dict):
        return str(payload.get("markdown") or "")
    if isinstance(payload, str):
        return payload
    return ""


def _v5_report_markdown(report: Mapping[str, Any] | None) -> str:
    payload = report if isinstance(report, Mapping) else {}
    sections = payload.get("sections") if isinstance(payload.get("sections"), dict) else {}
    parts: list[str] = []
    for key in ("findings", "conclusion"):
        text = _v5_section_markdown(sections.get(key))
        if text.strip():
            parts.append(text)
    return "\n\n".join(parts)


def _called_from_v5_ledger(result: dict[str, Any]) -> list[str]:
    from reasoning.preclose import STATUS_PRESENT

    ledger = _v5_store(result, "ledger")
    rows = ledger.get("rows") if isinstance(ledger.get("rows"), dict) else {}
    names: list[str] = []
    for dx_id, row in rows.items():
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or "") != STATUS_PRESENT:
            continue
        text = str(dx_id).strip()
        if text and text not in names:
            names.append(text)
    return names


def _explicit_citations_v5(result: dict[str, Any]) -> set[str]:
    from reasoning.checks import present_named_in_text

    return set(present_named_in_text(_v5_report_markdown(_v5_report_store(result))))


def _v5_report_errors(result: dict[str, Any]) -> list[str]:
    from reasoning.checks import write_check_issues

    report = _v5_report_store(result) or {}
    sections = report.get("sections") if isinstance(report.get("sections"), dict) else {}
    findings = _v5_section_markdown(sections.get("findings"))
    conclusion = _v5_section_markdown(sections.get("conclusion"))
    if not findings.strip() and not conclusion.strip():
        return ["Report is empty."]
    case = _v5_store(result, "case")
    ledger = _v5_store(result, "ledger")
    evidence = _v5_store(result, "evidence")
    errors: list[str] = []
    for text in (findings, conclusion):
        if not text.strip():
            continue
        issues, _by_evidence, _by_embed = write_check_issues(
            text,
            case=case,
            evidence=evidence,
            ledger=ledger,
        )
        errors.extend(issue.error for issue in issues)
    return errors


def _called_from_reasoning(result: dict[str, Any]) -> list[str]:
    if _is_v5_result(result):
        return _called_from_v5_ledger(result)
    names = _called_from_ranking(result.get("diagnosis_ranking"))
    log = _result_log(result)
    overlay = log.get("overlay") if isinstance(log.get("overlay"), dict) else {}
    diagnoses = overlay.get("diagnoses") if isinstance(overlay.get("diagnoses"), dict) else {}
    for name, item in diagnoses.items():
        if not isinstance(item, dict):
            continue
        if item.get("active") or item.get("active_r_peaks"):
            text = str(name).strip()
            if text and text not in names:
                names.append(text)
    for item in log.get("diagnoses") or []:
        if isinstance(item, dict) and item.get("overlay_active"):
            text = str(item.get("name") or "").strip()
            if text and text not in names:
                names.append(text)
    if names:
        return names
    return _called_from_ranking(log.get("diagnosis_ranking"))


def _nonempty(value: Any) -> bool:
    if isinstance(value, list):
        return len(value) > 0
    if isinstance(value, dict):
        return any(isinstance(item, list) and item for item in value.values())
    return False


def _motivation_cited(motivations: Any) -> bool:
    if not isinstance(motivations, list):
        return False
    for item in motivations:
        if not isinstance(item, dict):
            continue
        if _nonempty(item.get("citations")) or _nonempty(item.get("grounds")):
            return True
    return False


def _rule_citations(result: dict[str, Any]) -> set[str]:
    rules = result.get("rules") if isinstance(result.get("rules"), dict) else {}
    visualization = rules.get("visualization") if isinstance(rules, dict) else None
    if not isinstance(visualization, list):
        visualization = result.get("visualization") if isinstance(result.get("visualization"), list) else []
    cited: set[str] = set()
    for rule in visualization:
        if not isinstance(rule, dict) or rule.get("satisfied") is False:
            continue
        if not str(rule.get("rule_name") or "").strip():
            continue
        for name in rule.get("resulting_diagnoses") or []:
            text = str(name).strip()
            if text:
                cited.add(text)
    return cited


def _explicit_citations(result: dict[str, Any]) -> set[str]:
    if _is_v5_result(result):
        return _explicit_citations_v5(result)
    cited: set[str] = set()
    ranking = result.get("diagnosis_ranking")
    if isinstance(ranking, list):
        for item in ranking:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if name and (_nonempty(item.get("citations")) or _motivation_cited(item.get("motivations"))):
                cited.add(name)
    log = _result_log(result)
    for item in log.get("diagnoses") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if name and (_nonempty(item.get("citations")) or _motivation_cited(item.get("motivations"))):
            cited.add(name)
    return cited


def _report_errors(result: dict[str, Any]) -> list[str]:
    if _is_v5_result(result):
        return _v5_report_errors(result)
    from reasoning.report_model import validate_report

    log = _result_log(result)
    report = result.get("report")
    if not isinstance(report, list):
        report = log.get("report") if isinstance(log.get("report"), list) else []
    if not report:
        return ["Report is empty."]
    allowed = result.get("allowed_links")
    if not isinstance(allowed, list):
        allowed = log.get("allowed_links") if isinstance(log.get("allowed_links"), list) else []
    if "window_ordinals" in result:
        ordinals = result.get("window_ordinals") or []
    elif isinstance(log, dict) and "window_ordinals" in log:
        ordinals = log.get("window_ordinals") or []
    else:
        ordinals = [0]
    try:
        window = [int(item) for item in ordinals]
    except (TypeError, ValueError):
        window = [0]
    leads = result.get("leads") if result.get("leads") is not None else log.get("leads")
    start = result.get("window_start_s", log.get("window_start_s"))
    end = result.get("window_end_s", log.get("window_end_s"))
    try:
        start_s = float(start) if start is not None else None
        end_s = float(end) if end is not None else None
    except (TypeError, ValueError):
        start_s = None
        end_s = None
    quotes = result.get("node_quotes")
    if not isinstance(quotes, dict):
        quotes = log.get("node_quotes") if isinstance(log.get("node_quotes"), dict) else {}
    return validate_report(
        report,
        [item for item in allowed if isinstance(item, dict)],
        window_ordinals=window,
        leads=leads if isinstance(leads, list) else None,
        window_start_s=start_s,
        window_end_s=end_s,
        node_quotes=quotes,
    )


def check_result(
    expected: dict[str, Any] | GroundTruth,
    result: dict[str, Any] | None,
    *,
    mode: str,
    graph: Any | None = None,
) -> dict[str, Any]:
    """Deterministic checks. ``mode`` is ``free`` or ``reasoning``.

    ``graph`` is the evaluated KB. A called descendant of an expected
    diagnosis is a match. A called ancestor is a semi-match and does not
    pass ``expected_present``. ``must_not_call_absent`` stays an exact
    name check. Dataset scoring goes through ``evaluation.scoring.score``.
    """
    payload = result if isinstance(result, dict) else {}
    if isinstance(expected, GroundTruth):
        checked = score(expected, payload, mode=mode, graph=graph)
    else:
        expected_names = _names(list(expected.get("diagnoses") or []))
        blocked_names = _names(list(expected.get("must_not_call") or []))
        checked = score_diagnoses(expected_names, blocked_names, payload, mode=mode, graph=graph)
    if mode == "reasoning" and checked.get("verdict") not in {"not_evaluable", "unavailable"}:
        errors = _report_errors(payload)
        checks = dict(checked.get("checks") or {})
        checks["report_valid"] = {"pass": not errors, "errors": errors}
        checked = dict(checked)
        checked["checks"] = checks
        checked["verdict"] = (
            "pass" if all(bool(item.get("pass")) for item in checks.values()) else "fail"
        )
    if mode == "reasoning":
        from evaluation.scoring import report_outcome_fields

        checked = {**checked, **report_outcome_fields(payload)}
    return checked


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SECRET_KEYS or str(key) in _SECRET_KEYS:
                cleaned[key] = "***"
            elif key == "data" and isinstance(item, dict):
                continue
            elif key == "labels" and isinstance(item, dict):
                continue
            else:
                cleaned[key] = _redact(item)
        return cleaned
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")





def _graph_parts(kb: str) -> tuple[str, str]:
    """Return ``(graph_run_key, graph_path)`` for a KB relative path."""
    from graph_building.paths import GRAPH_NAME

    text = str(kb or "").strip().replace("\\", "/")
    relative = Path(text)
    if relative.suffix.lower() == ".graphml":
        parent = relative.parent.as_posix()
        return (parent if parent not in {".", ""} else text, text)
    return text, f"{text.rstrip('/')}/{GRAPH_NAME.as_posix()}"


def _v5_result_payload(run_dir: Path) -> dict[str, Any]:
    """Map a finished V5 run onto the payload ``check_result`` already scores."""
    from ecgpipeline.llm_cost import provider_total, token_totals
    from graph_building.continuation import load_continuation
    from graph_building.cost import load_step_cost_series
    from reasoning.preclose import STATUS_PRESENT
    from reasoning.run_state import (
        CASE_STORE,
        CHECKS_STORE,
        EVIDENCE_STORE,
        LEDGER_STORE,
        REPORT_STORE,
        ReasoningRunState,
        discard_reasoning_run_state,
    )
    from reasoning.checks import downgraded_checks_from_store
    from run_records.log import read_run_log

    continuation = load_continuation(run_dir) or {}
    loaded = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        case = loaded.read().payload(CASE_STORE)
        ledger = loaded.read().payload(LEDGER_STORE)
        evidence = loaded.read().payload(EVIDENCE_STORE)
        report = loaded.read().payload(REPORT_STORE)
        downgraded = downgraded_checks_from_store(loaded.read().payload(CHECKS_STORE))
    finally:
        discard_reasoning_run_state(run_dir)

    rows = ledger.get("rows") if isinstance(ledger.get("rows"), dict) else {}
    items = evidence.get("items") if isinstance(evidence.get("items"), dict) else {}
    ranking: list[dict[str, Any]] = []
    diagnoses: list[dict[str, Any]] = []
    for dx_id, row in rows.items():
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or "") != STATUS_PRESENT:
            continue
        name = str(dx_id).strip()
        if not name:
            continue
        citations: list[dict[str, str]] = []
        for eid in row.get("evidence_ids") or []:
            item = items.get(str(eid)) if isinstance(items, dict) else None
            if isinstance(item, dict):
                for ref in item.get("refs") or []:
                    text = str(ref or "").strip()
                    if text:
                        citations.append({"kind": "ref", "id": text})
            citations.append({"kind": "evidence", "id": str(eid)})
        if not citations:
            citations.append({"kind": "ledger", "id": name})
        ranking.append({"name": name, "active": True, "citations": citations})
        diagnoses.append(
            {
                "name": name,
                "overlay_active": True,
                "motivations": [{"citations": citations}],
            }
        )

    sections = report.get("sections") if isinstance(report.get("sections"), dict) else {}
    parts: list[str] = []
    for key in ("technical_quality", "findings", "conclusion"):
        body = sections.get(key)
        if isinstance(body, dict):
            text = str(body.get("markdown") or body.get("body") or "").strip()
        else:
            text = str(body or "").strip()
        if text:
            parts.append(text)
    markdown = "\n\n".join(parts) if parts else "Reasoning finished."
    ordinals = (case.get("beat_index") if isinstance(case.get("beat_index"), dict) else {}).get("ordinals") or [0]
    try:
        window = [int(item) for item in ordinals]
    except (TypeError, ValueError):
        window = [0]
    if not window:
        window = [0]

    cost_rows = load_step_cost_series(run_dir)
    usd = provider_total(cost_rows)
    prompt, completion = token_totals(cost_rows)
    try:
        events = read_run_log(run_dir)
    except Exception:
        events = []

    extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
    stopped: dict[str, Any] = {}
    if str(extra.get("stop_reason") or "") == "cost limit reached":
        # STA-490: the run was cut off by the cap. The fallback report below is a stand-in,
        # not a finished answer, and the evaluation must not score it.
        stopped = {"stopped_reason": "cost_limit"}
    return {
        **stopped,
        "id": str(run_dir),
        "status": str(continuation.get("status") or "completed"),
        "diagnosis_ranking": ranking,
        "case": case if isinstance(case, dict) else {},
        "ledger": ledger if isinstance(ledger, dict) else {},
        "evidence": evidence if isinstance(evidence, dict) else {},
        "report": report if isinstance(report, dict) else {},
        "report_downgraded_checks": downgraded,
        "log": {
            "status": str(continuation.get("status") or "completed"),
            "report": [{"type": "text", "markdown": markdown}],
            "cost": {"usd": usd, "total_tokens": int(prompt + completion), "usd_known": usd is not None},
            "diagnoses": diagnoses,
            "allowed_links": [],
            "window_ordinals": window,
        },
        "trace": [item for item in events if isinstance(item, dict)],
        "cost_usd": usd,
    }


def _run_v5_reasoning(
    *,
    graph_relative_path: str,
    signal_id: str,
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    origin: str,
    agent_name: str = DEFAULT_AGENT,
    delineation_strategy: str | None = None,
    window_start_sample: int | None = None,
    window_end_sample: int | None = None,
    synchronous: bool = True,
    config: dict[str, Any] | None = None,
    run_dir: Path | None = None,
    documents: list[dict[str, Any]] | None = None,
    patient_values: dict[str, Any] | None = None,
    patient_values_mode: str = "overlay",
    mapping_bundle: dict[str, Any] | None = None,
    selected_delineation: dict[str, Any] | None = None,
    slot_range: str = "all",
    **_kwargs: Any,
) -> dict[str, Any]:
    """Seed and run a reasoning package in-process (same start as ``POST /api/reasoning/runs``)."""
    del window_start_sample, window_end_sample, synchronous
    chosen_range = str(slot_range or "").strip() or "all"
    from app.reasoning_service import _execute_run
    from symptom_detection.signal_catalog import decode_signal_id
    from graph_building.continuation import load_continuation
    from reasoning.paths import reasoning_run_dir
    from reasoning.run_scope import stamp_run_origin
    from reasoning.run_state import discard_reasoning_run_state
    from reasoning.seed import MissingWindowInput, seed_reasoning_run

    if str(origin or "").strip() not in ("app", "evaluation"):
        raise ValueError(f"run origin must be 'app' or 'evaluation', got {origin!r}")
    kind, dataset, name = decode_signal_id(signal_id)
    graph_run_key, graph_path = _graph_parts(graph_relative_path)
    chosen = str(agent_name or DEFAULT_AGENT).strip() or DEFAULT_AGENT
    target = Path(run_dir) if run_dir is not None else reasoning_run_dir(graph_run_key, kind, dataset, name, chosen)
    target.mkdir(parents=True, exist_ok=True)
    from app.reasoning_service import _stamp_run_kb_hash

    _stamp_run_kb_hash(target, graph_relative_path)
    try:
        seed_reasoning_run(
            target,
            graph_path=graph_path,
            graph_run_key=graph_run_key,
            recording_id=signal_id,
            signal_id=signal_id,
            slot_range=chosen_range,
            agent_name=chosen,
            graph_root=graph_root,
            signal_root=signal_root,
            uploaded_root=uploaded_root,
            delineation_strategy=delineation_strategy,
            config=config,
            documents=documents,
            patient_values=patient_values,
            patient_values_mode=patient_values_mode,
            mapping_bundle=mapping_bundle,
            selected_delineation=selected_delineation,
        )
    except MissingWindowInput as exc:
        raise RuntimeError(str(exc)) from exc
    stamp_run_origin(target, origin)
    discard_reasoning_run_state(target)
    if "cost_limit_usd" in _kwargs:
        from reasoning.run_scope import load_run_scope, save_run_scope

        scope = load_run_scope(target)
        scope["cost_limit_usd"] = _kwargs.get("cost_limit_usd")
        save_run_scope(target, scope)
    _execute_run(
        target,
        agent_name=chosen,
        recording_id=signal_id,
        graph_label=graph_path,
        slot_range=chosen_range,
        operator_goal="",
    )
    continuation = load_continuation(target) or {}
    if str(continuation.get("status") or "") == "failed":
        raise RuntimeError(str(continuation.get("note") or "V5 reasoning failed."))
    return _v5_result_payload(target)


def run_reasoning(**kwargs: Any) -> dict[str, Any]:
    """Public name for :func:`_run_v5_reasoning`. Same behaviour."""
    return _run_v5_reasoning(**kwargs)




def _totals(rows: list[dict[str, Any]], spent: float | None, subtypes: SubtypeIndex | None = None) -> dict[str, Any]:
    index = subtypes if isinstance(subtypes, SubtypeIndex) else SubtypeIndex()
    rows = [
        row
        for row in rows
        if str((row.get("public") or {}).get("set") or DEFAULT_SET) in SETS
    ]
    free_pass = sum(1 for row in rows if row["public"]["free"]["verdict"] == "pass")
    free_not_evaluable = sum(1 for row in rows if row["public"]["free"]["verdict"] == "not_evaluable")
    free_fail = sum(1 for row in rows if row["public"]["free"]["verdict"] == "fail")
    reasoning_rows = [row["public"]["reasoning"] for row in rows if row["public"]["reasoning"]]
    scored_reasoning = [
        item
        for item in reasoning_rows
        if item and item.get("verdict") not in {REASONING_SKIPPED, "not_evaluable", "stopped"} and isinstance(item.get("checks"), dict)
    ]
    report_fallbacks = sum(1 for item in reasoning_rows if item and item.get("report_outcome") == "fallback")
    return {
        "tests": len(rows),
        "report_fallback_count": report_fallbacks,
        "report_fallback_rate": round(report_fallbacks / len(reasoning_rows), 6) if reasoning_rows else None,
        "free_pass": free_pass,
        "free_fail": free_fail,
        "free_not_evaluable": free_not_evaluable,
        "reasoning_pass": sum(1 for item in reasoning_rows if item and item.get("verdict") == "pass"),
        "reasoning_fail": sum(1 for item in reasoning_rows if item and item.get("verdict") == "fail"),
        "reasoning_not_evaluable": sum(1 for item in reasoning_rows if item and item.get("verdict") == "not_evaluable"),
        "reasoning_skipped": sum(1 for item in reasoning_rows if item and item.get("verdict") == REASONING_SKIPPED),
        "cost_usd": spent,
        "free_diagnosis": _diagnosis_pool([row["public"]["free"] for row in rows], index),
        "reasoning_diagnosis": _diagnosis_pool(scored_reasoning, index),
    }


def _fmt_ratio(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):.3f}"


def _metric_line(label: str, block: Any) -> str:
    metrics = block if isinstance(block, dict) else {}
    return (
        f"{label} accuracy {_fmt_ratio(metrics.get('accuracy'))} "
        f"precision {_fmt_ratio(metrics.get('precision'))} "
        f"recall {_fmt_ratio(metrics.get('recall'))}"
    )


def _summary_text(payload: dict[str, Any]) -> str:
    totals = payload.get("totals") if isinstance(payload.get("totals"), dict) else {}
    tests = int(totals.get("tests") or 0)
    free_pass = int(totals.get("free_pass") or 0)
    free_metrics = totals.get("free_diagnosis") if isinstance(totals.get("free_diagnosis"), dict) else {}
    lines = [f"{payload.get('folder')} free {free_pass}/{tests} pass"]
    if "reasoning" in (payload.get("modes") or []):
        reasoned = int(totals.get("reasoning_pass") or 0)
        lines[0] = f"{payload.get('folder')} free {free_pass}/{tests} pass reasoning {reasoned}/{tests} pass"
    lines.append(_metric_line("free semi-as-match (lenient)", free_metrics.get("semi_as_match")))
    lines.append(_metric_line("free semi-as-miss (strict)", free_metrics.get("semi_as_miss")))
    if "reasoning" in (payload.get("modes") or []):
        reasoning_metrics = totals.get("reasoning_diagnosis") if isinstance(totals.get("reasoning_diagnosis"), dict) else {}
        lines.append(_metric_line("reasoning semi-as-match (lenient)", reasoning_metrics.get("semi_as_match")))
        lines.append(_metric_line("reasoning semi-as-miss (strict)", reasoning_metrics.get("semi_as_miss")))
    label_map = totals.get("label_map") if isinstance(totals.get("label_map"), dict) else {}
    if label_map.get("status") not in {None, "ok"}:
        lines.append(f"label map {label_map['status']}")
    over = payload.get("over_cap_usd")
    if isinstance(over, (int, float)) and not isinstance(over, bool) and float(over) > 0:
        lines.append(f"over cap by ${float(over):.2f}")
    return "\n".join(lines)


FolderScope = Literal["read", "runs", "setups", "write", "comparisons", "judge", "internal"]


class NotComparisonBranch(Exception):
    """Show's comparison branch does not own this id. Not a 400."""


def _host_flavour() -> type[PurePosixPath] | type[PureWindowsPath]:
    return PureWindowsPath if os.name == "nt" else PurePosixPath


def _scope_roots(scope: str, root: Path | None) -> tuple[tuple[Path, ...], Path]:
    """Roots and the relative-id base, looked up when the caller asks.

    ``evaluation_root`` is this module's attribute, so a test that patches
    ``app.evaluation_service.evaluation_root`` is honoured. ``GENERATED_ROOT``
    is read from ``ecgpipeline.paths`` at the same moment.
    """
    if scope == "internal":
        if not isinstance(root, Path):
            raise TypeError("INTERNAL root must be a Path")
        return (root,), root
    from ecgpipeline.paths import GENERATED_ROOT

    eval_root = evaluation_root()
    setups = Path(GENERATED_ROOT) / "evaluation_setups"
    if scope == "read":
        return (eval_root, setups), eval_root
    if scope == "runs":
        runs = setups / "runs"
        return (runs,), runs
    if scope == "setups":
        return (setups,), setups
    if scope == "write":
        dest = eval_root / "comparisons"
        return (dest,), dest
    if scope == "comparisons":
        dest = eval_root / "comparisons"
        return (dest,), dest
    if scope == "judge":
        return (eval_root,), eval_root
    raise ValueError(f"unknown evaluation folder scope {scope!r}")


def _strip_one_comparisons_prefix(raw: str) -> str:
    """Drop exactly one leading ``comparisons/``. ``comparisons/comparisons/x`` stays nested."""
    text = str(raw).replace("\\", "/")
    prefix = "comparisons/"
    if text.startswith(prefix):
        return text[len(prefix):]
    return str(raw)


def _not_this_comparison(raw: str, flavour: type[PurePosixPath] | type[PureWindowsPath]) -> bool:
    """An absolute or drive id is the folder branch's problem. UNC stays a refusal."""
    from ecgpipeline.portable_paths import whole_string_invalid

    text = "" if raw is None else str(raw)
    if whole_string_invalid(text, flavour):
        return False
    if flavour is PureWindowsPath and _DRIVE_PREFIX.match(text):
        return True
    if flavour is PurePosixPath and text.startswith("/"):
        return True
    parsed = flavour(text.replace("\\", "/") if flavour is PurePosixPath else text)
    return parsed.is_absolute()


_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


def _label_for(resolved: Path, scope: str, internal_root: Path | None) -> str:
    if scope == "internal":
        base = Path(internal_root).resolve() if internal_root is not None else resolved
        return resolved.resolve().relative_to(base).as_posix()
    eval_root = evaluation_root().resolve()
    try:
        return resolved.resolve().relative_to(eval_root).as_posix()
    except ValueError:
        return str(resolved)


def confine_evaluation_folder(
    raw: str,
    scope: FolderScope,
    *,
    root: Path | None = None,
) -> tuple[Path, str]:
    """Confine one folder id. Lexical refusal happens before any filesystem call.

    Returns the resolved path and the label a later call can send back.
    A path under the evaluation root is labelled relative to that root.
    INTERNAL labels are relative to ``root``. Anything else (an es2 run) keeps
    its resolved absolute path as the label.
    """
    from ecgpipeline.portable_paths import confine_path, confine_resolved

    flavour = _host_flavour()
    if scope == "comparisons" and _not_this_comparison(raw, flavour):
        raise NotComparisonBranch()
    if scope == "write":
        from ecgpipeline.portable_paths import whole_string_invalid

        text = "" if raw is None else str(raw)
        folded = text.replace("\\", "/") if flavour is PurePosixPath else text
        absolute = flavour(folded).is_absolute() if not whole_string_invalid(text, flavour) else True
        if whole_string_invalid(text, flavour) or absolute or (flavour is PureWindowsPath and _DRIVE_PREFIX.match(text)):
            from ecgpipeline.portable_paths import InvalidFolderPath

            raise InvalidFolderPath()
    folder_text = _strip_one_comparisons_prefix(raw) if scope == "comparisons" else raw
    roots, base = _scope_roots(scope, root)
    lexical = confine_path(folder_text, roots, base=base, flavour=flavour)
    try:
        resolved = Path(lexical.path).resolve()
        resolved_roots = [Path(item).resolve() for item in roots]
    except OSError as exc:
        from ecgpipeline.portable_paths import OutsideFolderPath

        raise OutsideFolderPath() from exc
    stripped = confine_resolved(str(resolved), resolved_roots, flavour=flavour)
    final = Path(stripped)
    return final, _label_for(final, scope, root if scope == "internal" else None)


