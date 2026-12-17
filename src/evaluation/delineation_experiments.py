"""Run the math engine under several delineators; save raw outputs; rescore offline.

Raw results are written before any diagnosis-label matching. Scoring reads those
files plus a hand-filled mapping CSV and does not re-delineate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ecgpipeline.paths import DATASETS_ROOT, EVAL_DATA, REPO_ROOT, RUNS_DIR
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.delineation_runtime import get_delineator, list_available_strategy_names
from symptom_detection.graph_loading import load_graphml

DEFAULT_GRAPH_RUN = RUNS_DIR / "run_20261012_234540_V2_424-nodes"
DEFAULT_OUTPUT_ROOT = EVAL_DATA / "delineation_experiments"
DEFAULT_MAPPING_CSV = DEFAULT_OUTPUT_ROOT / "diagnosis_mapping.csv"
DEFAULT_DATASET = "ludb"
DEFAULT_GT_OFFSETS_MS = (0, 10, 20, 40)
DEFAULT_SEEDS = (0,)
DEFAULT_NEUROKIT_STRATEGIES = ("NeurokitDwt", "NeurokitProminence")
DEFAULT_RESTRICT_TO_ANNOTATED = True


MAPPING_FIELDS = ("node_name", "ludb_label", "ludb_group", "notes", "checked")
CHECKED_TRUE = {"1"}

def graphml_path(graph_run: Path | str) -> Path:
    path = Path(graph_run)
    if path.suffix.lower() == ".graphml":
        return path
    candidate = path / "Graph.graphml"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"No Graph.graphml at {path}")


def _ludb_record_roots() -> list[Path]:
    from ecgpipeline.paths import DATASETS_ROOT

    dataset_records = DATASETS_ROOT / "ludb" / "records"
    return [dataset_records] if dataset_records.is_dir() else []


def _ludb_record_dir(record_id: str) -> Path:
    name = str(record_id)
    for root in _ludb_record_roots():
        folder = root / name
        if (folder / "signal.npy").is_file() and (folder / "label.json").is_file():
            return folder
    return DATASETS_ROOT / "ludb" / "records" / name


def list_ludb_record_ids() -> list[str]:
    seen: dict[str, None] = {}
    for root in _ludb_record_roots():
        for path in root.iterdir():
            if path.is_dir() and (path / "label.json").is_file():
                seen.setdefault(path.name, None)

    def _sort_key(value: str) -> tuple[int, str]:
        return (0, int(value)) if value.isdigit() else (1, value)

    return sorted(seen, key=_sort_key)


def default_record_ids() -> list[str]:
    from evaluation.common import load_index

    index = load_index(EVAL_DATA / "processed" / "ludb")
    if not index.empty and "record_id" in index.columns:
        return [str(item) for item in index["record_id"].tolist()]
    return list_ludb_record_ids()


def _as_int_samples(raw: Any) -> list[int]:
    if raw is None:
        return []
    values: list[int] = []
    for item in list(raw):
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if number != number:
            continue
        values.append(int(round(number)))
    return values


def annotated_stretch_from_label(
    label: dict[str, Any],
    *,
    lead: str | None = None,
) -> tuple[int, int] | None:
    """Half-open ``[start, end)`` covered by human P/QRS/T marks in ``label.json``.

    LUDB annotates only the middle of each 10 s strip. Default is the union of
    every lead; pass ``lead`` for that channel alone. Q/S are not in the file.
    """
    raw = label.get("delineation") if isinstance(label.get("delineation"), dict) else {}
    from delineation.delineation_models.GroundTruthLudb import HUMAN_FIDUCIAL_KEYS
    samples: list[int] = []
    if lead is not None:
        block = raw.get(lead)
        blocks = [block] if isinstance(block, dict) else []
    else:
        blocks = [item for item in raw.values() if isinstance(item, dict)]
    for block in blocks:
        for key in HUMAN_FIDUCIAL_KEYS:
            samples.extend(_as_int_samples(block.get(key)))
    if not samples:
        return None
    return min(samples), max(samples) + 1


def diagnosis_node_names(graph: Any) -> list[str]:
    """GraphML node ids whose ``type`` is ``Diagnosis``."""
    names = [
        str(node)
        for node, attrs in graph.nodes(data=True)
        if (attrs or {}).get("type") == "Diagnosis"
    ]
    return sorted(names)


def mapping_row_checked(row: dict[str, str]) -> bool:
    return str(row.get("checked") or "").strip() in CHECKED_TRUE


def json_ready(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, np.ndarray):
        return [json_ready(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item) for item in value]
    if hasattr(value, "tolist"):
        try:
            return json_ready(value.tolist())
        except Exception:
            pass
    return str(value)


@dataclass(frozen=True)
class Condition:
    name: str
    delineator: str
    offset_ms: float | None
    seed: int | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "delineator": self.delineator,
            "offset_ms": self.offset_ms,
            "seed": self.seed,
        }


def _expand_conditions(
    *,
    gt_offsets_ms: Sequence[float] = DEFAULT_GT_OFFSETS_MS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    neurokit_strategies: Sequence[str] = DEFAULT_NEUROKIT_STRATEGIES,
    include_ground_truth: bool = True,
) -> list[Condition]:
    conditions: list[Condition] = []
    if include_ground_truth:
        for offset in gt_offsets_ms:
            offset_f = float(offset)
            seed_values: Sequence[int | None]
            if offset_f == 0:
                seed_values = (int(seeds[0]) if seeds else 0,)
            else:
                seed_values = tuple(int(seed) for seed in seeds) or (0,)
            for seed in seed_values:
                if offset_f == 0:
                    name = "GT"
                else:
                    name = f"GT+{int(offset_f) if offset_f.is_integer() else offset_f}ms"
                    if len(seed_values) > 1:
                        name = f"{name}_seed{seed}"
                conditions.append(
                    Condition(name=name, delineator="GroundTruthLudb", offset_ms=offset_f, seed=int(seed or 0))
                )
    for strategy in neurokit_strategies:
        conditions.append(Condition(name=strategy, delineator=strategy, offset_ms=None, seed=None))
    return conditions


def _instantiate_delineator(condition: Condition):
    if condition.delineator == "GroundTruthLudb":
        from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator

        return GroundTruthLudbDelineator(
            offset_ms=float(condition.offset_ms or 0.0),
            seed=int(condition.seed or 0),
        )
    delineator, _name = get_delineator(condition.delineator)
    return delineator


def _ludb_by_group(labels: dict[str, Any]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for item in labels.get("diagnoses") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("label") or "").strip()
        if not text:
            continue
        group = str(item.get("group") or "Ungrouped")
        grouped.setdefault(group, []).append(text)
    return grouped


def _diagnosis_attrs(detector: AnomalyDetector, node_name: str) -> dict[str, Any]:
    attrs = detector.graph.nodes.get(node_name) or {}
    keep = {}
    for key in ("Name", "name", "description", "Description", "type"):
        if key in attrs:
            keep[key] = attrs[key]
    return json_ready(keep)


def fired_diagnoses_from_rules(rules: dict[str, Any] | None, detector: AnomalyDetector | None = None) -> list[dict[str, Any]]:
    if not rules:
        return []
    names = [str(name) for name in (rules.get("resulting_diagnoses") or [])]
    traces_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rule in ((rules.get("trace") or {}).get("rules") or []):
        if not isinstance(rule, dict) or not rule.get("satisfied"):
            continue
        payload = {
            "rule_name": rule.get("rule_name"),
            "formula": rule.get("formula"),
            "value": json_ready(rule.get("value")),
            "beat_ids": json_ready(rule.get("beat_ids")),
            "indexes": json_ready(rule.get("indexes")),
            "triggered_symptoms": json_ready(rule.get("triggered_symptoms")),
        }
        for dx in rule.get("resulting_diagnoses") or []:
            traces_by_name[str(dx)].append(payload)
    out: list[dict[str, Any]] = []
    for name in names:
        entry: dict[str, Any] = {
            "name": name,
            "rules": traces_by_name.get(name, []),
        }
        if detector is not None:
            entry["node"] = _diagnosis_attrs(detector, name)
        out.append(entry)
    return out


def build_result_row(
    *,
    record_id: str,
    condition: Condition,
    graph_run_path: Path,
    labels: dict[str, Any],
    rules: dict[str, Any] | None,
    n_beats: int | None,
    elapsed_s: float,
    error: str | None,
    detector: AnomalyDetector | None,
    restrict_to_annotated: bool = True,
    annotated_span: tuple[int, int] | None = None,
    st_baseline_ref_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "record_id": str(record_id),
        "condition": condition.name,
        "delineator": condition.delineator,
        "seed": condition.seed,
        "offset_ms": condition.offset_ms,
        "graph_run_path": str(graph_run_path),
        "n_beats": n_beats,
        "elapsed_s": elapsed_s,
        "error": error,
        "restrict_to_annotated": bool(restrict_to_annotated),
        "annotated_span": list(annotated_span) if annotated_span else None,
        "resulting_diagnoses": list(rules.get("resulting_diagnoses") or []) if rules else [],
        "satisfied_rules": list(rules.get("satisfied_rules") or []) if rules else [],
        "fired_diagnoses": fired_diagnoses_from_rules(rules, detector) if rules else [],
        "ludb_diagnoses": json_ready(labels.get("diagnoses") or []),
        "ludb_by_group": _ludb_by_group(labels),
        # STA-380: which baseline rule each J-point ST value used, over every
        # lead. None when the row has no evaluated ST (error, not evaluable).
        "st_baseline_ref_counts": (
            None if st_baseline_ref_counts is None else {str(k): int(v) for k, v in st_baseline_ref_counts.items()}
        ),
    }


def _st_baseline_ref_counts(metrics: Any) -> dict[str, int] | None:
    """Count baseline refs over every lead's J-point ST values. None without metrics."""
    if not isinstance(metrics, dict):
        return None
    counts: dict[str, int] = {}
    for payload in metrics.values():
        for ref in (payload or {}).get("baseline_refs") or []:
            counts[str(ref)] = counts.get(str(ref), 0) + 1
    return counts


def _read_ludb_labels(record_id: str) -> dict[str, Any]:
    """Labels from the dataset layout, then the uploaded layout. Never the legacy reader."""
    path = _ludb_record_dir(record_id) / "label.json"
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {"diagnoses": []}
    return loaded if isinstance(loaded, dict) else {"diagnoses": []}


def run_one(
    record_id: str,
    condition: Condition,
    *,
    detector: AnomalyDetector,
    graph_run_path: Path,
    delineator,
    restrict_to_annotated: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    from symptom_detection.evaluate_recording import evaluate_recording, signal_from_arrays
    annotated_span: tuple[int, int] | None = None
    labels: dict[str, Any] | None = None
    try:
        folder = _ludb_record_dir(record_id)
        npy_path = folder / "signal.npy"
        label_path = folder / "label.json"
        if not npy_path.is_file() or not label_path.is_file():
            raise FileNotFoundError(f"Missing LUDB record {record_id} in {folder}")
        signal = np.load(npy_path, allow_pickle=False)
        loaded = json.loads(label_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"LUDB label for {record_id} is not a JSON object")
        labels = loaded
        meta = {"fs": int(labels["fs"]), "channels": list(labels["channels"])}
        annotated_span = annotated_stretch_from_label(labels)
        signal_id = f"dataset:ludb/{record_id}"
        payload = signal_from_arrays(
            signal,
            int(meta["fs"]),
            list(meta["channels"]),
            metadata={
                "dataset": "ludb",
                "record_id": str(record_id),
                "signal_id": signal_id,
                "window_start_sample": 0,
                "source_path": str(npy_path),
            },
        )
        keep_range = annotated_span if restrict_to_annotated else None
        out = evaluate_recording(
            payload,
            detector=detector,
            delineator=delineator,
            include_trace=True,
            subject=None,
            keep_sample_range=keep_range,
            requested_metrics=[(str(lead), "st_deviation_j_point") for lead in meta["channels"]],
        )
        rules = out.get("rules")
        n_beats = len(out.get("beats") or [])
        elapsed = time.perf_counter() - started
        return build_result_row(
            record_id=record_id,
            condition=condition,
            graph_run_path=graph_run_path,
            labels=labels,
            rules=rules if isinstance(rules, dict) else None,
            n_beats=n_beats,
            elapsed_s=elapsed,
            error=None,
            detector=detector,
            restrict_to_annotated=restrict_to_annotated,
            annotated_span=annotated_span,
            st_baseline_ref_counts=_st_baseline_ref_counts(out.get("metrics")),
        )
    except FileNotFoundError:
        if labels is None:
            raise
        exc = sys.exc_info()[1]
    except Exception as caught:
        exc = caught
    elapsed = time.perf_counter() - started
    kept = labels if isinstance(labels, dict) else _read_ludb_labels(record_id)
    if annotated_span is None:
        annotated_span = annotated_stretch_from_label(kept)
    assert exc is not None
    return build_result_row(
        record_id=record_id,
        condition=condition,
        graph_run_path=graph_run_path,
        labels=kept,
        rules=None,
        n_beats=None,
        elapsed_s=elapsed,
        error=f"{type(exc).__name__}: {exc}",
        detector=detector,
        restrict_to_annotated=restrict_to_annotated,
        annotated_span=annotated_span,
    )


def output_dir_for(run_id: str, output_root: Path | None = None) -> Path:
    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    return root / str(run_id)


def write_config(path: Path, config: dict[str, Any]) -> None:
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_summary(path: Path, rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append(f"delineation experiments  run_id={config.get('run_id')}")
    lines.append(f"graph: {config.get('graph_run_path')}")
    lines.append(f"records: {len(config.get('record_ids') or [])}")
    lines.append(f"restrict_to_annotated: {config.get('restrict_to_annotated')}")
    lines.append(f"conditions: {', '.join(c['name'] for c in config.get('conditions') or [])}")
    lines.append("")
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[str(row.get("condition"))].append(row)
    for name in [c["name"] for c in config.get("conditions") or []] or sorted(by_condition):
        group = by_condition.get(name) or []
        times = [float(item.get("elapsed_s") or 0.0) for item in group]
        errors = [item for item in group if item.get("error")]
        fired_counts: dict[str, int] = defaultdict(int)
        for item in group:
            for dx in item.get("resulting_diagnoses") or []:
                fired_counts[str(dx)] += 1
        mean_t = sum(times) / len(times) if times else 0.0
        beat_counts = [int(item["n_beats"]) for item in group if item.get("n_beats") is not None]
        mean_beats = sum(beat_counts) / len(beat_counts) if beat_counts else 0.0
        lines.append(
            f"{name}: n={len(group)}  mean_s={mean_t:.3f}  mean_beats={mean_beats:.2f}  "
            f"errors={len(errors)}  distinct_fired={len(fired_counts)}"
        )
        if errors:
            for item in errors[:8]:
                lines.append(f"  error {item.get('record_id')}: {item.get('error')}")
        top = sorted(fired_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        for dx, count in top:
            lines.append(f"  {dx}: {count}")
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _run_experiment(
    *,
    run_id: str,
    graph_run: Path | str = DEFAULT_GRAPH_RUN,
    record_ids: Sequence[str] | None = None,
    conditions: Sequence[Condition] | None = None,
    output_root: Path | None = None,
    overwrite: bool = False,
    restrict_to_annotated: bool = DEFAULT_RESTRICT_TO_ANNOTATED,
    mapping_csv: Path | str | None = None,
) -> Path:
    graph_path = graphml_path(graph_run)
    records = [str(item) for item in (record_ids if record_ids is not None else default_record_ids())]
    conds = list(conditions) if conditions is not None else _expand_conditions()
    out_dir = output_dir_for(run_id, output_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    if results_path.is_file() and not overwrite:
        raise FileExistsError(f"{results_path} already exists (pass overwrite=True)")

    config = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "graph_run_path": str(graph_path.parent if graph_path.name == "Graph.graphml" else graph_path),
        "graphml": str(graph_path),
        "record_ids": records,
        "conditions": [c.as_dict() for c in conds],
        "restrict_to_annotated": bool(restrict_to_annotated),
        "available_strategies": list_available_strategy_names(),
        "notes": "Raw math-engine outputs. No label matching. No reasoning agent.",
    }
    write_config(out_dir / "config.json", config)

    detector = AnomalyDetector.from_graphml(graph_path)
    seed_mapping_from_graph(mapping_csv or DEFAULT_MAPPING_CSV, detector.graph)
    rows: list[dict[str, Any]] = []
    with results_path.open("w", encoding="utf-8") as handle:
        for condition in conds:
            delineator = _instantiate_delineator(condition)
            for record_id in records:
                row = run_one(
                    record_id,
                    condition,
                    detector=detector,
                    graph_run_path=graph_path.parent,
                    delineator=delineator,
                    restrict_to_annotated=bool(restrict_to_annotated),
                )
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                rows.append(row)
    write_summary(out_dir / "summary.txt", rows, config)
    return out_dir


def load_results(run_dir: Path | str) -> list[dict[str, Any]]:
    path = Path(run_dir)
    jsonl = path / "results.jsonl" if path.is_dir() else path
    rows: list[dict[str, Any]] = []
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def dump_distinct_labels(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    nodes: set[str] = set()
    ludb: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for dx in row.get("resulting_diagnoses") or []:
            nodes.add(str(dx))
        for item in row.get("fired_diagnoses") or []:
            if isinstance(item, dict) and item.get("name"):
                nodes.add(str(item["name"]))
        for item in row.get("ludb_diagnoses") or []:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "").strip()
            if not label:
                continue
            ludb[label].add(str(item.get("group") or ""))
    return {
        "fired_node_names": sorted(nodes),
        "ludb_labels": [
            {"label": label, "groups": sorted(groups)}
            for label, groups in sorted(ludb.items())
        ],
    }


def write_label_dump(run_dir: Path, rows: Sequence[dict[str, Any]]) -> Path:
    payload = dump_distinct_labels(rows)
    path = Path(run_dir) / "distinct_labels.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_mapping_csv(path: Path | str) -> list[dict[str, str]]:
    mapping_path = Path(path)
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Mapping CSV not found: {mapping_path}")
    with mapping_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, str]] = []
        for raw in reader:
            node_name = str(raw.get("node_name") or "").strip()
            ludb_label = str(raw.get("ludb_label") or "").strip()
            if not node_name or not ludb_label:
                continue
            rows.append(
                {
                    "node_name": node_name,
                    "ludb_label": ludb_label,
                    "ludb_group": str(raw.get("ludb_group") or "").strip(),
                    "notes": str(raw.get("notes") or "").strip(),
                    "checked": str(raw.get("checked") or "").strip(),
                }
            )
    return rows


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return num / den


def _f1(sens: float | None, ppv: float | None) -> float | None:
    if sens is None or ppv is None:
        return None
    if sens + ppv == 0:
        return None
    return 2.0 * sens * ppv / (sens + ppv)


def score_results(
    rows: Sequence[dict[str, Any]],
    mapping: Sequence[dict[str, str]],
) -> dict[str, Any]:
    """Multi-label scores per condition. Only LUDB labels some mapped node can produce."""
    checked_rows = [row for row in mapping if mapping_row_checked(row)]
    node_to_labels: dict[str, set[str]] = defaultdict(set)
    label_to_nodes: dict[str, set[str]] = defaultdict(set)
    label_groups: dict[str, set[str]] = defaultdict(set)
    for row in checked_rows:
        node_to_labels[row["node_name"]].add(row["ludb_label"])
        label_to_nodes[row["ludb_label"]].add(row["node_name"])
        if row.get("ludb_group"):
            label_groups[row["ludb_label"]].add(row["ludb_group"])
    covered_labels = sorted(label_to_nodes)

    observed_labels: set[str] = set()
    for row in rows:
        for item in row.get("ludb_diagnoses") or []:
            if isinstance(item, dict) and item.get("label"):
                observed_labels.add(str(item["label"]))
    uncovered = sorted(observed_labels - set(covered_labels))

    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[str(row.get("condition") or row.get("delineator") or "")].append(row)

    conditions_out: list[dict[str, Any]] = []
    for condition_name, group in by_condition.items():
        per_label: list[dict[str, Any]] = []
        f1_values: list[float] = []
        for label in covered_labels:
            tp = fp = fn = tn = 0
            mapped_nodes = label_to_nodes[label]
            for row in group:
                gt_labels = {
                    str(item.get("label"))
                    for item in (row.get("ludb_diagnoses") or [])
                    if isinstance(item, dict) and item.get("label")
                }
                fired = {str(name) for name in (row.get("resulting_diagnoses") or [])}
                y_true = label in gt_labels
                y_pred = bool(fired & mapped_nodes)
                if y_true and y_pred:
                    tp += 1
                elif y_pred and not y_true:
                    fp += 1
                elif y_true and not y_pred:
                    fn += 1
                else:
                    tn += 1
            sens = _safe_div(tp, tp + fn)
            ppv = _safe_div(tp, tp + fp)
            f1 = _f1(sens, ppv)
            if f1 is not None:
                f1_values.append(f1)
            per_label.append(
                {
                    "ludb_label": label,
                    "ludb_group": sorted(label_groups.get(label) or []),
                    "mapped_nodes": sorted(mapped_nodes),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "sensitivity": sens,
                    "ppv": ppv,
                    "f1": f1,
                    "support": tp + fn,
                }
            )
        macro_f1 = sum(f1_values) / len(f1_values) if f1_values else None
        conditions_out.append(
            {
                "condition": condition_name,
                "n_records": len(group),
                "n_errors": sum(1 for row in group if row.get("error")),
                "n_scored_labels": len(covered_labels),
                "n_labels_with_f1": len(f1_values),
                "macro_f1": macro_f1,
                "per_label": per_label,
            }
        )
    conditions_out.sort(key=lambda item: item["condition"])
    return {
        "n_mapping_rows": len(checked_rows),
        "n_mapping_rows_unchecked": len(mapping) - len(checked_rows),
        "scored_labels": covered_labels,
        "uncovered_labels": uncovered,
        "conditions": conditions_out,
    }


def score_run(
    run_dir: Path | str,
    mapping_csv: Path | str | None = None,
    *,
    write: bool = True,
) -> dict[str, Any]:
    directory = Path(run_dir)
    if directory.is_file():
        directory = directory.parent
    rows = load_results(directory)
    mapping_path = Path(mapping_csv) if mapping_csv is not None else DEFAULT_MAPPING_CSV
    mapping = load_mapping_csv(mapping_path)
    scores = score_results(rows, mapping)
    scores["run_dir"] = str(directory)
    scores["mapping_csv"] = str(mapping_path)
    if write:
        (directory / "scores.json").write_text(
            json.dumps(scores, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return scores


def _load_mapping_rows_raw(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, str]] = []
        for raw in reader:
            rows.append(
                {
                    "node_name": str(raw.get("node_name") or "").strip(),
                    "ludb_label": str(raw.get("ludb_label") or "").strip(),
                    "ludb_group": str(raw.get("ludb_group") or "").strip(),
                    "notes": str(raw.get("notes") or "").strip(),
                    "checked": str(raw.get("checked") or "").strip(),
                }
            )
    return rows


def seed_mapping_from_graph(path: Path | str, graph: Any) -> Path:
    """Ensure every Diagnosis node has a CSV row; keep existing filled mappings."""
    mapping_path = Path(path)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_mapping_rows_raw(mapping_path)
    present_nodes = {row["node_name"] for row in existing if row.get("node_name")}
    merged = list(existing)
    for name in diagnosis_node_names(graph):
        if name in present_nodes:
            continue
        merged.append(
            {
                "node_name": name,
                "ludb_label": "",
                "ludb_group": "",
                "notes": "",
                "checked": "0",
            }
        )
    merged.sort(key=lambda row: (row.get("node_name") or "", row.get("ludb_label") or ""))
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MAPPING_FIELDS))
        writer.writeheader()
        writer.writerows(merged)
    return mapping_path


def ensure_mapping_template(
    path: Path | str = DEFAULT_MAPPING_CSV,
    graph_run: Path | str | None = None,
) -> Path:
    mapping_path = Path(path)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    graph_source = graph_run if graph_run is not None else DEFAULT_GRAPH_RUN
    try:
        graph = load_graphml(graphml_path(graph_source))
    except FileNotFoundError:
        if mapping_path.is_file() and mapping_path.stat().st_size > 0:
            return mapping_path
        with mapping_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(MAPPING_FIELDS))
            writer.writeheader()
        return mapping_path
    return seed_mapping_from_graph(mapping_path, graph)


def _parse_csv_list(raw: str | None) -> list[str] | None:
    if raw is None or str(raw).strip() == "":
        return None
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Delineation-swap math-engine experiments on LUDB")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser(
        "run",
        help="Retired. The offset and Prominence loop is not a scientific arm; this command refuses.",
    )
    run.add_argument("--run-id", default="", help=argparse.SUPPRESS)

    score = sub.add_parser("score", help="Rescore a saved run from mapping CSV (no re-run)")
    score.add_argument("--run-id", required=True)
    score.add_argument("--output-root", default=None)
    score.add_argument("--mapping", default=str(DEFAULT_MAPPING_CSV))

    dump = sub.add_parser("dump-labels", help="Write distinct fired node names and LUDB labels")
    dump.add_argument("--run-id", required=True)
    dump.add_argument("--output-root", default=None)
    return parser


def _run_dir_from_args(args: argparse.Namespace) -> Path:
    root = Path(args.output_root) if getattr(args, "output_root", None) else DEFAULT_OUTPUT_ROOT
    return root / args.run_id


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "run":
        print(
            "The offset and Prominence loop is retired. This command refuses.",
            file=sys.stderr,
        )
        return 2
    if args.cmd == "score":
        scores = score_run(_run_dir_from_args(args), args.mapping)
        print(json.dumps({k: scores[k] for k in ("n_mapping_rows", "scored_labels", "uncovered_labels")}, indent=2))
        for cond in scores["conditions"]:
            print(f"{cond['condition']}: macro_f1={cond['macro_f1']}")
        return 0
    if args.cmd == "dump-labels":
        directory = _run_dir_from_args(args)
        path = write_label_dump(directory, load_results(directory))
        print(path)
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
