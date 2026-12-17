"""Compare dataset label diagnoses against the diagnoses a KB graph can conclude.

A label of a mapped dataset (PTB-XL, LUDB, STAFF III) is covered only through the
KB's label map, by its exact ``(dataset, group, label)``. It is covered strictly
when an ``exact`` entry names a KB diagnosis and leniently when any entry does.
A KB with no map for its graph covers none of them: the report says so. A label
of any other dataset (a user's own case) names KB diagnoses directly.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from evaluation.datasets import DatasetStore
from evaluation.ground_truth import load_ground_truth
from evaluation.label_map import EXACT
from evaluation.scoring import ExpectedLabel, SubtypeIndex, diagnoses_from_truth


def label_coverage(
    kb_diagnoses: Iterable[str],
    dataset_counts: Mapping[str, Mapping[ExpectedLabel, int]],
    index: SubtypeIndex,
) -> list[dict[str, Any]]:
    """One row per dataset label: its records and whether the KB covers it.

    ``dataset_counts`` is keyed by the dataset name the user picked, then by the
    label with the dataset and group of its own ``label.json``. Labels of a mapped
    dataset are skipped when the KB has no usable map; the report names that.
    """
    kb = {str(name).strip() for name in kb_diagnoses if str(name).strip()}
    rows: list[dict[str, Any]] = []
    for dataset, counts in dataset_counts.items():
        name = str(dataset or "").strip()
        if not name:
            continue
        for item, raw_count in counts.items():
            label = str(item.label or "").strip()
            try:
                count = int(raw_count)
            except (TypeError, ValueError):
                continue
            if not label or count <= 0:
                continue
            if index.needs_label_map(item.dataset):
                if index.label_map is None:
                    continue
                targets = [(node, relation) for node, relation in index.label_targets(item) if node in kb]
                strict = any(relation == EXACT for _node, relation in targets)
                lenient = bool(targets)
            else:
                strict = lenient = label in kb
            rows.append({
                "dataset": name,
                "group": str(item.group or ""),
                "diagnosis": label,
                "record_count": count,
                "covered_strict": strict,
                "covered_lenient": lenient,
            })
    rows.sort(key=lambda row: (str(row["dataset"]), str(row["group"]), str(row["diagnosis"])))
    return rows


def dataset_label_counts(store: DatasetStore, name: str) -> dict[ExpectedLabel, int]:
    """Count records per positive label (with its group and dataset) in one dataset. Read-only."""
    counts: dict[ExpectedLabel, int] = {}
    try:
        rows = store.records_rows(name)
    except FileNotFoundError:
        return counts
    for row in rows:
        record_id = str(row.get("record_id") or "").strip()
        if not record_id:
            continue
        try:
            truth = load_ground_truth(store.record_dir(name, record_id))
        except Exception:
            continue
        expected, _blocked = diagnoses_from_truth(truth)
        for item in expected:
            counts[item] = counts.get(item, 0) + 1
    return counts


def coverage_report(
    graph: Any,
    store: DatasetStore,
    datasets: Sequence[str],
    index: SubtypeIndex,
) -> dict[str, Any]:
    """Coverage of the datasets picked at setup by one setup KB.

    ``index`` is the KB's scoring index, so coverage and scoring read the same
    label map. ``uncovered`` lists labels the KB covers neither strictly nor
    leniently; ``covered`` the others, each with ``covered_strict`` and
    ``covered_lenient``. When a picked dataset needs a label map and the KB has
    none, ``unavailable`` says why and that dataset's labels are not listed.

    Uses only ``datasets``; does not list the store or read the app's active KB.
    Does not write dataset files.
    """
    from evaluation.delineation_experiments import diagnosis_node_names

    kb = diagnosis_node_names(graph)
    counts = {
        str(name).strip(): dataset_label_counts(store, str(name).strip())
        for name in datasets
        if str(name).strip()
    }
    rows = label_coverage(kb, counts, index)
    needs_map = any(index.needs_label_map(item.dataset) for found in counts.values() for item in found)
    report: dict[str, Any] = {
        "uncovered": [row for row in rows if not row["covered_lenient"]],
        "covered": [row for row in rows if row["covered_lenient"]],
        "label_map": {
            "status": index.label_map_status,
            "digest": index.label_map.digest if index.label_map is not None else "",
        },
    }
    if needs_map and index.label_map is None:
        report["unavailable"] = index.label_map_status
    return report
