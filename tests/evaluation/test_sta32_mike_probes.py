"""Mike PR 352 r1 probes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from evaluation import common as C
from evaluation import staff_eval as E


def test_filter_drops_flagged_index_row_without_committed_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mirrors the real data/evaluation/processed/staff_iii/index.csv row 089d,89:
    # listed in the index, no label under data/datasets/staff_iii/records.
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)
    proc = tmp_path / "processed" / "staff_iii"
    proc.mkdir(parents=True)
    pd.DataFrame({"record_id": ["089d", "039c"], "patient_id": [89, 39]}).to_csv(
        proc / "index.csv", index=False
    )
    kept = set(E.list_processed_records(proc, exclude_flagged=True)["record_id"])
    assert kept == {"039c"}


@pytest.mark.parametrize("pid", [10, 11, 14, 15, 16, 19, 40, 89 + 100, 100, 104, 189, 8, 9, 90])
def test_neighbour_patient_ids_are_not_flagged(pid: int) -> None:
    assert C.staff_lead_warning(pid) is None


@pytest.mark.parametrize("pid", [1, 4, 5, 6, 89, "089", "1", 89.0])
def test_flagged_patient_ids_in_any_spelling(pid) -> None:
    assert C.staff_lead_warning(pid) is not None
