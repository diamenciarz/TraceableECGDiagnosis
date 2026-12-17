"""STA-272 scorer accepts GroundTruth only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evaluation.ground_truth import load_ground_truth
from evaluation.scoring import score


class Annotations:
    """Stand-in until STA-271 lands. The scorer must refuse it."""

    diagnoses = [{"label": "STEMI"}]


def test_scorer_rejects_dict_and_annotations(tmp_path: Path) -> None:
    rec = tmp_path / "rec"
    rec.mkdir()
    np.save(rec / "signal.npy", np.zeros((2, 8), dtype=np.float64))
    (rec / "label.json").write_text(
        '{"fs":100,"n_samples":8,"channels":["I","II"],"diagnoses":[{"label":"STEMI"}]}',
        encoding="utf-8",
    )
    truth = load_ground_truth(rec)
    result = {
        "diagnosis_ranking": [{"name": "STEMI", "active": True, "citations": [{"id": "R1"}]}],
        "rules": {"visualization": [{"rule_name": "R1", "satisfied": True, "resulting_diagnoses": ["STEMI"]}]},
    }
    scored = score(truth, result, mode="free")
    assert scored["verdict"] in {"pass", "fail"}
    with pytest.raises(TypeError, match="GroundTruth"):
        score({"diagnoses": [{"label": "STEMI"}]}, result)
    with pytest.raises(TypeError, match="GroundTruth"):
        score(Annotations(), result)
