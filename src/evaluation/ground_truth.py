"""Frozen dataset ground truth. Only ``load_ground_truth`` may construct it."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ecgpipeline.paths import UPLOADED_LABEL_FILENAME
from ecgpipeline.signal_labels import validate_signal_labels

_TOKEN = object()


@dataclass(frozen=True)
class GroundTruth:
    dataset: str | None
    record_id: str | None
    documents: tuple[dict[str, Any], ...]
    diagnoses: tuple[dict[str, Any], ...]
    delineation: Mapping[str, Mapping[str, list[int]]]
    regions: tuple[dict[str, Any], ...]
    events: tuple[dict[str, Any], ...]
    territories: tuple[dict[str, Any], ...]
    scalars: Mapping[str, Any]
    _token: object = field(default=None, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        if self._token is not _TOKEN:
            raise TypeError("GroundTruth can only be created by load_ground_truth")

    def as_canonical(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "record_id": self.record_id,
            "documents": [dict(item) for item in self.documents],
            "diagnoses": [dict(item) for item in self.diagnoses],
            "delineation": {
                lead: {feature: list(samples) for feature, samples in features.items()}
                for lead, features in self.delineation.items()
            },
            "regions": [dict(item) for item in self.regions],
            "events": [dict(item) for item in self.events],
            "territories": [dict(item) for item in self.territories],
            "ground_truth": dict(self.scalars),
        }


class LabelLoadError(ValueError):
    """``label.json`` is missing, is not JSON, or its top level is not an object."""


class ExpertFiducialsError(LabelLoadError):
    """The expert fiducials of a record could not be loaded."""


def load_label(record_dir: str | Path) -> dict[str, Any]:
    """Read ``label.json`` from ``record_dir`` once and return the parsed object.

    The one reader: the score fingerprint, the scores and the expert fiducial
    key all start from these bytes, so no step reads a different file state.
    """
    path = Path(record_dir) / UPLOADED_LABEL_FILENAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LabelLoadError(f"{path.name} is missing") from exc
    except (OSError, ValueError) as exc:
        raise LabelLoadError(f"{path.name} could not be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise LabelLoadError(f"{path.name} must be a JSON object")
    return raw


def expert_fiducials(record_dir: str | Path) -> tuple[dict[str, Any], str]:
    """``(block, hash)`` of the expert ``delineation`` block under ``record_dir``.

    A missing or empty block is ``{}`` with its stable hash. Only an unreadable
    ``label.json`` raises ``ExpertFiducialsError``.
    """
    from ecgpipeline.content_hash import expert_delineation_block, ground_truth_delineation_hash

    try:
        raw = load_label(record_dir)
    except LabelLoadError as exc:
        raise ExpertFiducialsError(str(exc)) from exc
    block = expert_delineation_block(raw)
    return block, ground_truth_delineation_hash(block)


def load_ground_truth(record_dir: str | Path) -> GroundTruth:
    """Read ``label.json`` from ``record_dir`` and return frozen ground truth."""
    directory = Path(record_dir)
    path = directory / UPLOADED_LABEL_FILENAME
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return ground_truth_from_label(raw)


def ground_truth_from_label(raw: Mapping[str, Any]) -> GroundTruth:
    """Frozen ground truth from an already parsed ``label.json`` object."""
    channels = [str(name) for name in (raw.get("channels") or [])]
    n_samples = _as_n_samples(raw.get("n_samples"))
    labels, _errors, _warnings = validate_signal_labels(raw, channels, n_samples)
    return _from_parsed(labels)


def _from_parsed(labels: dict[str, Any]) -> GroundTruth:
    return GroundTruth(
        dataset=labels.get("dataset"),
        record_id=labels.get("record_id"),
        documents=tuple(dict(item) for item in labels.get("documents") or []),
        diagnoses=tuple(dict(item) for item in labels.get("diagnoses") or []),
        delineation={
            str(lead): {str(feature): list(samples) for feature, samples in features.items()}
            for lead, features in (labels.get("delineation") or {}).items()
        },
        regions=tuple(dict(item) for item in labels.get("regions") or []),
        events=tuple(dict(item) for item in labels.get("events") or []),
        territories=tuple(dict(item) for item in labels.get("territories") or []),
        scalars=dict(labels.get("ground_truth") or {}),
        _token=_TOKEN,
    )


def _as_n_samples(value: object) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
