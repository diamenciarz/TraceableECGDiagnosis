"""Companion-JSON helpers that stay in the app: recording metadata, windowing, reasoning view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ecgpipeline.signal_labels import empty_labels


def load_companion_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Signal JSON '{path.name}' must be an object")
    return raw


def recording_from_mapping(data: dict[str, Any], source_name: str) -> tuple[int, list[str]]:
    if "fs" not in data:
        raise ValueError(f"Signal metadata '{source_name}' is missing 'fs'")
    if "channels" not in data:
        raise ValueError(f"Signal metadata '{source_name}' is missing 'channels'")
    try:
        sampling_rate = int(data["fs"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Signal metadata '{source_name}' has invalid 'fs': {data['fs']!r}") from exc
    if sampling_rate <= 0:
        raise ValueError(f"Signal metadata '{source_name}' has non-positive 'fs': {sampling_rate}")
    raw_channels = data["channels"]
    if not isinstance(raw_channels, (list, tuple)) or not raw_channels:
        raise ValueError(f"Signal metadata '{source_name}' has invalid 'channels': {raw_channels!r}")
    channel_names = [str(name) for name in raw_channels]
    if any(not name for name in channel_names):
        raise ValueError(f"Signal metadata '{source_name}' contains empty channel names")
    return sampling_rate, channel_names


def labels_for_reasoning(labels: dict[str, Any] | None) -> dict[str, Any]:
    """label.json keys a reasoning run may see: fs, n_samples, and channels."""
    from kb.qualifier_context import reasoning_label_fields

    return reasoning_label_fields(labels)


def shift_labels_to_window(
    labels: dict[str, Any] | None,
    window_start: int,
    window_end: int,
) -> dict[str, Any]:
    source = labels if isinstance(labels, dict) else empty_labels()
    start = int(window_start)
    end = int(window_end)
    length = max(0, end - start)
    shifted = empty_labels()
    shifted["dataset"] = source.get("dataset")
    shifted["record_id"] = source.get("record_id")
    shifted["documents"] = list(source.get("documents") or [])
    shifted["ground_truth"] = dict(source.get("ground_truth") or {})
    shifted["diagnoses"] = list(source.get("diagnoses") or [])
    shifted["delineation"] = _shift_delineation(source.get("delineation") or {}, start, length)
    shifted["regions"] = _shift_regions(source.get("regions") or [], start, end)
    shifted["events"] = _shift_events(source.get("events") or [], start, end)
    shifted["territories"] = _shift_territories(source.get("territories") or [], start, end)
    return shifted


def _shift_delineation(
    delineation: dict[str, dict[str, list[int]]],
    start: int,
    length: int,
) -> dict[str, dict[str, list[int]]]:
    shifted: dict[str, dict[str, list[int]]] = {}
    for lead, features in delineation.items():
        lead_out: dict[str, list[int]] = {}
        for feature, samples in features.items():
            local = [sample - start for sample in samples if 0 <= sample - start < length]
            if local:
                lead_out[feature] = local
        if lead_out:
            shifted[lead] = lead_out
    return shifted


def _shift_regions(regions: list[dict[str, Any]], start: int, end: int) -> list[dict[str, Any]]:
    shifted: list[dict[str, Any]] = []
    for region in regions:
        region_start = max(int(region["start_sample"]), start)
        region_end = min(int(region["end_sample"]), end)
        if region_end <= region_start:
            continue
        item = dict(region)
        item["start_sample"] = region_start - start
        item["end_sample"] = region_end - start
        shifted.append(item)
    return shifted


def _shift_events(events: list[dict[str, Any]], start: int, end: int) -> list[dict[str, Any]]:
    shifted: list[dict[str, Any]] = []
    for event in events:
        sample = int(event["sample"])
        if start <= sample < end:
            item = dict(event)
            item["sample"] = sample - start
            shifted.append(item)
    return shifted


def _shift_territories(territories: list[dict[str, Any]], start: int, end: int) -> list[dict[str, Any]]:
    shifted: list[dict[str, Any]] = []
    for territory in territories:
        item = dict(territory)
        item["leads"] = list(territory.get("leads") or [])
        t_start = territory.get("start_sample")
        t_end = territory.get("end_sample")
        if t_start is None and t_end is None:
            shifted.append(item)
            continue
        region_start = max(int(t_start) if t_start is not None else start, start)
        region_end = min(int(t_end) if t_end is not None else end, end)
        if region_end <= region_start:
            continue
        item["start_sample"] = region_start - start
        item["end_sample"] = region_end - start
        shifted.append(item)
    return shifted
