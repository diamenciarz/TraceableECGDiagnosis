"""Case B signal-check inputs built from the committed real files (no hand-built window).

* ``tests/fixtures/caseB_rerun/state/case.v000167.json``: the real case store of the STA-457 rerun.
* ``tests/fixtures/caseB_rerun/delineation_stage.json``: the real delineation stage the run consumed.
* ``data/datasets/demo/records/077c-t243/signal.npy``: the real recording.
* ``tests/fixtures/caseB/real/kb160701_Graph.graphml``: the case B KB.

``real_window`` cleans the recording with ``clean_channels`` and cuts slots from the real delineation
stage, exactly as ``rerun._load_rerun_window_from_disk`` does, then binds it with ``bind_rerun_window``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from reasoning.rerun import RerunWindow, SlotWindow, bind_rerun_window
from reasoning.run_state import CASE_STORE, ReasoningRunState
from symptom_detection.analysis_window import padded_range, slot_bounds
from symptom_detection.delineation_selection import cache_from_selection
from symptom_detection.signal_eval import clean_channels, get_delineator, overlapped_slot_bounds, slice_channels

ROOT = Path(__file__).resolve().parents[2]
RERUN = ROOT / "tests" / "fixtures" / "caseB_rerun"
RECORD = ROOT / "data" / "datasets" / "demo" / "records" / "077c-t243"
SIGNAL_ID = "dataset:demo/077c-t243"
PEAKS = [370, 1050, 1202, 2102, 2962, 3890, 4800, 5699, 6582, 7512, 8419]
SPURIOUS_PEAK = 1050


def real_case() -> dict[str, Any]:
    return json.loads((RERUN / "state" / "case.v000167.json").read_text(encoding="utf-8"))


def real_artifact() -> dict[str, Any]:
    """The delineation artifact the real run consumed, with the stage digest the seed recorded."""
    stage = json.loads((RERUN / "delineation_stage.json").read_text(encoding="utf-8"))
    artifact = dict(stage["output"])
    artifact["digest"] = stage["digest"]
    return artifact


def real_channels() -> tuple[dict[str, np.ndarray], list[str], int]:
    label = json.loads((RECORD / "label.json").read_text(encoding="utf-8"))
    matrix = np.load(RECORD / "signal.npy")
    leads = [str(item) for item in label["channels"]]
    return {lead: np.asarray(matrix[index], dtype=float) for index, lead in enumerate(leads)}, leads, int(label["fs"])


def real_window(*, perturb: dict[str, float] | None = None) -> RerunWindow:
    """Clean channels plus the real delineation stage, cut into slots like the production loader.

    ``perturb`` adds a constant (mV) to named cleaned leads, for the one-lead cross-lead mutant.
    """

    from tests.helpers.caseB_real import load_graph

    channels, leads, fs = real_channels()
    n_samples = len(next(iter(channels.values())))
    delineator, _strategy = get_delineator(None)
    cache = cache_from_selection(real_artifact())
    slot_indexes, union_start, _union_end = overlapped_slot_bounds(0, n_samples, n_samples, fs)
    slots: list[SlotWindow] = []
    for slot_index in slot_indexes:
        start, end = slot_bounds(slot_index, n_samples, fs)
        measure_start, measure_end = padded_range(start, end, n_samples, fs)
        cleaned = clean_channels(delineator, slice_channels(channels, measure_start, measure_end), fs)
        cleaned = {lead: np.array(values, dtype=float) for lead, values in cleaned.items()}
        for lead, delta in (perturb or {}).items():
            cleaned[lead] = cleaned[lead] + float(delta)
        slots.append(
            SlotWindow(
                slot_index=int(slot_index),
                start=int(start),
                end=int(end),
                measure_start=int(measure_start),
                measure_end=int(measure_end),
                owned_beats=list(cache.select_owned_beats(start, end, measure_start, measure_end)),
                cleaned=cleaned,
                r_peaks_abs=[int(peak) for peak in cache.owned_r_peaks(start, end)],
            )
        )
    return RerunWindow(
        graph=load_graph(),
        fs=fs,
        n_samples=n_samples,
        lead_names=leads,
        slots=slots,
        signal_id=SIGNAL_ID,
        slot_range="all",
        union_start=int(union_start),
        window_start_s=0.0,
        window_end_s=float(n_samples) / float(fs),
        delineation_status="ok",
    )


def seed_real_state(run_dir: Path, *, case: dict[str, Any] | None = None, bind: bool = True) -> ReasoningRunState:
    """A run state whose case store is the real case B case; the real window is bound to the run."""
    state = ReasoningRunState(Path(run_dir))
    with state.write("seed_real_case") as tx:
        tx.replace(CASE_STORE, copy.deepcopy(case if case is not None else real_case()))
    if bind:
        bind_rerun_window(state.run_dir, real_window())
    return state
