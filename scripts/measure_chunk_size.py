#!/usr/bin/env python3
"""Sweep slot-aligned analysis chunk lengths on a 5 min recording.

Reports wall time per recorded second and peak RSS. No LLM, no network.

    python scripts/measure_chunk_size.py
    python scripts/measure_chunk_size.py --worker --slots 3 --seconds 300
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_SIGNAL = "dataset:staff_iii/001a"
DEFAULT_GRAPH = str(REPO / "tests" / "viewer" / "data" / "sample.graphml")
DEFAULT_SLOT_MULTIPLES = (1, 2, 3, 4, 6, 9)


def _peak_rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _worker(args: argparse.Namespace) -> int:
    import app.analysis_job  # noqa: F401  binds rule-cache helpers
    from symptom_detection.analysis_window import ANALYSIS_WINDOW_SECONDS, slot_span_samples
    from symptom_detection.delineation_cache import clear_cache
    from symptom_detection.rule_cache import clear_rule_cache
    from symptom_detection.signal_eval import (
        append_only_cache_kwargs,
        fill_delineation,
        get_delineator,
        load_signal,
        materialize_slots,
        recording_sample_count,
        resolve_signal_path,
        rule_patient,
        scripts_hash_for_graph,
    )
    from symptom_detection.analysis_window import slots_overlapping
    from symptom_detection.delineation_cache import get_cache
    from app.graph_service import validate_graph_path
    from symptom_detection.rule_cache import get_rule_cache, patient_values_key
    import numpy as np

    generated = Path(args.cache_dir)
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod
    from app import reasoning_cache as reason_mod

    delin_mod.CACHE_DIR = generated / "delineation"
    rule_mod.CACHE_DIR = generated / "rules"
    reason_mod.CACHE_DIR = generated / "reasoning"
    clear_cache()
    clear_rule_cache()

    from ecgpipeline.paths import UPLOADED_ROOT

    signal_root = REPO / "data" / "evaluation" / "processed"
    uploaded_root = UPLOADED_ROOT
    graph_root = Path(args.graph).resolve().parent
    graph_rel = Path(args.graph).name
    loaded = load_signal(args.signal_id, signal_root, uploaded_root)
    full_channels = {lead: np.asarray(values) for lead, values in loaded.signal.items()}
    n_samples = recording_sample_count(full_channels)
    fs = int(loaded.sampling_rate)
    span = slot_span_samples(fs)
    chunk_samples = max(1, int(args.slots)) * span
    limit = n_samples
    if args.seconds is not None:
        limit = min(n_samples, int(round(float(args.seconds) * fs)))
    if limit <= 0:
        raise SystemExit("nothing to measure")

    delineator, strategy = get_delineator(None)
    graph_path = validate_graph_path(graph_rel, graph_root)
    source_mtime = 0.0
    source_path = None
    try:
        _kind, source_path = resolve_signal_path(args.signal_id, signal_root, uploaded_root)
        source_mtime = float(source_path.stat().st_mtime)
    except Exception:
        source_mtime = 0.0
        source_path = None
    stamp = append_only_cache_kwargs(source_path, fs)
    cache = get_cache(
        loaded.signal_id,
        strategy,
        source_mtime=source_mtime,
        n_samples=n_samples,
        **stamp,
    )
    graph_mtime = float(graph_path.stat().st_mtime)
    owner_id, subject = rule_patient(loaded.signal_id, graph_rel, signal_root, uploaded_root, None)
    rule_entry = get_rule_cache(
        loaded.signal_id,
        graph_rel,
        graph_mtime,
        cache,
        strategy,
        scripts_hash=scripts_hash_for_graph(graph_path),
        patient_id=owner_id,
        patient_values_key=patient_values_key(subject),
        append_only=bool(stamp["append_only"]),
    )

    t0 = time.perf_counter()
    rss0 = _peak_rss_kb()
    cursor = 0
    while cursor < limit:
        end = min(limit, cursor + chunk_samples)
        fill_delineation(
            cache=cache,
            delineator=delineator,
            selected_strategy=strategy,
            loaded_signal=loaded,
            full_channels=full_channels,
            start=cursor,
            end=end,
            n_samples=n_samples,
            fs=fs,
            source_path=source_path,
            signal_id=loaded.signal_id,
            persist=False,
        )
        materialize_slots(
            slot_indexes=slots_overlapping(cursor, end, n_samples, fs),
            n_samples=n_samples,
            fs=fs,
            full_channels=full_channels,
            cache=cache,
            delineator=delineator,
            loaded_signal=loaded,
            graph_path=graph_path,
            subject=subject,
            patient_quote_lookup=None,
            rule_store=rule_entry.store,
            kb_stale=False,
        )
        cursor = end
    wall_s = time.perf_counter() - t0
    recorded_s = limit / float(fs)
    payload = {
        "signal_id": args.signal_id,
        "slots": int(args.slots),
        "chunk_seconds": int(args.slots) * ANALYSIS_WINDOW_SECONDS,
        "chunk_samples": chunk_samples,
        "fs": fs,
        "measured_samples": limit,
        "measured_seconds": recorded_s,
        "wall_s": wall_s,
        "wall_per_recorded_s": wall_s / recorded_s if recorded_s else 0.0,
        "peak_rss_kb": _peak_rss_kb(),
        "rss_delta_kb": max(0, _peak_rss_kb() - rss0),
        "strategy": strategy,
    }
    print(json.dumps(payload), flush=True)
    return 0


def _run_one(slots: int, args: argparse.Namespace, cache_dir: Path) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--signal-id",
        args.signal_id,
        "--graph",
        args.graph,
        "--slots",
        str(slots),
        "--cache-dir",
        str(cache_dir),
    ]
    if args.seconds is not None:
        cmd.extend(["--seconds", str(args.seconds)])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if not lines:
        raise SystemExit(proc.stderr or "worker printed no JSON")
    return json.loads(lines[-1])


def _pick_knee(rows: list[dict]) -> dict:
    best = min(float(row["wall_per_recorded_s"]) for row in rows)
    for row in sorted(rows, key=lambda item: float(item["chunk_seconds"])):
        if float(row["wall_per_recorded_s"]) <= best * 1.10:
            return row
    return rows[-1]


def _print_table(rows: list[dict], chosen: dict) -> None:
    header = (
        f"{'slots':>5}  {'chunk_s':>8}  {'wall_s':>8}  {'s/recorded_s':>13}  "
        f"{'peak_rss_kb':>12}  {'rss_delta_kb':>13}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        mark = " *" if row["slots"] == chosen["slots"] else "  "
        print(
            f"{row['slots']:5d}  {row['chunk_seconds']:8.1f}  {row['wall_s']:8.2f}  "
            f"{row['wall_per_recorded_s']:13.4f}  {row['peak_rss_kb']:12d}  "
            f"{row['rss_delta_kb']:13d}{mark}"
        )
    print("-" * len(header))
    print(
        f"knee: {chosen['slots']} slot(s) = {chosen['chunk_seconds']:.1f} s  "
        f"(smallest chunk within 10% of best wall/recorded_s)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help="internal: run one candidate")
    parser.add_argument("--signal-id", default=DEFAULT_SIGNAL)
    parser.add_argument("--graph", default=DEFAULT_GRAPH)
    parser.add_argument("--slots", type=int, default=1, help="slot-span multiple (worker)")
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="measure this many recorded seconds (default: whole recording)",
    )
    parser.add_argument("--cache-dir", default="")
    parser.add_argument(
        "--multiples",
        default=",".join(str(n) for n in DEFAULT_SLOT_MULTIPLES),
        help="comma-separated slot-span multiples to sweep",
    )
    args = parser.parse_args(argv)
    if args.worker:
        if not args.cache_dir:
            raise SystemExit("--cache-dir is required for --worker")
        return _worker(args)

    multiples = [int(part) for part in args.multiples.split(",") if part.strip()]
    if not multiples:
        raise SystemExit("no slot multiples to sweep")
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="chunk_size_") as tmp:
        cache_dir = Path(tmp)
        for slots in multiples:
            rows.append(_run_one(slots, args, cache_dir / f"slots_{slots}"))
    chosen = _pick_knee(rows)
    _print_table(rows, chosen)
    out = REPO / "scripts" / "measure_chunk_size_last.json"
    out.write_text(
        json.dumps({"rows": rows, "knee": chosen}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
