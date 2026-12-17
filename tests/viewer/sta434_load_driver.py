"""STA-434 load driver: run by the load test in a process without the guard.

2 x cpu_count pure-Python busy processes, then 8 workers each running the real
pinned OpenECG session 20 times on a fixed 5000-sample pulse signal. Workers
call the helper (spawned children start fresh). Prints one JSON line.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

WORKERS = 8
BUSY_DEADLINE_S = 900.0  # hard stop for a busy loop whose parent never told it to stop
RUNS = 20


def pulse_signal():
    import numpy as np

    signal = np.zeros(5000, dtype=np.float32)
    for start in range(250, 5000, 500):
        signal[start : start + 10] = 1.0
    return signal


def busy(stop, deadline: float) -> None:
    """Spin until told to stop, until the parent is gone, or until the hard deadline."""
    parent = mp.parent_process()
    count = 0
    while True:
        for _ in range(20000):
            count = (count * 31 + 7) % 1000003
        if stop.is_set() or time.monotonic() > deadline:
            return
        if parent is not None and not parent.is_alive():
            return


def report_busy_pids(procs) -> None:
    """Optional: STA434_PIDS_FILE gets the busy pids (the cleanup test checks them)."""
    target = os.environ.get("STA434_PIDS_FILE")
    if target:
        from ecgpipeline.atomic_io import write_text_atomic

        write_text_atomic(Path(target), json.dumps([p.pid for p in procs]))


def worker(_index: int) -> list[str]:
    import numpy as np

    from delineation.delineation_models.OpenEcg import load_openecg_model
    from openecg.deploy import rank_normalize

    model = load_openecg_model()
    window = np.asarray(rank_normalize(pulse_signal()), dtype=np.float32)[None, :]
    name = model._sess.get_inputs()[0].name
    hashes = []
    for _ in range(RUNS):
        outputs = model._sess.run(None, {name: window})
        digest = hashlib.sha256()
        for array in outputs:
            digest.update(np.ascontiguousarray(array).tobytes())
        hashes.append(digest.hexdigest())
    return hashes


def main() -> int:
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    deadline = time.monotonic() + BUSY_DEADLINE_S
    busy_procs = [
        ctx.Process(target=busy, args=(stop, deadline), daemon=True) for _ in range(2 * (os.cpu_count() or 1))
    ]
    try:
        for proc in busy_procs:
            proc.start()
        report_busy_pids(busy_procs)
        with ctx.Pool(WORKERS) as pool:
            results = pool.map(worker, range(WORKERS))
    finally:
        stop.set()
        for proc in busy_procs:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.terminate()
    flat = [h for chunk in results for h in chunk]
    print(json.dumps({"runs": len(flat), "distinct": sorted(set(flat))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
