---
when: Write or replace an ECG script leaf whose compute(ecg) reads the waveform.
tools:
  - write_ecg_script
---

# ECG scripts

Use a script only when the value needs samples or delineation fiducials. The math engine runs `compute(ecg)`. The reasoning agent later sees the number, not the source. `write_ecg_script` is the write: `action` `add` defines a new leaf; `action` `modify` replaces the code of an existing script leaf.

Order:

1. **Formula** (an ECG node in `propose_tree`) when the value compares ECG labels that already exist. Examples: J-point / R amplitude, an ST score, `(ST_deviation_J_point_lead_aVR > ST_deviation_J_point_lead_V1) and (ST_deviation_J_point_lead_aVR >= 1)` (a comparison of signed values between leads carries its elevation or depression term). A formula that names several leads drops per-beat indexes. A per-beat fact that needs more than one lead belongs in a script that reads `ecg.signal` and returns the delineation beat ids.
2. **Script** (`write_ecg_script`) for Q duration, QRS shape, ST concavity, PR-segment depression, terminal QRS distortion, or a rhythm class. Prefer a per-beat bool when a Rule should light the diagnosis grid. Use `recording` for one property of the whole tracing (atrial fibrillation, concave or not).
3. **Rule** when the value also needs a patient field (age, sex, blood pressure, a lab flag). The patient is not read inside `compute`.
4. **Qualifier** for what this tracing cannot contain: V4R, V7–V9, a prior ECG, a lab value, imaging. Lead V4 is not V4R.

Several nodes may later share a file; this version writes one file per label, `ecg_features/<label>.py`.

Example: {"action":"add","node_id":"v1_has_r","Name":"V1 Has R","feature_scope":"beat","code":"def compute(ecg):\n    return ecg.r_peak('V1') is not None\n","description":"R peak present in V1.","thoughts":"The section asks for an R in V1 on each beat.","findings":["worker-001/f1"]}
Example: {"action":"modify","node_id":"v1_has_r","Name":"V1 Has R","feature_scope":"beat","code":"def compute(ecg):\n    return bool(ecg.r_peak('V1'))\n","description":"R peak present in V1.","thoughts":"The section restates the same R-in-V1 check.","findings":["worker-002/f1"]}

## What compute receives

`compute(ecg)` may import **numpy** and **math** only (`import numpy`, `import numpy as np`, `from numpy import …`, numpy submodules, `import math`, `from math import …`). Any other import, `eval`/`exec`/`open`, or a dunder name such as `__class__` is rejected before the file is kept. The engine runs `compute` in a separate process with a hard timeout (10 s on the example recording, 30 s at evaluation). It is called with one object:

- `ecg.signal`: float64 array shaped `(12, n_samples)`, millivolts. Row order: V1, V2, V3, V4, V5, V6, I, II, III, aVR, aVL, aVF.
- `ecg.lead_names`: those twelve names, same row order.
- `ecg.sampling_rate`: samples per second. `ecg.n_samples`: `signal.shape[1]`.
- `ecg.beats`: detected heartbeats in time order. `beat.beat_id` is the engine id. `beat.start`, `beat.end` is the half-open sample interval `[start, end)`. `beat.fiducials[lead][name]` is a sample index. Fiducial names: `P_peaks`, `P2_peaks`, `Q_peaks`, `R_peaks`, `S_peaks`, `T_peaks`, `T2_peaks`, `P_onsets`, `P_offsets`, `R_onsets`, `R_offsets`, `T_onsets`, `T_offsets`. A missing key means that fiducial was not detected on that lead.
- `ecg.mean_rr_samples`: global mean RR in samples (NaN when unknown).
- `ecg.per_lead_mean_rr`: mean RR in samples per lead.

`feature_scope` `"beat"` returns `dict[beat_id, int | float | bool]`. Omit a beat you cannot measure. Do not pad with NaN. Return the delineation `beat.beat_id` values, not a new index.

`feature_scope` `"recording"` returns one int, float, or bool.

A beat script that needs several leads still returns those beat ids. The engine aligns them to the heartbeat grid. A rejected script, a timeout, or an exception makes that leaf unavailable with an unknown value; a Rule that names it still evaluates and Kleene logic decides whether it fires (`true or unknown` is true, `false and unknown` is false, `not unknown` is unknown). Other nodes still run. The tool reply names the line and the reason (`import of 'os' is not allowed`, `use of 'eval' is not allowed`, `attribute '__class__' is not allowed`). Revise the code and call again.

## Checks

`write_ecg_script` runs the script on the first 10 seconds of the default patient recording before saving the node. The reply is the example result (type, and the first beat values or the scalar) or the exception with the last traceback frames. A failed `add` leaves no file and no node. A failed `modify` keeps the previous file and the previous node. `thoughts` and `findings` are required.

## Examples the example check accepts

Beat script (true when lead V1 has an R peak):

```python
def compute(ecg):
    found = {}
    for beat in ecg.beats:
        lead = beat.fiducials.get("V1") or {}
        if "R_peaks" in lead:
            found[beat.beat_id] = True
    return found
```

Recording script (median heart rate from lead II R peaks, in beats per minute):

```python
def compute(ecg):
    import numpy as np
    peaks = []
    for beat in ecg.beats:
        lead = beat.fiducials.get("II") or {}
        if "R_peaks" in lead:
            peaks.append(lead["R_peaks"])
    if len(peaks) < 2:
        return 0.0
    rr = np.diff(np.asarray(peaks, dtype=float))
    return float(60.0 * ecg.sampling_rate / np.median(rr))
```
