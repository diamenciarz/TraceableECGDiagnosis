# NeuroKit Prominence Delineation Approach

## Goal
Same pipeline as `NeuroKitDelineator` in `neurokit_base.py` (see
`NEUROKIT_BASE.md`: cleaning, multi-lead R consensus, T–P heartbeat
boundaries, per-heartbeat feature records), except **all ten wave points come
from one NeuroKit2 prominence pass** (`method="prominence"`). Q and S are
included in that pass. NeuroKit’s own R-peak detector is not used for
delineation; the voted R timeline from the shared pipeline is.

The method is NeuroKit2’s implementation of Emrich, Gargano, Koka, Muma,
“Physiology-Informed ECG Delineation Based on Peak Prominence”, EUSIPCO 2024,
pp. 1402–1406, doi:10.23919/EUSIPCO63174.2024.10715353.

## High-Level Flow
1. Clean every channel with NeuroKit2 ECG filtering.
2. Detect initial R peaks independently in each lead.
3. Select preferred voting leads and keep only leads with the majority R-peak count.
4. Build a median R-peak timeline across those filtered leads.
5. For every lead, align R peaks to that median timeline (with local correction when needed).
6. For each lead, run one prominence delineation using those voted R peaks.
7. Score leads by T-offset to P-onset pairing quality.
8. Use best-scoring lead(s) to estimate heartbeat boundaries between consecutive R peaks.
9. Split signal into heartbeat intervals and map ECG features to each heartbeat record.

## How prominence places the ten points

Each beat is a segment from the previous RR midpoint to the next RR midpoint.
Local maxima and minima in that segment are weighted by SciPy
`peak_prominences`. The R sample’s weight is set to 0 so the QRS spike does
not drown the other waves.

| Point | Rule |
|---|---|
| Q | Most prominent minimum within 120 ms before R |
| S | First prominent minimum after R, still inside Q + 180 ms |
| P | Most prominent maximum within 300 ms before Q |
| T | Most prominent maximum **or** minimum at least 150 ms after S (inverted T) |
| P / QRS / T onsets and offsets | Prominence base points, with `wlen` 100 / 100 / 200 ms |

R onsets and offsets use the QRS base-point window after a short local
correction of R toward the nearest maximum.

Search windows are class attributes on `NeuroKitProminenceDelineator` and can
be overridden (milliseconds, same names as NeuroKit2).

## Difference from NeurokitDwt

| Fiducial | NeurokitDwt | NeurokitProminence |
|---|---|---|
| R peaks | `ecg_findpeaks` + multi-lead vote | same (NeuroKit R peaks not used for PQRST) |
| Q, S peaks | `method="peaks"` | `method="prominence"` |
| P, T peaks | `method="dwt"` | `method="prominence"` |
| P/R/T onsets and offsets | `method="dwt"` | `method="prominence"` |
| Heartbeat cuts | T–P midpoint across best leads | same |

One detector returns all ten points, including Q and S. There is no wavelet
transform and no resampling to 2 kHz. The vendored code is numpy and scipy
only, so it is faster than DWT and the windows are physiological parameters
rather than wavelet scales.

Everything else (cleaning, R voting, R-alignment window, empty-detection
handling, T–P boundary scoring, heartbeat construction, RR helper) is inherited
from `NeuroKitDelineator` in `neurokit_base.py`.

## Design Choices and Rationale

### 1) One prominence identity for each wave
Onset, peak, and offset of P, QRS, and T come from the same extrema and the
same base points. Mixing `peaks` with `dwt` can put a T bound on a different
deflection than `T_peak`. NeurokitDwt avoids that for P and T. Prominence
avoids it for every wave, including Q and S.

### 2) Keep the shared R pipeline
R detection, majority-count voting, median timeline, and per-lead correction
stay as in `neurokit_base.py`. Prominence is a per-lead wave detector around
those R samples. NeuroKit2’s R peaks are not substituted in.

### 3) T as max or min
T is the most prominent extremum after the ST wait, so inverted T is the same
rule as upright T.

## Practical Limitations
- Fixed windows cut a long PR (>300 ms, first-degree AV block) and a wide QRS
  (>180 ms, bundle-branch block or paced).
- Base-point `wlen` bounds can cut a very wide T.
- The detector always takes the most prominent extremum, so it can report a
  phantom P in atrial fibrillation or noise.
- NeuroKit2’s port is single-lead. The paper’s multi-lead correction is not
  included.
- Same R-alignment caveat as the shared pipeline: tolerance is ±20 samples, not ms.

A LUDB comparison of this strategy against the cardiologist fiducials is still
to be run.

## Summary
NeurokitProminence is the shared NeuroKit pipeline with P, Q, S, T and the
P/QRS/T bounds taken from one peak-prominence pass around the voted R peaks.
