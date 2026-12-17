# NeuroKit DWT Delineation Approach

Selectable NeuroKit DWT strategy. The app/demo default is OpenEcg
The only default is OpenEcg. NeurokitDwt stays selectable by name.

## Goal
Same pipeline as `NeuroKitDelineator` in `neurokit_base.py` (see
`NEUROKIT_BASE.md`): cleaning, multi-lead R consensus, T–P heartbeat
boundaries, per-heartbeat feature records. **P and T peaks come from the same
NeuroKit2 DWT pass as P/T onsets and offsets.** Q and S peaks still come from
`method="peaks"`.

`ecg_delineate(method="peaks")` and `ecg_delineate(method="dwt")` do not share
a wave identity. A DWT onset/offset can sit on an earlier deflection while a
separate peaks pass still places the apex on the real wave — including **T
on/off to the left of T peak in the same heartbeat**. This strategy keeps one
DWT wave identity for P and for T.

## High-Level Flow
1. Clean every channel with NeuroKit2 ECG filtering.
2. Detect initial R peaks independently in each lead.
3. Select preferred voting leads and keep only leads with the majority R-peak count.
4. Build a median R-peak timeline across those filtered leads.
5. For every lead, align R peaks to that median timeline (with local correction when needed).
6. Delineate Q/S peaks using NeuroKit2 peak-based delineation.
7. Delineate P/T peaks **and** P/R/T onsets and offsets using NeuroKit2 DWT-based delineation.
8. Score leads by T-offset to P-onset pairing quality.
9. Use best-scoring lead(s) to estimate heartbeat boundaries between consecutive R peaks.
10. Split the signal into heartbeat intervals and map ECG features to each heartbeat record.

## Fiducial sources

| Fiducial | NeurokitDwt |
|---|---|
| R peaks | `ecg_findpeaks` + multi-lead vote |
| Q, S peaks | `method="peaks"` |
| P, T peaks | `method="dwt"` |
| P/R/T onsets and offsets | `method="dwt"` |
| Heartbeat cuts | T–P midpoint across best leads |

Cleaning, R voting, the R-alignment window, empty-detection handling, T–P
boundary scoring, heartbeat construction, and the RR helper are inherited
from `NeuroKitDelineator` in `neurokit_base.py`.

## Design Choices and Rationale

### 1) One DWT identity for each P and T wave
DWT already returns `ECG_P_Peaks` / `ECG_T_Peaks` alongside onsets and offsets.
Using those apices means the peak is the extremum the wavelet delineator
associated with that wave, not a second detector’s guess.

### 2) Keep peak-method Q and S
QRS morphology for Q and S is still taken from NeuroKit’s peak delineator.
Only P and T need the DWT apex so the peak matches the DWT bounds.

### 3) Unchanged multi-lead R pipeline
R detection, majority-count voting, the median timeline, and per-lead
correction are the shared pipeline, including the sample-count alignment
window.

## Practical Limitations
- R-alignment tolerance is ±20 samples, not milliseconds.
- DWT can still miss or misplace a low-amplitude P or T (for example in V1).
  This strategy does not add SNR gating or cross-lead inheritance.
- Heartbeat assignment is still “fiducial closest to interval midpoint”; order
  is not re-checked after mapping into heartbeat records.

## Summary
NeurokitDwt is a selectable NeuroKit strategy. P and T onset, peak, and
offset come from one DWT pass. Q and S stay on the peak delineator.
Everything else is the shared NeuroKit pipeline in `neurokit_base.py`.
