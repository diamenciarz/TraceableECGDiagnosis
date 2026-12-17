# Shared NeuroKit delineation pipeline

`NeuroKitDelineator` in `neurokit_base.py` is **not** a selectable strategy.
OpenEcg (the app/demo default), NeurokitDwt, NeurokitProminence, and
GroundTruthLudb inherit it. Strategy discovery lists only PascalCase modules
under `delineation_models`, so this file never appears in the API or the viewer
dropdown.

## Goal
Use NeuroKit2 as the ECG engine and add multi-lead consistency rules so beat
timing and heartbeat boundaries stay stable. The result is a per-heartbeat
feature record (P, Q, R, S, T peaks and onsets/offsets) for downstream
symptom analysis.

The base owns cleaning, the R timeline, and QRS-anchored heartbeat
construction. Each selectable strategy decides where the wave fiducials come
from. NeurokitDwt and NeurokitProminence override `_get_pqst_peaks` and
`_get_p_offsets_s_offsets_q_onsets_t_offsets`. GroundTruthLudb replaces
`get_ecg_parameters` with LUDB marks. Beat cuts are not chosen from P or T.

## High-Level Flow
1. Clean every channel with NeuroKit2 ECG filtering.
2. Detect initial R peaks independently in each lead.
3. Select preferred voting leads and keep only leads with the majority R-peak count.
4. Build a median R-peak timeline across those filtered leads.
5. For every lead, align R peaks to that median timeline (with local correction when needed).
6. Delineate P/Q/R/S/T peaks and onsets/offsets. This step is strategy-specific (see `NEUROKIT_DWT.md`, `NEUROKIT_PROMINENCE.md`, `GROUND_TRUTH_LUDB.md`).
7. Build one consensus QRS anchor per beat (majority R count, then the median at that index).
8. Cut the record at the midpoint between consecutive anchors, using OpenECG's inclusive-end arithmetic.
9. Assign fiducials by index (one NeuroKit row per R). A missing P stays on that beat as an absent key.

## Design Choices and Rationale

### 1) Per-lead cleaning before any detection
Each lead is cleaned with NeuroKit2 before R detection.
Reason: R-peak detection is highly sensitive to noise and baseline drift; cleaning first improves detector stability and reduces false positives.

### 2) Multi-lead R detection, then consensus filtering
R peaks are detected lead-by-lead, then a subset of clinically preferred leads is used for voting:
- Priority order: II, V5, V4, V3, V2, I, aVF.
- The target beat count is chosen by majority vote across these leads.
- Only leads matching that target count are retained for median timing construction.

Reason: lead quality varies by patient and acquisition. Majority count voting removes outlier leads that over-detect or miss beats.

### 3) Median R timeline as a robust anchor
After filtering, the algorithm computes the median sample index of each beat position across accepted leads.
Reason: the median is robust to lead-specific jitter and occasional detection offset.

### 4) Per-lead R correction around the median timeline
For each median R location and each lead:
- If an existing R is found within a fixed tolerance window (plus/minus 20 samples, not milliseconds), the closest candidate is used.
- If no candidate exists, the local maximum in that window is used as fallback.

Reason: this enforces cross-lead temporal coherence while still allowing local rescue when one lead misses a beat.

Note: `R_SEARCH_RANGE` is 20 samples. It is not 20 ms and it is not scaled by the sampling rate. Changing the number would move corrected R peaks and would require a `beat_policy` revision. A comment-only clarification does not.

### 5) Wave fiducials are strategy-specific
The base class supplies an inherited wave pass. Selectable strategies replace it:
- **NeurokitDwt** (default): Q and S from `method="peaks"`; P and T peaks, plus P/R/T onsets and offsets, from `method="dwt"`.
- **NeurokitProminence**: all ten points from one `method="prominence"` pass.
- **GroundTruthLudb**: human LUDB P/QRS/T, with derived Q and S. No detector pass.

### 6) Explicit handling of empty detections
If a lead has too few R peaks for a NeuroKit window, the strategy writes empty arrays for the derived fiducials in that lead.
Reason: this keeps downstream data structures consistent and avoids silent shape errors.

### 7–9) QRS-anchored beats (supersedes the T–P boundary)

Sections 7–9 used to score T-offset / P-onset pairs and cut at the median T–P midpoint, and they said boundaries were not R–R midpoints. That rule merged neighbouring beats whenever an interval had no P wave (atrial fibrillation and flutter). STA-364 retires it.

The beat count is now the consensus QRS count. It does not depend on whether a P wave was found. Cuts sit at the midpoint between consecutive anchors:

- `cuts = int(round((anchors[i] + anchors[i+1]) / 2.0))` (Python 3 banker's `round`)
- starts are `[0] + cuts`
- ends are `cuts + [signal_length - 1]`

That end is inclusive, the same pair OpenECG already stored. `BeatBoundary` is documented as half-open; the stored end is not rewritten, so OpenECG beats stay the same on this field. The span is only a nominal partition. A T offset past the cut stays on the beat it was aligned to.

This is a segmentation convention. It is not a claim that the midpoint is the clinical end of the beat.

No R peak on any lead stamps `delineation_status = no_qrs` and returns zero beats. That status is not a whole-signal beat and it is not scored as an empty finding.

The delineator is not cropped to the expert-annotated stretch. `beat_coverage` scores lead II and reports anchors outside `annotated_stretch_from_label(label, lead="II")` as `outside_annotated`. It does not call them spurious. Spurious means an anchor inside that stretch that lies in no expert lead-II `[R_onset, R_offset]`. Split means one of those intervals contains more than one anchor.

Unannotated cycles at the ends of a LUDB strip are an observed property of these labels. LUDB co-authors Moskalenko, Zolotykh and Osipov report it in "Deep Learning for ECG Segmentation", arXiv:2001.04689 (2020), section 3.1, https://arxiv.org/abs/2001.04689: "One (sometimes two) first and last cardiac cycles are not annotated... the first and last marked segments are necessarily QRS." In that validation they removed the first and last cardiac cycles. The coverage count applies the same restriction: edge anchors stay in the delineation and are counted as `outside_annotated`. On LUDB 38 the lead-II stretch is `[509, 4374)`.

## Output Characteristics
- Returns a cleaned signal and a list of heartbeat records.
- Each heartbeat record is lead-aware and includes available fiducials.
- RR intervals can be derived (the helper uses lead II when present).

## Practical Strengths
- Robustness to noisy or inconsistent individual leads through voting and median alignment.
- Beat count follows the QRS anchors, including runs with no P wave.
- A consistent output format when some leads fail delineation.

## Practical Limitations
- The R alignment tolerance is fixed in samples, not scaled by sampling rate.
- The local-argmax fallback assumes R is locally dominant; severe artifact or atypical morphology can defeat it.
- The nominal cut can fall before a T offset. The fiducial still belongs to its anchor.
- The RR helper depends on lead II.

## Summary
This is the shared NeuroKit2 pipeline: multi-lead consensus for R peaks, then one beat per QRS anchor. Wave identity is chosen by the concrete strategy. NeurokitDwt is the default. The T–P boundary described in older copies of sections 7–9 is not used.
