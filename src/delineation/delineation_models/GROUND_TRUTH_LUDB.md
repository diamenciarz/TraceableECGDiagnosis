# Ground-truth LUDB delineation

**Q and S are derived, not human-annotated.** LUDB cardiologists mark P, QRS
(onset / R / offset), and T. This strategy places Q at the lowest sample of
the NeuroKit-cleaned lead inside the human QRS *before* R, and S at the lowest
sample *after* R. Interval and amplitude features that use Q or S are therefore
**semi-ground-truth**: the QRS envelope and R peak are human; the troughs are
inferred. See [Mapping onto the 10-point interface](#mapping-onto-the-10-point-interface).

## Goal
Replay cardiologist fiducials from LUDB `label.json` through the same 10-point
`IDelineator` interface as NeurokitDwt / NeurokitProminence, so
the knowledge-graph math engine can be run on human bounds. Optional seeded
jitter (`offset_ms`) measures how sensitive those diagnoses are to annotation
noise. `offset_ms=0` is pure ground truth for the nine human keys; Q/S remain
derived.

This strategy does **not** detect waves. It only loads LUDB marks, optionally
perturbs them, derives Q and S (LUDB does not label those), and builds the
usual heartbeat records.

## Source of annotations
Preferred source is the converted recording:

```
data/uploaded/ludb/<id>/label.json
```

`label.json["delineation"][lead]` holds integer sample indexes at 500 Hz:

`P_onsets`, `P_peaks`, `P_offsets`, `R_onsets`, `R_peaks`, `R_offsets`,
`T_onsets`, `T_peaks`, `T_offsets`.

Those nine names come from PhysioNet LUDB WFDB per-lead files (`*.i`, `*.ii`,
…): each wave is a `(`, peak (`p` / `N` / `t`), `)` triple, converted by
`evaluation.common.parse_ludb_lead_annotation`. Raw WFDB is **not** kept in
this checkout (`data/LU_DB` is absent). Do not re-parse WFDB; `label.json` is
authoritative.

Inspected over all 200 records × 12 leads (2026-10-14):

| Key | Present | Empty arrays | Notes |
|---|---|---|---|
| P on/peak/off | every lead | 288 / 2400 leads | AF, pacing, unmarked P |
| R on/peak/off | every lead | 4 / 2400 (record 104: II, III, aVR, aVF) | |
| T on/peak/off | every lead | 3 / 2400 | T **onsets are labelled** |
| Q_peaks, S_peaks | never | — | LUDB does not mark Q or S |
| P2 / T2 | never | — | |

Within each wave, onset / peak / offset lengths always match. P and T often
have one fewer mark than QRS (edge beats). Marks cover only the **central**
portion of the 10 s strip (earliest sample 179, latest 4832 of 5000; most
leads start after 1 s and end before the last second). Absent waves are empty
lists, not missing keys.

## Mapping onto the 10-point interface

| Interface key | Source |
|---|---|
| `P_onsets`, `P_peaks`, `P_offsets` | human, as stored |
| `R_onsets`, `R_peaks`, `R_offsets` | human, as stored (`N` peak = R) |
| `T_onsets`, `T_peaks`, `T_offsets` | human, as stored |
| `Q_peaks` | **derived** (not in LUDB): lowest point in the human QRS before R |
| `S_peaks` | **derived** (not in LUDB): lowest point in the human QRS after R |

Q and S are **not** cardiologist marks. They are the sample-index argmin of
the **NeuroKit-cleaned** lead inside the human QRS, excluding the R sample.
Any feature or rule that reads Q or S is semi-ground-truth.

- Q: `argmin` on `(R_onset, R_peak)`
- S: `argmin` on `(R_peak, R_offset)`

If a window is empty (onset ≥ peak, peak ≥ offset, or a bound is missing),
that Q or S is omitted (absent key in the heartbeat, empty contribution to
the lead array). One Q/S per complete QRS triple.

Why derive rather than leave empty: the math engine uses Q and S for several
ECG nodes. Empty Q/S would disable those rules even with perfect P/QRS/T GT
and would confound “GT vs NeuroKit” diagnosis differences with “missing Q/S”.
The QRS envelope and R peak remain human; Q/S are the conventional troughs
inside that envelope. They are **not** LUDB annotations.

## Missing annotations / NaNs
- Empty human lists stay empty arrays. A delineated lead omits a missing wave
  (absent key). That is not the same as a lead whose delineator failed.
- A beat without P is kept. P-dependent metrics skip it. R and T metrics still
  see it.
- Several P waves before one QRS: the last P before that QRS is kept. The
  earlier ones are counted in `fiducial_extras`. They are not dropped silently.
- A lead with no R peaks contributes empty arrays for every key.
- Points that fall outside the current analysis window after conversion are
  dropped.
- Incomplete QRS triples (after windowing) do not receive Q/S.

## R peaks and beat boundaries
Per-lead **human** R peaks are loaded as marked. The beat list is the shared
QRS-anchor vote: the same majority count and median used by the NeuroKit
family, over the priority leads when any of them has an R peak, otherwise over
every lead. The median anchor is the beat's identity. A lead's own R peak is
then associated to the nearest anchor, so the stored sample stays the
cardiologist's mark.

P-family marks go to the next anchor. T-family marks go to the previous
anchor. Q, R onset, R, R offset and S go to the nearest anchor. The rule is
order only. It does not insert a sample that was not in the label.

Cuts are the shared inclusive-end midpoints between those anchors. A record
with some P waves and some missing P waves no longer merges the P-less beats.
No R peak on any lead is `no_qrs` with zero beats, not one beat spanning the
whole record.

The returned waveform is NeuroKit-cleaned, same as the other strategies, so
amplitude math sees the same filtered samples; only the fiducials differ.

## How the delineator knows which LUDB record it was given

`IDelineator.delineate` receives a `Signal`: `{sampling_rate, channels, metadata?}`.

Resolution order:

1. **`Signal["metadata"]`** (preferred). Recognized keys:
   - `record_id` (and optional `dataset`; must be `ludb` when set)
   - `signal_id` such as `uploaded:ludb/1`
   - `source_path` / `label_path` pointing at the recording folder, `signal.npy`,
     or `label.json`
   - `window_start_sample` — 0-based index of `channels[...][0]` in the stored
     recording. Viewer windows and padded gaps **must** set this; annotations
     are stored in full-record coordinates and are then shifted into the slice.
2. **Lookup** when metadata does not name a record: if the payload is a full
   12-lead LUDB-length array, match `data/uploaded/ludb/*/signal.npy` by a
   short fingerprint of lead II (length, first/last samples, mean) and confirm
   with `array_equal` on lead II. `window_start_sample` defaults to 0.
3. Otherwise **fail** with `ValueError` naming the strategy and what was
   missing. Windowed slices without metadata cannot be matched (the samples
   are no longer the stored array). Non-LUDB recordings always fail.

The Graph Viewer attaches `metadata` on every delineate call (`signal_id`,
`dataset`, `record_id`, `window_start_sample`, `source_path`).

## `offset_ms` and `seed`

Constructor kwargs and public attributes (defaults `offset_ms=0.0`, `seed=0`).
The viewer instantiates with defaults via `get_delineator("GroundTruthLudb")`.
Experiments construct `GroundTruthLudbDelineator(offset_ms=..., seed=...)`
directly so offset variants are not mixed in the runtime cache.

- `offset_ms = 0` skips the RNG. Human P/QRS/T samples are returned unchanged.
- `offset_samples = round(offset_ms * fs / 1000)`.
- Each **human** fiducial sample is shifted by an independent integer draw
  uniform on `[-offset_samples, +offset_samples]` (inclusive), then clamped to
  `[0, n_full - 1]` in **full-record** coordinates.
- Draws come from `numpy.random.default_rng(numpy.random.SeedSequence([seed,
  rec_u32, lead_u32]))` where `rec_u32` / `lead_u32` are the low 32 bits of
  SHA-256(`record_id`) and SHA-256(`lead`). The same `(seed, record_id, lead)`
  always yields the same sequence. Keys are consumed in
  `HUMAN_FIDUCIAL_KEYS` order; empty arrays consume nothing.
- Independent per-point jitter is a simple model of cardiologist sample error.
  A single shared offset per wave would keep intervals exact and would not
  stress interval math.
- After the draws, each equal-length `(onset, peak, offset)` triple is **sorted**
  so `onset ≤ peak ≤ offset`. Wave identity stays valid for PR / QRS / QT.
  Cross-beat order is not re-sorted; two beats can theoretically swap after a
  large offset.
- Q and S are derived **after** the shift and the sort, from the perturbed QRS
  windows. They are not jittered on their own.

Reproducibility: same constructor `(offset_ms, seed)` + same record + same
lead → identical arrays. A different `seed` with `offset_ms > 0` differs.

## High-level flow
1. Resolve the LUDB `label.json` from Signal metadata or fingerprint lookup.
2. Clean every channel with NeuroKit2 (same filter as the shared NeuroKit pipeline).
3. Load per-lead human P / QRS / T lists.
4. If `offset_ms > 0`, jitter and restore onset ≤ peak ≤ offset per triple.
5. Convert full-record indexes into the current window; drop out-of-window points.
6. Derive Q and S from cleaned-signal minima inside each surviving QRS.
7. Write empty arrays for any missing interface key, including leads with no GT.
8. Associate the human lists to the consensus QRS anchors by position and build `HeartbeatRecord`s. Equal list lengths are not treated as index alignment.

## Difference from NeurokitDwt

| Fiducial | NeurokitDwt (default) | GroundTruthLudb |
|---|---|---|
| R peaks | `ecg_findpeaks` + multi-lead vote | human `R_peaks` per lead |
| Q, S | `method="peaks"` | argmin in human QRS |
| P, T peaks | `method="dwt"` | human |
| P/R/T onsets and offsets | `method="dwt"` | human |
| Heartbeat cuts | QRS-anchor midpoints | same anchors; human waves associated by position |
| Cleaning | NeuroKit2 | same |

## Practical limitations
- Q/S are inferred, not cardiologist marks. QS / fragmented QRS may place Q or
  S on a notch that a human would not call Q/S.
- LUDB marks only the middle of each 10 s file; edge beats have no GT.
- Viewer analysis windows that do not include those marks yield few or no beats.
- `offset_ms` large enough to move a point past a neighbour can still disorder
  beats even after per-triple sort.
- The strategy raises on non-LUDB signals. Other strategies remain the ones to
  use on PTB-XL / STAFF III.
