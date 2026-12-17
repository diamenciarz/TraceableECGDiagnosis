# OpenECG layered-codec delineation

The codec is [vitaldb/openecg](https://github.com/vitaldb/openecg) `openecg==0.11.0` (tag `v0.11.0`, commit `60ac888`; wheel sha256 `a6476301…7b83b0`). Code: Apache-2.0. The bundled weights `codec_v6_int8.onnx` (sha256 `640d2d13fbf71065b38cd999177ec294fafd532d608662f705cfb8c485e951f8`, a dynamic-int8 export of `codec_v6.pt`) ship inside the wheel under the package's Apache-2.0 licence. There is no separate weights licence. Training data includes ISP (CC BY-ND 4.0) and non-public SNUH hospital ECG (lydus), so we do not redistribute the weights. The model runs on CPU through `onnxruntime`, natively at 500 Hz in 10 s windows.

**Training-set optimism.** The codec_v6 frame head was trained on LUDB (159-record train split, `ludb_v1.json`, seed 42), all of QTDB (q1c, merged with pu0 automatic labels) and ISP. Its beat and rhythm heads were trained on MIT-BIH DS1, VitalDB Arrhythmia and SNUH lydus, and the backbone inherits earlier PhysioNet training (BUT PDB, INCART, PTB-XL and others). QTDB scores and LUDB-train scores are in-sample. The 41 LUDB validation records were not trained on but were used for early stopping and model selection, so they are a development set, not an unseen test. All LUDB and QTDB comparisons are optimistic. Codec class 4 (paced QRS) is defined in `openecg.eval` but is not output by codec_v6.

OpenECG's LUDB validation split (41 records), used for model selection, is the set behind the 12.1 ms J figure. It is not an unseen test.

OpenECG is the only default, for the app, the demo, and evaluation. An empty request resolves to `OpenEcg`. There is no env override and no other delineator is substituted.

## Goal
Map OpenECG per-sample frame classes onto the same 10-point `IDelineator`
contract as the other strategies: P / QRS / T onset, peak, and offset per lead,
plus derived Q and S. Cleaning and the fiducial-order check are inherited from
`NeuroKitDelineator`. Heartbeat records are one row per consensus beat.

## Frame classes

From `openecg.eval` `SUPER_*`:

| Class | Wave |
|---|---|
| 0 | none |
| 1 | P |
| 2 | QRS |
| 3 | T |
| 4 | paced QRS (folded to 2) |

A contiguous run of one class is one wave. Onset is the first sample; offset
is the last. Peak is the sample of max `|signal − local baseline|`, where the
local baseline is the mean of the two run endpoints. Q and S are the same
derived troughs as `GroundTruthLudb.derive_q_s_peaks`.

## Cross-lead QRS consensus (fragment merge)

OpenECG sometimes splits one QRS into several short runs in a lead (LUDB 55 V2:
11 runs for 8 beats; STAFF 077c V6: 11 short runs out of 21, so no ST reading).
There is no minimum QRS duration constant.

1. Cluster overlapping QRS runs on the vote leads
   (`NeuroKitDelineator.R_VOTE_LEAD_PRIORITY` / `_select_vote_leads`). A
   cluster is a consensus beat when it is confirmed on more than one vote
   lead (or on the only vote lead). A single-lead fragment with no overlapping
   partner is dropped. Sample-wise majority is not used: QRS labels that do
   not coincide on the same sample still form one beat.
2. Inside each consensus beat, merge that lead's overlapping QRS fragments
   into one run: first fragment start through last fragment end.
3. Keep one slot per consensus beat on every lead. A lead with no overlapping
   QRS (or P/T) gets NaN for that beat; it is not dropped and not renumbered.
   Fragments that do not overlap any consensus beat are dropped.
4. Pair the last P before the consensus QRS and the first T after it, inside
   the consensus RR gap. No duration window.
5. Heartbeat records are indexed by that consensus list (not re-binned by a
   single lead's finite R peaks). OpenEcg stamps
   `baseline_fallback=qrs_onset` on each beat (and on signal metadata); the
   flag is kept for provenance but ST deviation no longer branches on it.
   Every delineator (NeuroKit, OpenEcg, ground truth) uses one ST baseline
   rule: the mean of the 20 ms before QRS onset, starting no earlier than the
   P offset when that falls inside the window, else the QRS-onset sample. A
   missing P never drops a beat, and each ST value records which reference it
   used. A lead without a QRS run omits that row but keeps the consensus
   ``beat_id``.

Helpers live in `src/delineation/wave_runs.py` so a second class-mask
delineator can reuse them.

## No fallback

A missing `openecg` or `onnxruntime`, or a pin that does not match the loaded
bytes, is a typed refusal (`DelineatorUnavailable` or `DelineatorUnverified`).
The delineator is not replaced. `openecg.report()` is not called, and the torch
`codec_v6.pt` is not loaded. An inference error on one span is a
`DelineatorInferenceError` for that span. It does not switch strategy.

## Session and expected drift

The only `onnxruntime.InferenceSession` in this repository is built in
`OpenEcg.build_openecg_session` from the hashed bytes, with
`CPUExecutionProvider`, `ORT_ENABLE_BASIC`, one thread, and sequential
execution. Batch size is 1.

Boundaries are not bit-identical across CPUs, onnxruntime versions, or a torch
session. On one machine, 1.31.1 versus 1.20.1 at one thread matched 89.3% of
boundaries exactly, 97.9% within 2 ms, and 99.7% within 10 ms. Expect about
2–10 ms of drift on more than 99% of boundaries, with rare spurious or missing
short waves. STA-364's byte-identity of the cut arithmetic is a separate claim
and is unchanged.

## High-level flow

1. Clean every channel with the shared NeuroKit ECG filter.
2. Resample each lead to 500 Hz when needed (`resample_poly`), run
   `encode_stream`, fold paced QRS, map indexes back to the source rate.
3. Overlap-cluster a QRS consensus across the NeuroKit vote leads.
4. Merge or drop per-lead QRS fragments against that consensus.
5. Pair P and T to the merged QRS; place peaks from baseline deviation; derive
   Q and S.
6. One heartbeat per consensus row. The anchor is the median per-lead R at that
   row, or the run midpoint when no lead has an R there. Cuts are the shared
   `qrs_anchored_spans` function, which is this file's old arithmetic:
   `int(round((anchors[i] + anchors[i+1]) / 2.0))`, start at 0, and an
   inclusive end at `signal_length - 1`. `BeatBoundary` is documented
   half-open; the stored end is not rewritten, so these beats stay the same.
   An empty consensus is `no_qrs` and zero beats. It is not one beat covering
   the whole signal, and it is not part of the byte-identity claim.
7. Fiducial-order check (`FIDUCIAL_ORDER_VERSION`). The beat policy string is
   `qrs-anchor-1`, shared with the other delineators.
