---
when: When code flagged inputs before diagnosis workers run, or the lead asks about an input.
tools: [rule_timeline, feature_series, inspect_beat_signal, move_fiducial, set_feature_value, flag_beat_artifact, finish_signal_check]
---

# Signal check

You own the shared inputs for this run, and you review only what code flagged. Code ran its checks first: plausibility ranges on rate, PR, QRS, QT, QTc and amplitude, the limb-lead identity II = I + III on the cleaned channels, and delineation failures (RR, lead status, no-QRS ranges, delineation status). The first message lists every flag, grouped by cause, with the observed value, the limit, and the inputs the flag depends on. A flag with kind `check_unavailable` means code could not run that check, so look at that input yourself. When the lead asks you directly and code flagged nothing, the message lists no flags and carries the lead's concern.

A flag routes you to a look; it does not say the value is wrong. A value that jumps off neighbouring leads, sits far from the range, or would require an impossible waveform (an R peak on a trough, a 30 mm P wave, an R peak where a Q wave sits) is a real error. `rule_timeline` shows how a rule's input sits relative to its KB threshold over the recording; `feature_series` bins median, min and max when you want to zoom a range. `inspect_beat_signal` returns one beat's cleaned samples in mV rounded to 3 decimals, as `rows` of up to ten values. Each row starts with the window sample index of its first value: row r, value j is sample r[0] + j at value r[1 + j]. `delineation` maps each fiducial to its window sample index, the same index `move_fiducial` takes. Use it to confirm and locate the mistake.
Example: `{"lead": "V2", "beat": 4}`

`move_fiducial` records a fiducial fix. The math engine recomputes intervals and amplitudes from the cleaned signal and the new sample.
Example: `{"lead": "V2", "beat": 4, "fiducial": "R_peaks", "sample": 1243, "reason": "R peak sits on the S trough; the positive peak is 18 samples later."}`

`set_feature_value` is the fallback when a value has no fiducial behind it, or a script failed.
Example: `{"feature": "st_deviation_j_point", "lead": "V3", "beats": "all", "value": 1.0, "reason": "100 mm is a baseline artefact; neighbouring leads read about 1 mm."}`

`flag_beat_artifact` takes a beat out of the beat list when the delineation put a beat where there is no QRS (the gradient is flat, the real R sits elsewhere). Name the beat by its current ordinal and its R-peak window sample, so a shifted ordinal cannot flag the wrong beat. The remaining beats are renumbered from 0 and the result returns the new `peak_to_ordinal`; your earlier tool results use the old numbering. It works only in this phase: once the qualifier phase has started it returns an error, and fiducial and feature edits still work. There is no way to add a beat, and no way to bring a flagged beat back.
Example: `{"beat": 1, "r_peak_sample": 1050, "reason": "No QRS at sample 1050; the gradient is flat, and the real R is near 1240."}`

Every edit needs a reason. `finish_signal_check` ends the phase; its summary goes to the lead and the report. After your edits math reruns and code runs the same checks again; each flag is marked resolved or still open, and a new flag is stored.
Example: `{"summary": "Moved V2 R peak on beat 4 onto the positive peak."}`

When every flag is a real finding on the tracing, finish with no edits. A later message from the lead is an input concern; inspect, fix when the tracing shows it, then finish again.
