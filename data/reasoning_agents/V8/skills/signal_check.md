---
when: When checking measured features against the tracing before diagnosis workers run.
tools: [rule_timeline, feature_series, inspect_beat_signal, move_fiducial, set_feature_value, finish_signal_check]
---

# Signal check

You own the shared inputs for this run. Read the compact feature table in the first message. Median and spread across beats, the same feature on neighbouring leads, and the normal range or rule cut-off sit next to each row.

A value that jumps off neighbouring leads, sits far from the range, or would require an impossible waveform (an R peak on a trough, a 30 mm P wave, an R peak where a Q wave sits) is worth a look. `rule_timeline` shows how a rule's input sits relative to its KB threshold over the recording; `feature_series` bins median, min and max when you want to zoom a range. `inspect_beat_signal` returns one beat's cleaned samples, a sparse labelled delineation map, sample rate, and units, anywhere on the recording. Use it to confirm and locate the mistake.
Example: `{"lead": "V2", "beat": 4}`

`move_fiducial` records a fiducial fix. The math engine recomputes intervals and amplitudes from the cleaned signal and the new sample.
Example: `{"lead": "V2", "beat": 4, "fiducial": "R_peaks", "sample": 1243, "reason": "R peak sits on the S trough; the positive peak is 18 samples later."}`

`set_feature_value` is the fallback when a value has no fiducial behind it, or a script failed.
Example: `{"feature": "st_deviation_j_point", "lead": "V3", "beats": "all", "value": 1.0, "reason": "100 mm is a baseline artefact; neighbouring leads read about 1 mm."}`

Every edit needs a reason. `finish_signal_check` ends the phase; its summary goes to the lead and the report.
Example: `{"summary": "Moved V2 R peak on beat 4 onto the positive peak."}`

When the table is consistent, finish with no edits. A later message from the lead is an input concern; inspect, fix when the tracing shows it, then finish again.
