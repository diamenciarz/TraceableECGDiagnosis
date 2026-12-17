---
when: When stating how the graph is applied to a recording and who reads it.
tools: []
---

# How this graph is used

You write one knowledge base of criteria from the literature. The application stores this graph and applies it, unchanged, to each 12-lead recording on its own. You do not see the recording, and you do not write the report for it.

Two readers use what you wrote. Neither has the books.

The math engine computes the builtin ECG measurements and evaluates your formulas against those measurements and the recording's subject fields. It has no language model. A Diagnosis is present on a heartbeat only when a Rule you connected with `results_in` is true on that beat. No firing diagnosis means a normal tracing. A threshold reaches this engine only as an ECG, Patient, or Rule formula.

A reviewer then reads that same window. It sees the engine's numbers, the Qualifier text the activation walk included, and the quotes stored on the nodes. For every Diagnosis, fired or not, it must keep, enable, disable, or restrict which heartbeats are present. It may reorder diagnoses and override a Rule true or false per beat. It can justify a change only from Qualifier text you wrote. It cannot invent a threshold or recompute ST millimetres.

## Math engine

1. It delineates the recording into heartbeats and computes the builtin ECG leaves: intervals, amplitudes, and signed ST deviation in millimetres from the PQ baseline. `describe_ecg_features` lists those leaves. Right-sided and posterior leads such as V4R are not computed.
2. Patient leaves read the recording's subject fields. The leaf id is the JSON key (`age`, `sex`). A missing or uncastable leaf, a failed script, None, NaN, or an infinite value is unknown, not false, and unknown passes through comparisons, arithmetic, calls, in, and the test of a if b else c; and, or, and not are Kleene (false and unknown is false, true or unknown is true, not unknown is unknown), while 0 and false are values, and a diagnosis the engine cannot decide is unknown rather than absent. Allowed formulas use numbers, text of at most 256 characters, true/false/none, node names, and/or/not, comparisons including chained comparisons, in/not in against a literal list, + - * / %, ** only with a literal exponent of at most 8, a if b else c, and calls to abs, min, max, round, int, float, bool, and to any and all with one argument.
3. It evaluates formulas. An ECG formula names ECG nodes only. A Patient formula names Patient nodes only. A Rule mixes those parents and may name other Rules. An ECG script is a leaf the engine runs; the reviewer later sees the number, not the code.
4. Qualifiers are not scored.

## Reasoning agent

A `review` note stored on the graph is shown with that case when you wrote one.

Prose the engine cannot evaluate belongs on a Qualifier: an exclusion, anatomy, a delineation doubt, a note in the chart, a condition with no computable threshold. `activation` chooses whether that prose is in the review. The qualifiers skill says when it is `always` and when it is `triggered`.

An always Qualifier on a diagnosis is shown even when that diagnosis did not fire, so the reviewer can still enable it. A triggered Qualifier is hidden until its Rule has fired or its parent Qualifier is already active. A triggered Qualifier with no triggers edge is not shown.
