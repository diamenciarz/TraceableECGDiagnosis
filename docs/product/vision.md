# Product vision

## Purpose

An ECG decision-support app that delivers **cited evidence clearly** to a clinician. Every diagnosis it shows can be traced, step by step, from the signal through a rule with its evaluated values to a verbatim quote from a medical source. Usability is part of the contribution, not an afterthought.

## What the system is

Three agents and one deterministic engine, connected by stored artifacts:

| Part | Interface it implements | Input | Output |
|---|---|---|---|
| Source extractor | `SourceExtractor` | a source document (PDF or text) | verbatim, addressable sections |
| KB builder | `KnowledgeBaseBuilder` | selected sources, a parent KB (for a fork), global rules | a new KB: graph, global rules, run log |
| Math engine | (deterministic code) | a KB, a recording, patient values | per-beat features, fired rules, ranked diagnoses |
| Reasoning agent | `ReasoningAgent` | a case pack built from the KB and one analysis window | a decision overlay and a structured report |

The interface names are conceptual contracts; the code does not yet declare them as types. Each agent is described by its interface: what it receives, what it returns, which tools it may use. Any implementation that honours the interface can be swapped in, compared with another, and evaluated with the same harness (`../specs/evaluation_panel.md`). Thesis-facing documents describe the interface and the current implementation's design, not package versions.

## Principles

1. **The KB holds everything the reasoning agent needs.** The reasoning agent never reads sources. Whatever the KB does not store cannot be shown or used. This is a deliberate test of the KB, and it keeps the system from becoming retrieval-augmented generation over books.
2. **Every claim is grounded.** A quote is a verbatim span of a source section, cited by position, and checked.
3. **Knowledge is versioned by forking.** Adding a source always creates a fork; a KB is never overwritten. Forks can be compared and one is made active.
4. **Clinicians see analysis, not KB building.** Building and comparing KBs is a separate flow for the knowledge engineer.
5. **Free mode first.** The math engine alone gives a diagnosis at no token cost. Reasoning is an optional, budgeted layer whose added value is measured (ablation).
6. **Specs before code.** An agreed idea becomes a doc change in `docs/` first; implementation prompts link to it.

## Users

| User | Goal |
|---|---|
| Clinician | Analyse a patient's ECG, recorded or live, and see why each diagnosis is proposed. |
| Knowledge engineer (the author) | Add sources, build and compare KBs, make one active. |
| Evaluator (the author) | Run the system on known-diagnosis tests, with and without reasoning, and improve the builder. |

## Scope

- Diagnoses covered by the current KBs: myocardial infarction and coronary occlusion, with mimics and confounders as caveats.
- Datasets: LUDB and PTB-XL (10 s recordings), STAFF III (long recordings with balloon-inflation events; the live-replay source).

## Related

- Use cases: `use_cases.md`
- Doctor demo: `demo_plan.md`
- Specs: `../specs/`
- Design system: `../viewer/DESIGN_SYSTEM.md`
