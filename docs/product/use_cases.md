# Use cases

Each use case is one card on Home and one short wizard (see `../viewer/DESIGN_SYSTEM.md` § A4).

## UC1. Analyse a signal (clinician, primary)

1. Pick the KB (defaults to the active KB).
2. Pick a patient.
3. Pick a recording, upload one, or press **Start live monitor** (`../specs/live_ecg.md`).
4. **Accept.** The diagnosis view opens: diagnosis cards, signal plots and timeline, KB canvas.
5. Optionally **Run reasoning** for the current window. The report opens with evidence cards and other widgets (`../specs/reports_widgets.md`); the reasoning tool history is available in its panel.

With saved defaults, steps 1–3 are pre-filled and the flow is one click.

## UC2. Update the knowledge base (knowledge engineer; hidden from clinicians)

1. **Extract sources:** upload, extract, check the extracted sections (including tables).
2. **Build** a new KB. Adding a source always forks the active KB: the fork is auto-named and records its parent. The fork inherits the global rules (`../specs/builder_multiagent_memory.md`).
3. **Compare** the fork with its parent (diagnoses, rules, qualifiers; no overall score).
4. Optionally **evaluate** the fork on the evaluation tests (automatically when the build finishes, if enabled).
5. **Make active.**

## UC3. Add a patient (clinician or knowledge engineer)

1. Create the patient (one real or demo person, not a dataset).
2. Upload documents (admission note, history).
3. Assign patient values from the documents (reviewed and editable).
4. Add a recording.
5. Continue into UC1.

## UC4. Evaluate (evaluator)

1. Open the Evaluation page.
2. Select pre-uploaded patients and their expected labels; mark each test as *tune* or *held-out*.
3. Run the free evaluation (KB only), optionally followed by reasoning under a token cap.
4. Browse all tests, open any one in the diagnosis view, run reasoning on a single test, inspect its tool history. Esc returns to the Evaluation page.

Full spec: `../specs/evaluation_panel.md`.

## UC5. Improve the builder (evaluator)

An automated loop proposes a new builder implementation, runs it, evaluates the resulting KB on the tune set and decides on the held-out set. Spec: `../specs/evaluation_panel.md` § Improvement loop.

## Open questions

- **Open:** is the active KB global or per patient?
- **Open:** who may promote a fork to active?
