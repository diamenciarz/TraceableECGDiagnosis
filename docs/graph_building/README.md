# Graph building (phase 2)

The builder package is `AGENTS_DIR/V4`. It writes `RUNS_DIR/run_<timestamp>/Graph.graphml`. Both constants are defined in `src/ecgpipeline/paths.py`. `AGENTS_DIR/V3` and `AGENTS_DIR/V2` remain runnable.

- Schema: `SCHEMA.md` (node types, edges, ECG script sandbox)
- Thesis inventory: `thesis/KnowledgeBaseBuilder.md`
- Design approach: `docs/design_principles/AGENT_DESIGN_APPROACH.md`
- CLI: `python -m ecgpipeline agents run V4`
- Repeatability: `python -m ecgpipeline repeatability <run_a> <run_b>`

ECG script leaves (`define_ecg_script` / `ecg_features/<label>.py`) are AST-checked and run in a spawn worker with a hard timeout. Only `numpy` and `math` may be imported. See **ECG script sandbox** in `SCHEMA.md`.
