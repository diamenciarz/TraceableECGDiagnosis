# Viewer

React viewer (`apps/viewer`) plus FastAPI (`src/app`). The user interface is one of the main contributions of the thesis (see `../README.md` § User interface); this folder holds its operator and implementation documentation.

The diagnosis phase (delineation, math engine, optional reasoning) is driven through this app and the symptom and delineation stack under `src/`.

- Design system (target design, current visual and layout contract, graph-canvas interactions, screen gating): `DESIGN_SYSTEM.md`
- API: `API.md`
- Data contract: `DATA_CONTRACT.md`
- Feature specs that change the viewer: `../specs/evaluation_panel.md`, `../specs/live_ecg.md`, `../specs/reports_widgets.md`
- Reasoning agent: `../reasoning_agent/REASONING_AGENT.md`; thesis inventory `thesis/ReasoningAgent.md`

Start with `python -m ecgpipeline viewer` and `npm run dev` in `apps/viewer`. Run `npm run typecheck` in `apps/viewer` to type-check the app (`tsconfig.app.json`). Do not pass `--reload` to uvicorn on Windows.
