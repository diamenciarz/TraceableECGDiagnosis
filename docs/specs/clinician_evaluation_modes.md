# Clinician view and evaluation mode

Status: Implemented (viewer only). Linear STA-39.

## Goal

The viewer has two modes.

- **Clinician view** is the default. It is the screen reached from Home and the one used in a neurologist demo. It shows the diagnosis workflow without run-inspection or experiment chrome.
- **Evaluation mode** is a separate entry for experiments and debugging. Everything that is visible today stays available, including the panels the clinician view hides.

No Python or backend behaviour changes. The mode is not stored anywhere except the current URL.

## How evaluation mode is entered

Own choice. Mode is app state with default `clinician`.

- A toggle on the Home screen, `data-testid="evaluation-mode-toggle"`, switches the mode. Its label is "Enter evaluation mode" or "Leave evaluation mode". `aria-pressed` matches the current mode.
- The URL query `?mode=evaluation` opens evaluation mode. Any other value, or a missing `mode` parameter, is clinician mode.
- Leaving evaluation mode deletes `mode` from the query and returns to clinician mode. Other query parameters stay.
- The URL is updated with `history.replaceState`. Nothing is written to local storage or the server.
- While evaluation mode is on, a status line reading "Evaluation mode" (`data-testid="evaluation-mode-indicator"`) is shown on the Home screen. After Home is closed, the same line stays fixed at the bottom left of the diagnosis shell.
- **Not implemented yet on master:** a single gate `useAppMode()` in `apps/viewer/src/utils/appMode.ts` with `showInspection` (described in STA-39). Until that helper exists, the viewer uses Home **Clinician Mode** vs **Developer Mode** (`HomeScreen.tsx`, `NavMode`) rather than URL `?mode=evaluation` and `showInspection`. The table below still describes the intended evaluation-mode gating once `appMode.ts` lands.

## What each view shows

| Surface | Clinician view | Evaluation mode |
|---|---|---|
| Home workflow | Select LLM Provider, Extract Sources, Build Knowledge Base, Compare Knowledge Bases, Manage Patient Context, Diagnose Patient, Continue diagnosis | The same buttons, plus Evaluate |
| Evaluation page | Not rendered | Rendered when Evaluate is opened. Closing the mode also closes the page |
| Demo difficulty badge (`ground_truth.demo_difficulty`) | Hidden | Shown on the signal pane |
| Builder: Source Coverage | Shown | Shown |
| Builder: Run Costs (`RunCostPanel`, including `LlmUsageSummary`) | Hidden | Shown |
| Builder: Turn Context (`TurnContextPanel`) | Hidden | Shown |
| Builder: Memory & Rules (`RunMemoryPanel`) | Hidden | Shown |
| Builder: center run history (`BuilderHistory`) | Shown | Shown |
| Builder: max-context field | Shown | Shown |
| Apply Diagnosis Reasoning / Run reasoning controls | Shown | Shown |
| Diagnosis reasoning agent history (thoughts and tool calls) | Hidden | Shown |
| Diagnosis report (`DiagnosisViewer`) | Shown | Shown |
| Live-session token counts (diagnosis badge and signal slider) | Hidden. The badge still says "Live" | Shown, including the token-cap title |
| Extract Sources token summary (`LlmUsageSummary`) | Shown | Shown |

In clinician mode the builder right pane stays on Source Coverage. Selecting a history turn does not open Turn Context.

## Choices

Each row is an own choice unless the task stated the value.

| Choice | Value | Source |
|---|---|---|
| Default mode | `clinician` | Task |
| How to enter evaluation mode | Home toggle `evaluation-mode-toggle`, and `?mode=evaluation` | Task |
| How to leave | The same toggle. The `mode` query parameter is removed | Task |
| Persistence | Current URL only | Task |
| Indicator | Visible text "Evaluation mode" while the mode is on | Task. Placement (Home header, and a fixed badge after Home closes) is an own choice |
| Single gate | `useAppMode().showInspection` from `utils/appMode.ts` (**not implemented yet**; see above) | Task |
| Evaluate on Home | Hidden in clinician mode. Shown in evaluation mode, same disabled rule as before (no knowledge base yet) | Task |
| Builder Memory & Rules, Turn Context, Run Costs | Hidden in clinician mode. Shown in evaluation mode | Task |
| Demo difficulty badge | Hidden in clinician mode. Shown in evaluation mode | Task |
| Builder center history | Kept in both modes | Own choice. The task names the three right-hand inspection tabs, and Build Knowledge Base stays a clinician workflow. The center transcript is that workflow's progress, not a diagnosis-view debug panel |
| Builder max-context field and Source Coverage | Kept in both modes | Own choice. They are build controls and coverage of the knowledge base, not run-inspection panels |
| Diagnosis reasoning window | Run controls stay in both modes. The agent-history log is hidden in clinician mode | Own choice. Starting a reasoning run is part of diagnosing a patient. The thought and tool-call log is the debug run log |
| `AgentHistory` in the builder | Kept, because it is the center history above | Own choice |
| `LlmUsageSummary` | Hidden only where it sits inside Run Costs. The Extract Sources summary stays in both modes | Own choice. The task asks for token and LLM-usage panels in the diagnosis view. Extract Sources is a Home workflow, not that view |
| Live token counts | Hidden in clinician mode on the diagnosis live badge and the signal slider. The word "Live" stays. The live-replay token-cap field stays, because it starts a recording rather than reporting spend | Own choice |
| Diagnosis report, ordered diagnoses, math/reasoning value toggle | Kept in both modes | Own choice. They are the clinical result, not an agent log |
| Details pane for the selected graph entity | Kept in both modes | Own choice. It is the entity the clinician selected, not a run log |
