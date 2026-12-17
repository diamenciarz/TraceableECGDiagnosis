# Viewer design system

The single design document for the viewer (`apps/viewer`). It merges the former `UI_STYLE.md` (visual and layout contract), `UX_SPEC.md` (graph-canvas interactions) and `design_principles/FUNCTIONABLE_UI.md` (screen gating). Data contracts stay in `DATA_CONTRACT.md`, endpoints in `API.md`.

Every implementation prompt for a UI change links to this file instead of restating it. An agreed UI idea is written here first, then built.

Part A is the **target** design agreed on 2026-10-17. Part B is the **current** implementation contract, which stays binding until a screen is migrated to Part A. Part C is the graph canvas, Part D the gating rules.

---

# Part A — Target design

## A1. Decisions

| Topic | Decision |
|---|---|
| Theme | **Dark.** The current dark palette is kept and turned into tokens. |
| Vocabulary | **Knowledge base (KB)** everywhere a user reads it. "Ontology" and "graph" are not used as names for it in the UI. "Graph" is allowed only for the canvas view of a KB. |
| Audience | Clinicians never see KB building. Extraction, building, forking and comparing live behind the "Update knowledge base" flow, which is not part of the clinician path. |
| Adding a source | Always creates a **fork** of the active KB. A KB is never overwritten in place. |
| Report export | None for now (the interactive widgets have no static form yet). |

### Vocabulary

| Use | Do not use | Notes |
|---|---|---|
| Knowledge base, KB | Ontology, graph (as a name) | Screen titles: "Update knowledge base", "Compare Knowledge Bases", "Open knowledge base". |
| Active knowledge base | Active knowledge base | The KB new analyses use by default. |
| Fork | Copy, continue | A child KB with a recorded parent. |
| Patient | Dataset | One real (or demo) person, not one dataset. |
| Recording | Signal file | A signal belongs to a patient. |
| Reasoning | Agent overlay | The optional LLM review after the math engine. |

Code identifiers (`BuildKbWindow.tsx`, `.kb-builder`, `diagnose_kb_ratio`, …) were renamed from ontology to KB in STA-215. Loaders still accept the old stored keys. Part B quotes current screen labels where it describes current behaviour.

## A2. Tokens

Colour, spacing, type, radius and elevation become CSS custom properties in `styles/base.css` `:root`. Component CSS uses only tokens; a literal colour outside `base.css` is a review failure. Initial values come from Part B so the migration is visually neutral.

| Group | Tokens (names) | Seeded from |
|---|---|---|
| Surfaces | `--surface-page`, `--surface-overlay`, `--surface-window`, `--surface-card`, `--surface-input` | page `#0a1114`, overlay `#0b1114`, window `#0d1418`, card `#182228`, input `#080e11` |
| Text | `--text-body`, `--text-overlay`, `--text-muted`, `--text-disabled` | `#f7f3e8`, `#e8eef2`, `#9aa6b2`, `#4a545c` |
| Lines | `--line-hairline`, `--line-strong` | `rgba(255,255,255,0.12)`, `rgba(255,255,255,0.25)` |
| Actions | `--action-bg`, `--action-bg-hover`, `--action-bg-active`, `--action-text` | the teal states in B3 |
| Run state | `--run-start`, `--run-checkpoint`, `--run-stop` (+ `-hover`, `-active`) | the green / orange / red table in B3 |
| Fold | `--fold-bg`, `--fold-fg` (+ `-hover`, `-active`) | the gold table in B3 |
| Verdict | `--verdict-true`, `--verdict-false`, `--verdict-unknown`, `--formula` | `#7af5a2`, `#ff8f8f`, `#9aa6b2`, `#ffdca4` |
| Node types | `--node-rule`, `--node-ecg`, `--node-patient`, `--node-diagnosis`, `--node-qualifier` | the table in B10 |
| Waves | `--wave-p`, `--wave-qrs`, `--wave-t` | `#1874cd`, `#dc2626`, `#f97316` |
| Live | `--live-badge`, `--event-marker`, `--ai-text-border`, `--ai-text-label` | new |
| Spacing | `--space-1` … `--space-6` | 2, 4, 8, 12, 16, 24 px |
| Type | `--font-ui`, `--text-xs` … `--text-lg` | current font stack; 0.72, 0.82, 0.92, 1.05 rem |
| Radius | `--radius-sm`, `--radius-md`, `--radius-lg` | 6, 8, 12 px |
| Elevation / layers | `--z-split`, `--z-drawer`, `--z-window`, `--z-dialog`, `--z-overlay`, `--z-overlay-dialog`, `--z-spinner` | the z-index table in B1 |

## A3. Shared component kit

One small set, used by every screen. A screen that needs something else adds it to the kit, not to its own CSS file.

| Component | Job |
|---|---|
| `AppHeader` | Persistent header: breadcrumb, active KB, current patient, a **Live** badge while a live session runs. |
| `Page` | A routed page body (replaces stacked full-screen overlays). |
| `PanelHeader`, `Toolbar` | Titles and grouped actions inside a page. |
| `Button` | Variants `primary`, `secondary`, `danger`, `ghost`; run-state variants `start`, `checkpoint`, `stop`. |
| `Icon` | Lucide-backed glyphs via `apps/viewer/src/components/kit/Icon.tsx`. Icon-only (tooltip + `aria-label` on the control): close, search, back, forward, minimise, maximise, restore. Every other action shows icon + visible label. Ambiguous actions stay text-only (e.g. **Apply and re-run**, **Publish as Active**). |
| `Card` | Home task cards, report widgets, evaluation rows. |
| `Stepper` | The short wizards behind each Home card. |
| `EmptyState`, `LoadingState`, `ErrorState` | One look for "nothing here yet", "working" and "failed" on every screen. |
| `StageProgress` | Case-session stage bar (signal through report, reasoning R0–R4 sub-steps when present). Replaces `PaneLoadingBar` in the clinician case-session flow. |
| Existing primitives | `PaneSplit`, `SelectionTree`, `FloatingWindow`, `FoldTriangle`, `useEscapeToClose` stay and are restyled with tokens. |

## A4. Navigation

- Pages replace the stacked overlays: **Home**, **Analyse** (diagnosis view), **Patients**, **Evaluation**, **Update knowledge base**, **Settings**. Dialogs stay dialogs.
- **Home** shows three task cards, each a short wizard:
  1. **Analyse a signal** (primary): KB (defaults to the active one) → patient → recording or **Start live monitor** → Accept → diagnosis view.
  2. **Update knowledge base**: extract sources → build as a fork of the active KB → compare → make active. Hidden in clinician mode.
  3. **Add a patient**: create → upload documents → assign patient values → add a recording → continue into Analyse.
- Esc closes the topmost dialog, then returns to the page that opened the current one (see B8). From a test opened in the Evaluation page, Esc returns to the Evaluation page, not to Home.
- Migration order: Home, Analyse and the report, Evaluation, Patients, then the KB-building pages.

## A5. Diagnosis view (triple panel)

The diagnosis view keeps three panes: diagnosis cards (left), signal plots and timeline (centre), KB canvas and details (right). Additions:

- A **reasoning tool-history panel** that lists every tool call and result of the reasoning run on this window. It is the same panel for a normal patient and for an evaluation test.
- A **Run reasoning** button in the diagnosis view toolbar (subject to the gates in Part D).
- A live mode (see `../specs/live_ecg.md`): scrolling plot, "Follow live" toggle, growing timeline, event markers.

Specs that use this design: `../specs/evaluation_panel.md`, `../specs/live_ecg.md`, `../specs/reports_widgets.md`.

## A6. Active knowledge base

- The **active KB is global** (one server-side `active_kb` path). Clinician mode always diagnoses against it; there is no per-patient KB choice.
- A **developer** promotes a fork with **Publish as Active** in Select Knowledge Base, which writes `active_kb` after path validation. Compare and Evaluation read that active KB; they do not publish it.
- When `active_kb` is unset, the API falls back to the newest published graph from `/api/graphs` and reports `source: "fallback"`.
- **Open:** in the diagnosis view, does the KB canvas stay visible by default, or move behind an "Evidence" tab?

---

# Part B — Current implementation contract

Reuse the primitives below. Do not invent a second splitter, a second teal, a second Escape handler, or a second foldered picker. Folder lists use `SelectionTree`. During migration, Part A tokens replace the literal values below one screen at a time.

## B1. Visual language

| Token | Value | Where |
|---|---|---|
| Page background | `#0a1114` | `styles/base.css` `:root` |
| Overlay / extractor / builder fill | `#0b1114` | `.source-extractor`, `.kb-builder`, `.patient-context`, `.home-screen` |
| Floating window fill | `#0d1418` → `#111b20` gradient | `.source-viewer` |
| Body text | `#f7f3e8` | `:root`, `body` |
| Overlay text | `#e8eef2` | extractor / builder / patient context |
| Font | `"Space Grotesk", "IBM Plex Sans", "Segoe UI", sans-serif` | `:root` |
| Input / editor fill | `#080e11` | search boxes, chat composer |
| Modal card | `#182228`, 12px radius | `.extractor-modal-card` |
| Hairline | `1px solid rgba(255, 255, 255, 0.12)` | headers |
| Body overflow | `hidden` on `body` | the app is a full-viewport shell |

`html, body, #root { height: 100%; }`. Every nested pane that should scroll needs `min-width: 0; min-height: 0; overflow: auto` (or `hidden` plus an inner scroller). Flex/grid children without `min-height: 0` will refuse to shrink.

### Z-index

| Layer | z-index | Examples |
|---|---|---|
| Pane splits | 4 | `.pane-split` |
| Graph side drawers | 25 | Node Size / Legend in `layout/floating.css` |
| Floating literature windows | 60 | `.source-viewer` |
| Popup dialogs | 70 | `.signal-settings-backdrop` (Open Knowledge Base) |
| Fullscreen overlays | 80 | Extract Sources, Build Knowledge Base, Diagnosis Reasoning, Manage Patient Context, Home, Select LLM Provider, Diagnose Patient |
| Nested overlay dialogs | 90 | `.extractor-modal.is-global` (LLM costs, missing-raw, version dialog); upload signal and upload report (`.signal-settings-backdrop.is-above-overlay`) |
| Recalc spinner | 4000 | `base.css` |

Viewers at **60** sit **below** popup dialogs at **70**. A new fullscreen tool uses **80**. Dialogs *inside* that overlay use `.extractor-modal` (local, z-index 5) or `.extractor-modal.is-global` (fixed, 90) plus their own `useEscapeToClose`. The upload report uses that same 90 so it stays above Patient context; Escape closes the report first.

## B2. CSS map and cascade

`styles/app.css` import order (later wins):

1. `base.css`
2. `layout/app-shell.css`, `layout/floating.css`
3. Component CSS: top-strip, details, source-viewer, search, legend, **source-extractor**, **kb-builder**, **patient-context**, **home-screen**
4. `signal-mode.css` (teal defaults, pane-splits, left panel, plot cockpit)
5. **`components/action-buttons.css`** (shared hover / focus / active)
6. **`components/selection-tree.css`** (must beat extractor/builder teal so folder toggles stay gold)
7. `responsive.css`

Put **default** teal on the component class. Put **hover / focus-visible / active** on the shared lists in `action-buttons.css`. Do not copy those three-state colors into a new CSS file.

`.signal-rule-list button` is more specific than `.signal-open-button`. Any teal control inside the rule list needs an explicit `.signal-rule-list .signal-open-button` (already present) or it inherits the card chrome.

Build Knowledge Base teal must target **direct children** (`.kb-builder-left > button`). A descendant selector restyles `SelectionTree` gold toggles.

## B3. Buttons

### Teal action buttons (default)

Use this for Open / Close / Apply / Compare / Upload / header tools.

| State | Background | Border | Text |
|---|---|---|---|
| Default | `rgba(32, 67, 74, 0.85)` | `1px solid rgba(255, 255, 255, 0.25)` | `#fff4d9` |
| Hover / `:focus-visible` | `rgba(46, 96, 106, 0.98)` | `rgba(255, 255, 255, 0.42)` | `#fffaf0` |
| Active | `rgba(22, 50, 56, 0.98)` | `rgba(255, 255, 255, 0.22)` | `#f3ead0` + `inset 0 1px 3px rgba(0, 0, 0, 0.35)` |
| Disabled (generic) | keep fill, `opacity: 0.45`, `cursor: not-allowed` | | |
| Disabled (Open Diagnosis) | `#0a1014` | `rgba(255, 255, 255, 0.08)` | `#4a545c`, `opacity: 1` |

Standard size: `border-radius: 8px`, `padding: 5px 10px`, `font-size: 0.82rem`, `font-weight: 650`, `line-height: 1.2`, `white-space: nowrap`, `cursor: pointer`.

Compact size (Fold all / Unfold all, `.signal-rule-list-action`): `border-radius: 6px`, `padding: 3px 8px`, `font-size: 0.72rem`. Same teal.

Header icon buttons that sit next to Minimize / Maximize / Close are **28px** tall (Source Viewer search input is also 28px). Those window controls use `Icon` from the kit (Lucide) with `aria-label` and `title`; they do not show a visible text label.

### Icon kit (`kit/Icon.tsx`)

Map viewer action names to Lucide icons: `close`, `minimise`, `maximise`, `restore`, `detach`, `open-page`, `open-in-signal`, `search`, `back`, `forward`, `run`, `stop`, `fold`, plus tree/extractor actions (`edit`, `delete`, `upload`, `add`, `broom`, `send`, `reset`). Compact `.source-extractor-icon-btn` controls keep the label in `aria-label` / `title` only so row layout stays 26×26.

**New teal class:** add the class to both selector lists in `apps/viewer/src/styles/components/action-buttons.css` (`:hover/:focus-visible` and `:active`). Selectors use `:not(:disabled)` so disabled controls do not light up.

### Fold / unfold (gold, not teal)

22×22 square. Shared class **`.fold-toggle`**. Also `.signal-browser-toggle`, `.book-tree-toggle`, `.source-extractor-fold`, `.kb-builder-event-fold`.

| State | Background | Color |
|---|---|---|
| Default | `#1f292d` | `#f3cf79` |
| Hover / focus | `#2d3c42` | `#ffe7a8` |
| Active | `#151c1f` + inset shadow | `#e6c56a` |

Glyph is `FoldTriangle` (`apps/viewer/src/components/FoldTriangle.tsx`): 10×10 SVG, `fill: currentColor`, points **right** when collapsed and **down** when expanded. `aria-hidden`. Do not draw ASCII `>` / `v` / `-`.

Leaf folders stay clickable and use the same triangle. Do not render a dead “-” on empty folders.

Left-panel rule/diagnosis cards and Details quote chips use `.fold-toggle` + `FoldTriangle`. Leaf trace rows use an empty 22px spacer, not a no-op triangle. Chip Fold/Unfold keeps `aria-label` "Fold" / "Unfold".

**Do not show a fold triangle that does nothing.** Source Viewer section-history visits hide the triangle unless there are visible graph edits (`canUnfoldEdits`). Quotes/summary/notes render without a toggle when there is nothing to unfold.

### Run / stop (green / orange / red)

Start/stop is **not** teal. Shared classes: `.run-btn`, `.extractor-run-toggle`, `.kb-run-btn`. Default fills live on the component; **hover / focus / active are hue-matched shades** in `action-buttons.css` (do not add teal hover to these).

| Role | Class | Default | Hover / focus | Active |
|---|---|---|---|---|
| Start | `.is-start` (extractor without `.is-stop`) | `#2f7a4a` | `#3a9a5c` | `#24633b` |
| Checkpoint | `.kb-run-btn.is-checkpoint` | `#d18a2a` | `#e09a38` | `#b06e1c` |
| Stop / immediate / destructive confirm | `.is-stop`, `.is-immediate` | `#8a2b2b` | `#b03838` | `#6e2222` |

Cycle: Start Run → Stop at Checkpoint → Stop Immediately. Nested confirm “Delete and start” / “Stop Immediately” uses `.run-btn.is-stop` or `.kb-run-btn.is-immediate` inside `.extractor-modal-card`. Modal teal button hover must not win: keep the `.extractor-modal-card .run-btn.is-stop` rules after the teal lists.

### Sliding pill

Raw vs Markdown in Generated Documents / Agent Prompt: `.docs-mode-toggle` (`role="switch"`, 40×22, pill radius). Knob class `.docs-mode-toggle-knob`. `is-left` = text, `is-right` = tree/markdown. Tests assert `aria-checked`, not label copy.

### Disabled tooltips

Native `disabled` buttons do not receive hover or `title` reliably. Wrap the button in a `span` and put `title` on the wrapper.

Existing wrappers: `.signal-open-button-wrap.is-disabled`, `.kb-run-btn-wrap`.

## B4. Pane splits (sliders)

Every resizable boundary is `PaneSplit` (`apps/viewer/src/components/PaneSplit.tsx`): a `<button role="separator">` with `axis` `"horizontal"` | `"vertical"`, `aria-valuenow` 0–100, and a `data-testid`.

### Look

Defined in `signal-mode.css`:

- Track is **6px** (`.pane-split-vertical` width, `.pane-split-horizontal` height).
- Idle fill `rgba(229, 240, 247, 0.12)`.
- Hover / `.is-dragging` `rgba(122, 199, 255, 0.55)`.
- A 36×2 (or 2×36) pill in `::after` marks the grab point.
- `touch-action: none`. Cursor `ew-resize` / `ns-resize`.
- The track **fills its grid cell**: a vertical split is the full height of that cell, a horizontal split the full width. Overlay split grids have **no padding**; put padding on the panes. At ratio `0` the split sits on that body’s outer edge (left or top). The complementary pane at `0` puts the split on the other outer edge (right or bottom).

The 6px tracks are **always present** in the grid template, including when a pane ratio is 0. Collapsing a pane must not remove the splitter; the user drags it back out.

### Grid tracks

Helpers in `apps/viewer/src/utils/uiPreferences.ts`:

```ts
splitTrackTemplate(firstRatio)
// 0   → "0px 6px minmax(0, 1fr)"
// 1   → "minmax(0, 1fr) 6px 0px"
// else → "minmax(0, ${r}fr) 6px minmax(0, ${1-r}fr)"

threePaneColumnTemplate(left, right)
// always `${leftTrack} 6px ${centerTrack} 6px ${rightTrack}`
```

Ratios are **shares of leftover space after the 6px gutters**, not shares of the full viewport. Complementary `fr` tracks keep the splitter visible at 0 and 1.

Main app columns use `threePaneColumnTemplate(leftPaneRatio, rightPaneRatio)`. Nested two-pane regions use `splitTrackTemplate`.

### Drag contract (copy this)

1. `pointerdown` on the handle: `preventDefault`, store drag kind, `setPointerCapture(pointerId)`, apply the first position.
2. While dragging: live-update React state with `clampUnitRatio` (0–1). **Do not persist yet.**
3. Add window `pointermove` / `pointerup` / `pointercancel` for the drag lifetime so the pointer can leave the 6px hit target.
4. On release: `snapUnitRatio` (see below), then persist (`onLayoutCommit` / `persistLayout`).
5. While dragging, add `.is-dragging` on the overlay and set `pointer-events: none` on panes that contain iframes/PDF/heavy hit targets. Keep `pointer-events: auto` on `.pane-split`.
6. **`applyDrag` must no-op unless a drag is active.** `PaneSplit`’s `onPointerMove` fires on hover (the pointer can move across the 6px handle with no button down). Gate every live ratio write on the same `dragRef` / drag kind you set in `pointerdown` (Extract Sources and Run Progress already do this). Unguarded `onPointerMove` makes the split jitter sideways under the cursor. Window listeners added only while dragging are enough; the button `onPointerMove` is optional and still needs that gate.

Live path: `onLayoutChange`. Commit path: `onLayoutCommit`. App.tsx wires extractor and builder this way; `endSplitDrag` is the same idea for the shell.

### Snap and collapse

`SNAP_GRAPH_PANE_EDGE_RATIO = 0.08`. Snap on **release only**:

- A pane at or below 8% of its track closes to `0`.
- A pane at or above 92% opens to `1`.
- Two splits on one track snap together the same way. When the pane between them is at or below 8%, move the dragged split until that pane is `0`. The other split stays where it is.

`snapColumnLayout(left, right, dragged)` is that rule for `threePaneColumnTemplate` (the app shell, Build Knowledge Base progress, Manage Patient Context, and Diagnose Patient). A single split uses `snapUnitRatio` on its own track. Do not snap on `pointermove`.

Collapsed panes take class `is-collapsed`:

```css
visibility: hidden;
pointer-events: none;
```

Build Knowledge Base also zeros padding/border/overflow so content is not squished in a 0px track. **Unmount expensive children** when collapsed (PDF `<object>`, documents tree, chat, graph canvas, plots, left panel, builder panes, diagnosis timeline). Keep the grid track and the 6px `PaneSplit`. Extract Sources does `{!pdfCollapsed && (…)}` so a hidden PDF plugin does not keep running. The app shell does `{leftPaneRatio > 0 && <SharedLeftPanel />}` and the same for details, plots, and the graph pane.

`graph-search-chrome.is-collapsed` is the same pattern: search ratio `0` hides sources + search + results together. Ctrl+F restores `search_results_open_height_ratio` (last **non-zero** height). Writing `0` into the open-height field is a bug.

The diagnosis timeline split uses the same 8% snap **on pointerup**, clamp during drag, and unmounts `DiagnosisTimeline` at height 0. Drag the split to open it. Do not restore on click. Do not persist timeline height.

### Defaults (until prefs arrive)

| Key | Default |
|---|---|
| `left_pane_width_ratio` / `right_pane_width_ratio` | 0.2 |
| `graph_pane_height_ratio` | 1/3 |
| `search_results_height_ratio` | 0.25 |
| `extractor_left_ratio` | 0.2 |
| `extractor_pdf_ratio` | 0.34 |
| `extractor_raw_ratio` / `extractor_prompt_ratio` | 0.5 |
| `extractor_chat_ratio` | 0.28 |
| `builder_left_ratio` | 0.22 |
| `builder_right_ratio` | 0.28 |
| `patient_list_ratio` | 0.22 |
| `patient_docs_ratio` | 0.34 |
| `diagnose_picks_ratio` | 0.5 |
| `diagnose_kb_ratio` | 1/3 |
| `diagnose_signal_ratio` | 1/3 |

Do **not** persist these defaults before `uiPreferencesReady` is true. App.tsx gates `persistUi` on that flag. Writing defaults on first paint overwrites the user’s saved layout.

### Persistence

Layout is `data/generated/ui_preferences.json` plus `localStorage` key `graph-viewer.ui-preferences`.

`PUT /api/ui-preferences` only keeps fields declared on `UiPreferencesUpdate` in `src/app/models.py`. Extra keys in the JSON body are **stripped**. If you add a ratio, add it to:

1. `UiPreferences` / `normalizeUiPreferences` (`uiPreferences.ts`)
2. `UiPreferencesUpdate` (`models.py`)
3. App.tsx `persistUi` payload

Omitted keys (including `extractor_selected_source` / `extractor_selected_versions` if you drop them from a layout-only PUT) reset on the server.

**Do not persist floating-window open/size/position** unless the user explicitly asks. Pane ratios persist; Source Viewer / Motivation / Diagnosis Viewer geometry does not.

## B5. Extract Sources: nested splits (reference implementation)

Fullscreen overlay, `z-index: 80`, header + Close, body fills the rest. Copy this when a new tool needs more than one slider.

Outer body grid (`ExtractSourcesWindow.tsx`):

```
gridTemplateColumns: splitTrackTemplate(leftRatio)
gridTemplateRows:    splitTrackTemplate(1 - chatRatio)
```

That yields:

```
[ left list | 6px | center (row 1) ]
[ left list | 6px | 6px chat split ]
[ left list | 6px | chat (row 3)   ]
```

The left vertical split spans `grid-row: 1 / -1`. The chat split is **horizontal** in column 3, row 2. Chat ratio is measured from the **bottom** (`1 - (clientY - rect.top) / height`).

Center, when in literature view, nests further:

```
dual  : splitTrackTemplate(pdfRatio)     → PDF | rest
rest  : splitTrackTemplate(rawRatio)     → Raw Source | after-raw
after : splitTrackTemplate(promptRatio)  → Agent Prompt | Generated Documents
```

Collapse is **cascading**. If `pdfRatio >= 1`, the whole rest column is collapsed (`restCollapsed`), which also hides raw/prompt/docs. Compute child collapsed flags from the parent, then unmount.

```
pdfCollapsed      = pdfRatio <= 0
restCollapsed     = pdfRatio >= 1
rawCollapsed      = restCollapsed || rawRatio <= 0
afterRawCollapsed = restCollapsed || rawRatio >= 1
promptCollapsed   = afterRawCollapsed || promptRatio <= 0
docsCollapsed     = afterRawCollapsed || promptRatio >= 1
```

Each nested region has its own `ref` (`bodyRef`, `dualRef`, `restRef`, `promptRef`). `applyDrag` converts pointer position to a ratio **inside that ref’s box**, not the window.

Drag kinds: `"left" | "pdf" | "raw" | "prompt" | "chat"`. One `dragRef` at a time.

Build Knowledge Base is the same overlay chrome and the same persist-on-commit splits. Header tabs are **Select Sources**, **Build Knowledge Base**, and **Compare Knowledge Bases**. Select Sources is a full-bleed child of `.kb-builder-body` (no center padding): `threePaneColumnTemplate(listRatio, notesRatio)` with two 6px vertical `PaneSplit`s (`builder-source-list-split`, `builder-source-notes-split`). Left is the source list, center the literature viewer, right **Source Notes** (`OperatorNoteField`, auto-growing textarea, examples as placeholder). Agent Instructions and Compare Knowledge Bases fill the body (`1fr`) with no left pane. Agent Instructions **Shown to Agent** starts with a **User Instructions** fold above Prompts (same auto-growing field). Last user prompt and per-source notes persist in `ui_preferences.json` (`builder_user_prompt`, `builder_source_notes`, `builder_source_notes_ratio`). Source notes are keyed by package then version (`{ BookA: { V1: "…", V2: "…" } }`) so each edition keeps its own text. Start Run sends `user_prompt` and that nested `source_notes` map and writes them onto the new run after any continue-from copy (empty User Instructions deletes the inherited `operator_prompt.md`). Run Progress uses three tracks (graph stats, events, right pane). The right pane switches **Source Coverage** (**Write heatmap** plus **Section writes** folders `source / version / section / writes`; a cell tooltip shows that section’s title and write count, and clicking the cell unfolds that section and folds every other source, version, and section; expanded path is `path:<filename>/<version>/<index>`), **Run Costs** (usage, cumulative plot, a pie per nonempty category or document, and **Tools** as two side-by-side pies for input tokens and output tokens with each tool’s count underneath), and **Turn Context** (the same history tree, folded, with a count bar of history indexes still in the window at the selected turn, out of the indexes that existed by that turn; messages outside that window stay openable but grey; a task list rebuilt from `add_task`, `update_task`, and `complete_task` through that turn). Fold all and Unfold all sit on Run Progress and Turn Context. A runtime clock next to Stop at Checkpoint is saved when the run stops. Each turn fold and Turn Context show that call’s billed `prompt_tokens` over the maximum the agent is told: `builder_context_tokens` when that value is below the turn’s model `context_length`, otherwise the model window. A window of 256k (262,144 tokens) or less ignores the stored value. Changing Max context updates both immediately. Selecting a turn opens Turn Context. Hide unused splitters by **not rendering** them. Build Knowledge Base’s inner toolbar is Agent Instructions, Run Progress, then a compact Agent Version dropdown. The first open after the app loads has **Empty graph** already selected (builtin ECG features) so Start Run does not require Load graph first. A Max context slider sits to the left of Start Run and stays adjustable during a run (`builder-context-limit`, label `builder-context-eighths`). Its ticks are every 256k (262,144 tokens) from 256k up to the selected ontology-building model's context window, plus that window when it is not a multiple of 256k. The label shows the token count and marks the full-window tick. The default is the full window. The stored value is `builder_context_tokens` in `ui_preferences.json`; missing, invalid, and above-window values are the full window, and the next model turn reads the file. The ticks use the model window loaded when Build Knowledge Base opens. When that window is 256k or less, the slider is not rendered and the run uses the full window, ignoring any stored cap.

Diagnosis Reasoning uses the same 256k-step Max context slider (`reasoning-context-limit`, label `reasoning-context-eighths`) next to the agent picker, tied to the `diagnosis_reasoning` model, stored as `reasoning_context_tokens`. It does not share the builder slider. Hidden when that window is 256k or unknown.

Run Progress polls `GET /api/builder/runs/{id}` every 800 ms only while that run is `running` or `stopping`. `graph-stats` polls only while the overlay is open and the run is live. Those polls send a history **outline** (`history.checkpoints` with index, name, turn_count). Open 100-turn folders GET `/api/builder/history?path=&checkpoint=&from_turn=&to_turn=`. Selecting a turn GET `/api/builder/turn-context?path=&checkpoint=&turn=` (replay, not a poll). Collapsed folders drop their bodies. The grouping is checkpoint → Turns 0–99 → Turn N (thoughts, tool calls, and results in that turn). A tool menu on Run Progress and on Turn Context keeps only the selected tool’s calls and results; × clears it. In Turn Context the grey rows of that tool are the ones whose contents were offloaded. The outline’s `tools` map is the tool name to the turns that used it. Assistant text on that model turn (including text on the same message as `tool_calls`) is a yellow **thought** chip titled Thought; tools in one batch have no inter-tool thought. Empty model content and index-only `[#n]` / `[#n offloaded thought]` stubs are omitted. An unnamed in-progress span is **Current** until a checkpoint names it. The history pane does not auto-scroll; `overflow-anchor: none` keeps the scrollbar where the operator left it. Loading a graph uses that path’s `graph-stats` history, not a leftover live `run` object. Graph statistics lists the run’s selected source editions below the table as `Name (V1)` (`selected_sources` from `source_selection.json`, else `source_catalog.json`). Checkpoint graphs read the parent run’s selection. A new run writes `Graph.graphml` (builtin ECG nodes on an empty start) and the other continuation files before the agent process starts, so those polls have a file to read. Closing the overlay does not stop a live agent. Stopping the API, killing the API process, or reloading/closing the browser page aborts the agent immediately: work since the last checkpoint is dropped, the run is marked `stopped`, and Load graph then Start Run continues from that checkpoint. Idle overlays must not keep polling a finished or abandoned run.

**Compare report** (`.builder-compare-panel`): after a successful compare, three cards — Diagnoses, Rules, Qualifiers — with node-type accent hairlines. There is **no overall score**. Teal only on **Compare graphs** (`.builder-compare-run`). Chart bars keep series colors. Disabled Compare uses a wrap `title` on `.builder-compare-run-wrap`. Idle state shows the hint and hides empty charts.

### Patient context

Same overlay chrome (`patient-context.css`, z-index 80). **Manage Patient Context** opens from Home. The left panel’s **Patient** row keeps the open line `patient · recording`, then `Sampling: … Hz`.

The body is three columns — patients, context documents, signals — with two vertical `PaneSplit`s that fill that body (full height, no extra padding on the grid). `patient_list_ratio` (default 0.22) is the left Patients track; `patient_docs_ratio` (default 0.34) is the right Signals track; documents take the leftover center. Those ratios persist on mouseup through `snapColumnLayout`, so each split snaps to the outer edge and to the other split. Every patient is a user patient (LUDB, STAFF III, PTB-XL sit with the rest). An empty document list shows “No context documents”. Patients, recordings, patient-owned documents, and per-signal context use the same pencil, trash, and add icon buttons as Extract Sources versions (`.source-extractor-icon-btn`, 26×26). Pencil opens a rename `.extractor-modal`; trash opens a delete warning in that same modal. Recordings in this panel have no cache-deletion button. Delineation belongs to the signal and strategy, and rule snapshots are cleared from Diagnose Patient.

Context documents are a clickable name list above one preview. The preview grows to the document height (`overflow: visible`; PDFs use a `70vh` box). The column pane (`.patient-context-pane`) is the scroller.

A patient is a list of pointers (`signal_ids` and document links), not a copy of the recording bytes. Each recording lives at `uploaded/<patient>/<signal>/{signal.npy,label.json,context.txt}`. Patient-wide notes stay under `documents/`. Per-signal `context.txt` is extra text for that recording. Ctrl+F and Ctrl+Shift+F do nothing while this overlay is open.

**Signals** are dataset folders of recordings. Each recording is a `SelectionTree` folder: the gold triangle expands; the name selects the recording. When that recording has a `context` file, a `context` child appears; clicking it previews the text in the center pane with the same edit / revert pill as patient documents. When it has none, expand shows “No signal context” and **Add context** (`icon: "add"`) opens an `.extractor-modal` file picker (`.txt` / `.md` / `.pdf`). Trash on the context child deletes the file.

Patient-owned documents and signal context use the same `.docs-mode-toggle` pill and `.raw-source-refresh` button as Agent Prompt. The pill’s left side edits, the right side shows the document, Ctrl+S saves while the editor is focused, and the arrow restores the uploaded file. A PDF edit changes the text extract; the PDF bytes stay as uploaded.

**Upload signal** opens a dialog above the overlay. The signal (`.npy`) and the label (`.json`) are chosen with separate pickers, so they can come from different folders. A third **Context** picker is optional. Confirm stays disabled until a signal and a label are chosen. Escape closes that dialog before the overlay. Submitting closes the dialog, then the upload report opens above the overlay.

### Home

Fullscreen overlay (`home-screen.css`, z-index 80). The app **opens on Home**. The unified shell stays empty (Knowledge Base / Patient **None**) until **Diagnose Patient → Accept** sets a graph and signal. A **Home** button at the top-left of the left panel reopens it after that.

The header holds five buttons in pipeline order: **Select LLM Provider**, **Extract Sources**, **Build Knowledge Base**, **Manage Patient Context**, and **Diagnose Patient**. Each opens a fullscreen tool on top of Home. Escape in one of those tools closes only that tool, so Home is showing again. Escape on Home does not open the diagnosis shell. **Continue diagnosis** (`continue-diagnosis`) is enabled only after Accept, while that knowledge-base file is unchanged (`title` “Diagnose a patient first.” when it is disabled). Accept is the way into the shell. Last graph/signal in preferences are not auto-loaded on startup. Diagnose Patient restores its last knowledge base, patient, and signal from `diagnose_graph_path`, `diagnose_patient_id`, and `diagnose_signal_id` in `ui_preferences.json`.

**Select LLM Provider** (`SelectLlmProviderWindow`) is the former Home body. Overlay chrome matches Diagnose Patient (`home-screen.css`). The body is LLM setup (`LlmSettingsPanel`, `#182228` cards). Provider is exclusive **OpenRouter** / **Local GPU**. OpenRouter lists `GET {API_BASE}/models` with name, id, context, $/M input and output, modalities, tokenizer, and description. Local GPU uses an OpenAI-compatible base URL (Ollama `http://127.0.0.1:11434/v1`, LM Studio `1234`, llama.cpp `8080`, vLLM `8000` if that port is free), optional API key (Ollama ignores it; send `ollama`), and **Fetch models**. A refused local catalog shows `.home-llm-notice` (`#241414`, red hairline) with a title, short cause, and numbered steps (start Ollama / LM Studio / llama.cpp / vLLM, fix `/v1`, Fetch models) instead of a raw WinError 502. Each independent LLM use has its own model dropdown, rendered from the backend `USE_CASES` registry: Source table of contents, Source transcription, Source vision (figures/tables), Extractor prompt editor, Build Knowledge Base, Diagnosis Reasoning, Reasoning judge (evaluation), Diagnose Patient, Compare diagnoses. Each card shows a one-line description of that use. Use-case pickers are searchable comboboxes (`.home-combobox`); starred catalog models (gold `.home-model-star`, FoldTriangle-sized 10×10 on 22×22 `#1f292d`) sit in a Favorites group at the top of every list, including vision. Picking a use-case model, starring a favorite, or changing provider/local connection writes `llm` in `data/generated/ui_preferences.json` immediately (no Save button). OpenRouter `API_KEY` stays in `.env`.

**Diagnose Patient** stays disabled until `list_graphs` has at least one knowledge base. The disabled button sits in a span whose title is “Build a knowledge base first.”

The left panel keeps **Open Knowledge Base** (the renamed Open graph button) and the active knowledge base path. It no longer has Extract Sources, Build Knowledge Base, or Select Patient Context.

Ctrl+F and Ctrl+Shift+F do nothing while Home, Select LLM Provider, or Diagnose Patient is open.

### Diagnose Patient

Same overlay chrome, opened from Home and painted on top of it. Clinician and Developer Mode show the same panel. Escape returns to Home (a nested picker or overwrite dialog closes first). The header is one row: the **Diagnose Patient** title, a green **Accept** button (`kb-run-btn is-start`, the same class as Build Knowledge Base **Start Run**), and **Close**. Every button has a `title` tooltip.

A compact button opens a popup for choosing a patient and a signal. The active knowledge base name is read-only (Select Knowledge Base owns it). Context is edited only in Manage Patient Context.

The body is three columns with two vertical `PaneSplit`s (`diagnose-context-split`, `diagnose-results-split`). Left is `.patient-context-pane` for choosing a context document. Middle is the chosen context, read-only. Right is `.diagnose-patient-results`, a vertically scrollable list with **Extract Context from Documents** at the top. `diagnose_kb_ratio` and `diagnose_signal_ratio` (default 1/3 each) persist on mouseup through `snapColumnLayout`, so each split snaps to the outer edge and to the other split. Unknown split keys (including the old `diagnose_picks_ratio`) fall back to those defaults so a saved layout still opens. When a column is collapsed, its contents unmount; both 6px tracks stay. Snap on release (8%).

Patient and Signal are sticky radios in the picker. Click selects. Clicking the already-selected row does nothing. Changing patient keeps the current signal when that signal still belongs to the new patient. Signal uses `SelectionTree` (dataset folders). Diagnose Patient does not show rename or delete on those rows. Once a knowledge base and a patient are selected, a signal row shows a broom labeled “Clear rule cache” (`diagnose-clear-rule-cache-{signalId}`) only in Developer Mode when that triple has a rule pickle. Clinician Mode shows no cache wording or controls. Context documents stay available for the selected patient whether or not a signal is selected. The list is patient-wide notes plus the selected recording’s `context` file when it exists. Clicking a name shows that document in the middle pane and clicking it again hides the preview. PDFs use the same `<object>` preview as Manage Patient Context.

**Extract Context from Documents** asks the model to fill leaf Patient nodes from those documents. Formula Patient nodes are computed later and are not assigned. The rows can be edited. When there is no result yet, the right pane says a run is needed instead of showing an empty list. Results are those for the active knowledge base (keyed by KB id) and the current context (editing context in Manage Patient Context deletes them). **Accept** (`type="submit"`) writes those rows to the assignment cache, then closes Home and this panel and loads that knowledge base and signal in the main window (Ordered Diagnosis, signal plots, graph). Enter submits Accept when it is enabled. Accepted values go out with evaluation. Recording files are not rewritten.

Changing the patient or signal loads cached Patient values for the active knowledge base and that pair, or clears the rows when there is none. Extract does not run by itself. The first **Extract Context from Documents** has no popup. Clicking it again when a cache (or current rows) exists opens a nested overwrite confirm (`.extractor-modal` inside the overlay, own `useEscapeToClose` so Escape closes the dialog first). The dialog is informational (teal Cancel / Overwrite). Confirming calls the model again and replaces the cache. A knowledge base with no leaf Patient nodes can still be accepted.

## B6. Overlays vs floating windows

### Fullscreen overlay (Extract Sources, Build Knowledge Base, Diagnosis Reasoning, Manage Patient Context, Home, Select LLM Provider, Diagnose Patient)

- `position: fixed; inset: 0; z-index: 80`
- Column flex: header (title + Close) then `flex: 1; min-height: 0` body
- Header padding `10px 14px`, title `1.05rem`
- Independent of the three-pane shell; covers left/center/right
- Close with header button **and** Escape
- Nested dialogs (version locked, add-version, missing raw, save error) register their own `useEscapeToClose` so Esc closes the dialog first
- `.extractor-modal-card` is a column flex with 12px gap. Title, field, and `.extractor-modal-actions` stack; Save / Cancel sit below the input, not beside it.

### Floating window (`FloatingWindow`)

Chrome only (drag, resize, min/max, close, header slots). Used by Source Viewer, Diagnosis Viewer, and embedded literature panes. MotivationWindow stays custom.

| Prop | Meaning |
|---|---|
| `maximizeMode` | `"center"` (between the vertical splits; default) or `"leftPane"` (Ordered Diagnosis column) |
| `maximizeRequestToken` | increment to maximize **even if already open or minimized** |
| `expandRequestToken` | unminimize only; restores `previousRect` |
| `openMaximized` | maximize on closed → open |
| `embedded` | skip positioning, skip Esc-to-close; fills a parent pane (`LiteraturePreviewPane`) |
| `maximizedLeftInset` / `maximizedRightInset` | see next section |

Default min size 420×320; minimized 380×60. Header is the drag handle (`cursor: move`). Search in the header is 20px after the title.

### Literature tree (`LiteratureTree`)

Folder tree + search live in `apps/viewer/src/components/literature/LiteratureTree.tsx` (`book-tree-*` classes). Do not use `SelectionTree` for literature.

```
FloatingWindow     chrome
LiteratureTree     folders, search, auto-expand matches, click-to-center
SourceViewer       FloatingWindow + LiteratureTree + section history + linked nodes
LiteraturePreviewPane   LiteratureTree in a pane (compare on, history off)
DiagnosisViewer    FloatingWindow + report body
```

Search and the displayed tree share one id space (`sectionNodeId` of rendered sections). Typing a query opens ancestor folders of hits. Clicking a result closes the result popover and `centerElementInScroller`s that mark inside `.book-tree-scroll` (query scoped to that scroller). Bind Ctrl+F with `searchFocusRequestToken` / `searchHotkeyEnabled`; bind open-from-link with `focusRequestToken` + `targetSourceId`. Embedded panes set `flex: 1; min-height: 0` so the tree can scroll. Section-history graph-write buttons (`.book-reasoning-visit-write`) click-focus the graph node, double-click pin it as fold root, and middle-click run the same `children:` search as a graph node.

### Maximized windows vs the 6px splits

`threePaneColumnTemplate` always includes two 6px gutters. A maximized window that uses `viewportWidth * paneRatio` **covers those gutters**.

Use `maximizedInsetBesidePane(paneRatio, viewportWidth)` in `windowGeometry.ts`:

```
leftover = viewportWidth − 2×6px
paneWidth = leftover × ratio
inset = paneWidth + 6px split + 4px gap
```

App.tsx computes those insets once and passes them to Source Viewer (and Motivation if it is maximized in the center). `PANE_SPLIT_WIDTH_PX = 6`, `MAXIMIZED_WINDOW_SPLIT_GAP_PX = 4`.

**Source Viewer** uses `maximizeMode="center"`: it sits in the middle column, 4px past each vertical split.

**Diagnosis Viewer** uses `maximizeMode="leftPane"`: it fills the Ordered Diagnosis column (`computeLeftPaneMaximizedRect`). Pass `paneTrackWidth(leftRatio, viewportWidth)` as `leftPaneWidth` (leftover after the two 6px gutters, not `viewportWidth * ratio`). The helper subtracts the same **4px** gap so the window stops short of `.pane-split-vertical` on the right. x stays 0.

Do not cover the 6px sliders with either window.

## B7. Plot zoom overlay

Middle-panel `SignalPlots` and Diagnosis Viewer `ReportBeatPlot` share the same zoom preview:

- Helpers: `apps/viewer/src/utils/signalPlotZoom.ts` (`resolvePlotZoomMode`, `buildPlotZoomPreview`, `pointerToSvgCoordinates`)
- Overlay: `apps/viewer/src/components/signal/SignalZoomOverlay.tsx`

Horizontal, vertical, and diagonal drags all shade **only the area outside the selection** (`.signal-zoom-mask`) and draw dashed `.signal-zoom-guide` boundaries. The interior of the selection has no fill. Do not reintroduce an inner colored box (the old `.signal-zoom-box` purple fill).

Ground-truth markers in `ReportBeatPlot` use the same group outline colors as `SignalPlots` (`delineationGroupColor` in `apps/viewer/src/utils/delineationMarkers.ts`): P `#1874cd`, QRS `#dc2626`, T `#f97316`. CSS `.signal-delineation-marker--gt` is fill-none + `stroke: currentColor`. Shift-drag pans the beat plot live; zoom still applies on release after the overlay preview.

## B8. Escape

Shared hook: `apps/viewer/src/hooks/useEscapeToClose.ts`.

- Module-level **stack** + one capture-phase `window` keydown listener.
- Topmost enabled handler runs; it `preventDefault` + `stopPropagation` + `stopImmediatePropagation`.
- Works while focus is in an input.
- Call `useEscapeToClose(open && !embedded, onClose)` on every popup. Overlay windows register this even before an early `if (!open) return null`.
- Nested confirms (reasoning replace, builder stop-immediate, extractor version dialog) push a **second** handler so Esc closes the dialog first. Keep the overlay handler registered; register the confirm handler later so it sits on top of the stack.
- `FloatingWindow` already closes on Esc. Do not also call `useEscapeToClose` inside Source Viewer.

Nested extractor dialogs push their own handler. App.tsx also listens in bubble phase as a backstop (closes overlays, then pins). Capture-phase stack is supposed to swallow first.

Graph pane Esc (when no popup is open), handled in `GraphMainPane` with `stopImmediatePropagation`:

1. If a node/edge is selected → same as clicking empty canvas (`onCanvasClick` + `onDismissSelection`). Clears pin/overlays; does **not** re-select the diagnosis.
2. If nothing is selected → clear the search box, blur, collapse search chrome to ratio `0` (keep `search_results_open_height_ratio`).

Esc means “I do not want this selection; show the graph.”

## B9. Foldered selection lists

Use **`SelectionTree`** (`apps/viewer/src/components/SelectionTree.tsx`, styles `selection-tree.css`) for every item list that groups entries under foldable folders. Do not add another folder widget, a hand-rolled `FoldTriangle` list, or a second indent/hover scheme.

Call sites:

- Manage Patient Context → Signals (`itemsFromDatasets` in `patientSignals.ts`)
- Diagnose Patient → Knowledge Base (`itemsFromPaths`) and Signal (`itemsFromDatasets`)
- Build Knowledge Base → Run Progress → Load graph (`GraphBrowserDialog`: dialog chrome + `SelectionTree`; **Empty graph** is a leading tree item, not a sibling button)
- Build Knowledge Base → Compare Knowledge Bases → Compare graphs (two `SelectionTree`s, Graph A / Graph B)
- Left panel **Open Knowledge Base** (`GraphBrowserDialog`)

Build `SelectionTreeItem[]` with `itemsFromPaths` (graph/file paths), `itemsFromDatasets` (patient recordings), or a hand-built array. Memoize `items` so drag-resize does not reset `expandedKeys`. Optional `content` (ReactNode) replaces the default label text when a row needs extra chrome; keep `label` as the accessible name. Optional `actions` (`edit` / `delete` / `broom` / `add`) sit on the leaf or on a selectable folder. Folders may carry a `value`: the gold triangle expands; the name button selects. `testIdPrefix` plus `-file-` / `-folder-` / `-toggle-` is the default test id pattern.

Gold folder toggles are `FolderToggle` (`.signal-browser-toggle` + `FoldTriangle`). Selected leaf and selectable-folder text is `#f3cf79` / weight 700. Nested indent: **5px left, 2px right** on `.signal-browser-children` (and `.book-tree-content` for LiteratureTree). Outer list padding is **16px** left and right. Do not “fix” the scrollbar gap by changing nested indent. `selection-tree.css` is imported last so gold toggles beat extractor/builder teal.

LiteratureTree keeps `book-tree-*` classes for literature navigation. Flat radio lists (Diagnose Patient patients, document names) stay buttons, not a tree.

Dialogs that host a tree (`.signal-browser-dialog`) use `padding: 14px 0 0` so the scrollbar hugs the right edge; header padding is on the header, not the dialog.

## B10. Node type colors

`apps/viewer/src/constants.ts` — used by the graph, left-panel chips, and search hits.

| Type | Hex |
|---|---|
| Rule | `#096abe` |
| ECG | `#43A047` |
| Patient | `#F9A825` |
| Diagnosis | `#E53935` |
| Qualifier | `#30cadf` |

`nodeTypeColor()` dims active fills by 0.2. Inactive fills dim another 0.2 (Qualifier 0.3). Inactive rows are labeled `(inactive)`.

Left-panel formula chips: default yellow `#ffdca4`; true spans `#7af5a2`; false `#ff8f8f`. Inactive-card CSS must not force the whole formula yellow — inner `.signal-formula-true` / `.signal-formula-false` have to win (see `signal-mode.css`). Formula text is colored from each clause’s own child values.

Child value lists and heartbeat areas take their color from the parent formula, top-down. Green `#7af5a2` means the parent accepted that beat, or a Patient value matches the clauses that name it. Red `#ff8f8f` means the parent rejected that beat, or a Patient value does not match. Gray `#9aa6b2` means the beat is missing, or the Patient value is unavailable. Unavailable stays gray because more context could still make that value true. A Patient card can show a formula and children. Its value may be one item or a list. That list is not tied to plot indexes and does not call plot hover. An ECG value list follows the parent formula’s per-beat verdict, and hovering that list paints the same colors on the heartbeat areas. A formula card that lists both values and heartbeats wraps those two lists in one outlined div. Hover and click for the heartbeat areas apply only inside that div. Clicking one child value chip while that parent selection is on clears the parent outline and leaves the other children selected on their own. Index lists stay their own outlined targets. Heartbeat fills and vertical dotted index guides draw together when both are chosen: the fills stay translucent and the guides stay opaque.

## B11. Graph-pane drawers

Node Size and Legend live **inside the graph pane** (`layout/floating.css` `.graph-side-drawer`), so the horizontal splitter clips them. They vanish when the graph track is 0.

Right-edge drawer: handle `>` stows flush (`is-stowed`, body width 0); `<` expands. Collapse is independent per drawer. Do not position these over the whole app.

## B12. Shell behavior new panels must respect

- Left column (Home, Knowledge Base, Patient, Ordered Diagnosis) is **one scroll**. There is no horizontal splitter inside it. The only left-panel slider is the vertical shell split. Select LLM Provider, Extract Sources, Build Knowledge Base, and Manage Patient Context open from Home.
- Delineation Strategy sits to the right of `.signal-lock-toolbar-scroll` (`DelineationStrategyBox`), height fitted to its controls: `Main` dropdown, then `Compare to` plus a vertical swap arrow, then the compare dropdown. The compare list omits the main strategy. Selecting a compare strategy starts comparison; × to the right of that dropdown empties it and stops comparison.
- Collapse graph-to-zero hides the timeline with the graph. Drag-to-bottom hides plots. Do not persist “open” for Diagnosis Viewer / Source Viewer unless asked.
- Rule cards start folded. Diagnoses are hidden by default. Clicking a diagnosis or rule title focuses the graph; only the fold triangle unfolds that card. Those titles show GraphML `Name` (API `label`), not the snake_case id.
- Do not add a Diagnosis-timeline toolbar button.
- `SHOW_REASONING_AGENT_TOGGLE` is false; do not resurface that checkbox.

## B13. Checklist for a new panel or window

1. **Chrome.** Fullscreen tool → extractor/builder overlay (fixed inset, header, Close, z-index 80). Inspectable document → `FloatingWindow`. Dialog on top of an overlay → `.extractor-modal` card + own Esc handler.
2. **Buttons.** Teal action class + both `action-buttons.css` lists. Fold controls use `FoldTriangle` + gold toggle. Start/stop uses green/red. No control that does nothing.
3. **Splits.** `PaneSplit` + `splitTrackTemplate` / `threePaneColumnTemplate`. Pointer capture. Clamp live, snap at 8% on release (outer edge, and the neighboring split when two splits share a track), persist only on commit. Always keep the 6px track. `is-collapsed` + unmount heavy children. Disable pane pointer-events while dragging if the pane has an iframe/PDF. `applyDrag` must ignore `pointermove` until `pointerdown` has set the drag kind, or hover jitters the split.
4. **Prefs.** New ratio keys on `UiPreferences`, `UiPreferencesUpdate`, and `persistUi`. Gate writes on `uiPreferencesReady`.
5. **Maximize.** Center windows (Source Viewer): `maximizedInsetBesidePane` on both sides. Left-pane windows (Diagnosis Viewer): `paneTrackWidth` + `computeLeftPaneMaximizedRect`, which keeps the same 4px gap before the vertical split. Do not use `viewportWidth * paneRatio` as a width or inset.
6. **Esc.** `useEscapeToClose(open && !embedded, onClose)`. Nested dialogs push their own handler.
7. **Trees.** Foldered pickers use `SelectionTree` only (`selection-tree.css`, 5px/2px nested indent, gold `FolderToggle`). LiteratureTree keeps `book-tree-*` classes. Do not invent a third tree.
8. **Selectors.** Overlay teal uses `> button`, never a descendant selector that would restyle trees. Rule-list teal needs `.signal-rule-list .signal-open-button`.
9. **Disabled.** Wrapper `span` with `title` if the native button is `disabled`.
10. **Tests.** Pointer-drag tests prefer `mouseDown`/`mouseMove`/`mouseUp` with `clientX` in jsdom. Assert `data-testid` on every new `PaneSplit`.

---

# Part C — Graph canvas interactions

The canvas view of a KB (formerly `UX_SPEC.md`).

- Left: vis-network graph canvas
- Right: collapsible details panel
- Top-left: search panel with search and clear actions
- Top-right: legend panel

Interactions:
- Click node: show all node fields and attrs in details (does not change diagnosis or left-panel selection)
- Middle-click node: reveal that node's incoming children (`children:` search + unfold)
- Double-click node: pin the node as fold root without hiding currently visible nodes
- Right-click node: fold the node (hide expanded children)
- Click a colored counter segment: add that category of direct children as folded nodes
- Click edge: show all edge fields and attrs in details
- Left-panel or search selection: show the selected node and a counter of its direct children only
- Left-panel diagnosis or rule title click: focus the node in the graph without unfolding the card; only the fold triangle unfolds it
- Left-panel click on the already pinned card (diagnosis, rule, trace, Patient, or Qualifier): same as Clear pinned trace highlight
- Search: case-insensitive substring on node id and label
- Search result click: reveal or focus the node (same as left-panel selection)
- Search result middle-click: same as middle-click on the graph node (select children)
- Search result double-click: same as double-click on the graph node (pin)
- Source Viewer graph-write node button click: focus that node
- Source Viewer graph-write node button double-click: same as double-click on the graph node (pin)
- Source Viewer graph-write node button middle-click: same as middle-click on the graph node (select children)
- Source chip click: highlight nodes from source_to_nodes[sourceId]
- Clear: restore original visual styles

Visual rules:
- Node color by node type
- Edge dash pattern by relation
- Edge color follows source node type
- Folded nodes show a segmented child-count placeholder instead of descendants
- Unknown attributes always rendered in details

---

# Part D — Gating: functionable UI

(Formerly `design_principles/FUNCTIONABLE_UI.md`.)

A screen should only be reachable when the work behind it can succeed. If a button can be clicked in a state the next step cannot handle, the bug belongs to the flow, not to a later error message.

Make the invalid state unreachable. The control that establishes the preconditions is the only way into the next screen. Escape, a side panel, and a finished background run do not skip that control.

## D1. Diagnosis session

The diagnosis shell shows rules for one patient, one knowledge base, one signal, and one delineation strategy. Those four, plus the Patient-node values, decide the math.

- **Accept** in Diagnose Patient is the way in. It selects the four, stores the current stretch, and only then reveals the shell.
- **Escape on Home does nothing.** It does not open the shell. **Continue diagnosis** is shown only after Accept, and only while that knowledge-base file is still the one Accept calculated.
- **Open Knowledge Base** highlights a graph in Diagnose Patient. It does not replace the session. Manage Patient Context keeps its own signal highlight and does not replace the session signal.
- **Apply Diagnosis Reasoning** stays disabled while rules are loading, while this stretch is not stored, and while the knowledge-base file has changed. The loading state ends only after the stretch is stored.
- A finished Knowledge Base Builder run refreshes the graph list in Diagnose Patient. The new graph is used only after it is selected there and accepted. The open session is left as it was.

## D2. Caches follow the same doors

Delineation is one file per signal and delineation strategy. A new time range appends the uncovered stretch. Changing strategy switches files.

Rules are one file per patient, knowledge base, signal, and delineation strategy. Delineation is updated or switched first. The rule file is then read or appended for that same stretch. Sliding back to a stretch already in the file does not calculate it again. Changing strategy switches rule files. Accept deletes those files when the Patient-node values or the graph file changed, because the math changed, and then stores the current stretch.

A read does not blank a file because a later check failed. The screen that would have needed the missing stretch is not offered.

## D3. When something new appears

A new graph, a new recording, or a new patient value is a choice in the screen that owns that choice. The rest of the app waits until that screen confirms the choice. Do not hot-swap the session underneath a panel that already passed its gate.

## D4. Evaluation and live sessions

- A test opened from the Evaluation page is a diagnosis session with its own patient, KB, recording and strategy. Opening it does not replace a clinician session, and Esc returns to the Evaluation page.
- **Run reasoning** follows the same gate as Apply Diagnosis Reasoning: disabled while rules load, while the stretch is not stored, and while the KB file has changed. Diagnosis Reasoning's Max context slider (same 256k ticks as Build Knowledge Base) sits with the agent dropdown; a change applies on the next model turn.
- A live session is a session whose recording grows. New samples are offered to the diagnosis view by the live session itself; they do not hot-swap any other open session.
