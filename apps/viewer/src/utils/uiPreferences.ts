import {
  migrateLegacyScreenStores,
  parseScreenStates,
  type ScreenState,
} from "../appHistory";
import { normalizeWikiDockLayoutSnapshot, parseWikiDockLayouts } from "../components/wiki/wikiDockLayout";
import { parseWikiTabStores, type WikiTabState } from "../components/wiki/wikiTabs";
import {
  normalizeSignalIconScale,
  type SignalIconScale,
} from "../components/signal/signalIconScale";

export type { SignalIconScale };

export const DEFAULT_GRAPH_PANE_HEIGHT_RATIO = 1 / 3;
/** Height used when a report link reveals a collapsed details or plots pane. */
export const REVEAL_GRAPH_PANE_HEIGHT_RATIO = 0.5;
export const DEFAULT_LEFT_PANE_WIDTH_RATIO = 0.2;
export const DEFAULT_RIGHT_PANE_WIDTH_RATIO = 0.2;
export const DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO = 0.25;
export const DEFAULT_EXTRACTOR_LEFT_RATIO = 0.2;
export const DEFAULT_EXTRACTOR_PDF_RATIO = 0.34;
export const DEFAULT_EXTRACTOR_RAW_RATIO = 0.5;
export const DEFAULT_EXTRACTOR_PROMPT_RATIO = 0.5;
export const DEFAULT_EXTRACTOR_CHAT_RATIO = 0.28;
export const DEFAULT_BUILDER_LEFT_RATIO = 0.22;
export const DEFAULT_BUILDER_RIGHT_RATIO = 0.28;
export const DEFAULT_BUILDER_COMPARE_LEFT_RATIO = 0.2;
export const DEFAULT_BUILDER_COMPARE_RIGHT_RATIO = 0.2;
export const DEFAULT_BUILDER_SOURCE_RATIO = 0.52;
export const DEFAULT_BUILDER_SOURCE_LIST_RATIO = 0.34;
export const DEFAULT_BUILDER_SOURCE_NOTES_RATIO = 0.28;
export const DEFAULT_PATIENT_LIST_RATIO = 0.22;
export const DEFAULT_PATIENT_DOCS_RATIO = 0.34;
export const DEFAULT_DIAGNOSE_PICKS_RATIO = 0.5;
export const DEFAULT_DIAGNOSE_KB_RATIO = 1 / 3;
export const DEFAULT_DIAGNOSE_SIGNAL_RATIO = 1 / 3;
export const MIN_GRAPH_PANE_HEIGHT_RATIO = 0;
export const MAX_GRAPH_PANE_HEIGHT_RATIO = 1;
export const SNAP_GRAPH_PANE_EDGE_RATIO = 0.08;
/** One Max context step. 256 × 1024 tokens. A window this size or smaller hides the slider. */
export const CONTEXT_STEP_TOKENS = 262_144;

/** Per-package, per-version operator notes for Build Knowledge Base source selection. */
export type BuilderSourceNotes = Record<string, Record<string, string>>;

export type UiPreferences = {
  /** Share of the center column given to the top pane (details). */
  graph_pane_height_ratio: number;
  left_pane_width_ratio: number;
  right_pane_width_ratio: number;
  /** Share of the graph pane given to sources, search, and results. 0 hides that chrome. */
  search_results_height_ratio: number;
  /** Last non-zero search chrome height, used by Ctrl+F after the split is collapsed. */
  search_results_open_height_ratio: number;
  reasoning_agent?: boolean;
  /** Case-session Run button: a listed reasoning package, empty until chosen. */
  case_session_reasoning_agent?: CaseSessionReasoningAgent;
  /** True only after a pick in the agent picker. A missing flag is not chosen. */
  case_session_reasoning_agent_chosen?: boolean;
  last_graph_path?: string;
  last_signal_id?: string;
  last_delineation_strategy?: string;
  /** Saved delineator is ignored unless this matches the current switch. */
  delineation_pref_epoch?: string;
  /** Delineation marker and label scale in the signal strip viewer. */
  signal_icon_scale: SignalIconScale;
  extractor_left_ratio?: number;
  extractor_pdf_ratio?: number;
  extractor_raw_ratio?: number;
  extractor_prompt_ratio?: number;
  extractor_chat_ratio?: number;
  extractor_selected_source?: string;
  extractor_selected_versions?: Record<string, string>;
  builder_left_ratio?: number;
  builder_right_ratio?: number;
  builder_compare_left_ratio?: number;
  builder_compare_right_ratio?: number;
  builder_source_ratio?: number;
  builder_source_list_ratio?: number;
  builder_source_notes_ratio?: number;
  builder_selected_source?: string;
  builder_selected_versions?: Record<string, string>;
  builder_enabled_sources?: string[];
  builder_user_prompt?: string;
  /**
   * Token cap for the knowledge-base builder. Null is the model's full window.
   * A model window of 256k or less ignores this value.
   */
  builder_context_tokens: number | null;
  /**
   * Token cap for the diagnosis-reasoning agent. Independent of the builder.
   * Null is the diagnosis_reasoning model's full window.
   */
  reasoning_context_tokens: number | null;
  builder_source_notes?: BuilderSourceNotes;
  patient_list_ratio?: number;
  patient_docs_ratio?: number;
  diagnose_picks_ratio?: number;
  diagnose_kb_ratio?: number;
  diagnose_signal_ratio?: number;
  diagnose_graph_path?: string;
  diagnose_patient_id?: string;
  diagnose_signal_id?: string;
  /** Selected split version per dataset (STA-275 fills the selector; STA-273 reads it for Results markers). */
  evaluation_splits?: Record<string, string | null>;
  /** Latest ScreenState per wiki case. Replaces wiki_tab_stores + wiki_dock_layouts. */
  screen_states?: Record<string, ScreenState>;
  /** Dockview layout snapshots keyed by wiki case store key. Legacy; migrated into screen_states. */
  wiki_dock_layouts?: Record<string, Record<string, unknown>>;
  /** Case-independent default wiki dock layout (registry panel kinds only). */
  wiki_dock_default_layout?: Record<string, unknown>;
  /** Open wiki tabs keyed by wiki case store key. Legacy; migrated into screen_states. */
  wiki_tab_stores?: Record<string, WikiTabState>;
};

export const DELINEATION_PREF_EPOCH = "sta366-openecg";

export const UI_PREFERENCES_STORAGE_KEY = "graph-viewer.ui-preferences";

export const CASE_SESSION_REASONING_AGENT_DEFAULT = "V10" as const;

export type CaseSessionReasoningAgent = string;

export function normalizeCaseSessionReasoningAgent(value: unknown): CaseSessionReasoningAgent {
  const text = typeof value === "string" ? value.trim() : "";
  if (!text) {
    return "";
  }
  if (/^V\d+$/.test(text)) {
    return text;
  }
  return CASE_SESSION_REASONING_AGENT_DEFAULT;
}

export type ColumnDragSide = "left" | "right";

function asFiniteNumber(value: unknown, fallback: number): number {
  if (value === null || value === undefined || value === "") {
    return fallback;
  }
  const ratio = typeof value === "number" ? value : Number(value);
  return Number.isFinite(ratio) ? ratio : fallback;
}

export function clampUnitRatio(value: unknown, fallback = 0): number {
  const ratio = asFiniteNumber(value, fallback);
  return Math.min(1, Math.max(0, ratio));
}

export function clampGraphPaneHeightRatio(value: unknown): number {
  const ratio = asFiniteNumber(value, DEFAULT_GRAPH_PANE_HEIGHT_RATIO);
  if (!Number.isFinite(ratio)) {
    return DEFAULT_GRAPH_PANE_HEIGHT_RATIO;
  }
  return Math.min(MAX_GRAPH_PANE_HEIGHT_RATIO, Math.max(MIN_GRAPH_PANE_HEIGHT_RATIO, ratio));
}

export function snapUnitRatio(value: unknown, fallback = 0): number {
  const ratio = clampUnitRatio(value, fallback);
  if (ratio <= SNAP_GRAPH_PANE_EDGE_RATIO) {
    return 0;
  }
  if (ratio >= 1 - SNAP_GRAPH_PANE_EDGE_RATIO) {
    return 1;
  }
  return ratio;
}

export function snapGraphPaneHeightRatio(value: unknown): number {
  return snapUnitRatio(value, DEFAULT_GRAPH_PANE_HEIGHT_RATIO);
}

export function clampSearchResultsHeightRatio(value: unknown): number {
  return clampUnitRatio(value, DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO);
}

export function snapSearchResultsHeightRatio(value: unknown): number {
  return snapUnitRatio(value, DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO);
}

export function snapSearchResultsOpenHeightRatio(value: unknown): number {
  const snapped = snapSearchResultsHeightRatio(value);
  return snapped > 0 ? snapped : DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO;
}

export function clampLeftWidth(left: number, right: number): number {
  const safeRight = clampUnitRatio(right, DEFAULT_RIGHT_PANE_WIDTH_RATIO);
  return clampUnitRatio(Math.min(left, 1 - safeRight));
}

export function clampRightWidth(right: number, left: number): number {
  const safeLeft = clampUnitRatio(left, DEFAULT_LEFT_PANE_WIDTH_RATIO);
  return clampUnitRatio(Math.min(right, 1 - safeLeft));
}

export function snapColumnLayout(
  left: number,
  right: number,
  dragged: ColumnDragSide,
): { left: number; right: number } {
  let nextLeft = clampUnitRatio(left);
  let nextRight = clampUnitRatio(right);
  if (nextLeft + nextRight > 1) {
    if (dragged === "left") {
      nextLeft = 1 - nextRight;
    } else {
      nextRight = 1 - nextLeft;
    }
  }
  if (nextLeft <= SNAP_GRAPH_PANE_EDGE_RATIO) {
    nextLeft = 0;
  }
  if (nextRight <= SNAP_GRAPH_PANE_EDGE_RATIO) {
    nextRight = 0;
  }
  const center = 1 - nextLeft - nextRight;
  if (center <= SNAP_GRAPH_PANE_EDGE_RATIO) {
    if (dragged === "left") {
      nextLeft = 1 - nextRight;
    } else {
      nextRight = 1 - nextLeft;
    }
  }
  return {
    left: clampUnitRatio(nextLeft),
    right: clampUnitRatio(nextRight),
  };
}

export function splitTrackTemplate(firstRatio: number): string {
  const clamped = clampGraphPaneHeightRatio(firstRatio);
  if (clamped <= 0) {
    return "0px 6px minmax(0, 1fr)";
  }
  if (clamped >= 1) {
    return "minmax(0, 1fr) 6px 0px";
  }
  return `minmax(0, ${clamped}fr) 6px minmax(0, ${1 - clamped}fr)`;
}

export function graphSignalGridTemplate(ratio: number): string {
  return splitTrackTemplate(ratio);
}

export function threePaneColumnTemplate(left: number, right: number): string {
  const safeLeft = clampUnitRatio(left);
  const safeRight = clampUnitRatio(right);
  const center = Math.max(0, 1 - safeLeft - safeRight);
  const leftTrack = safeLeft <= 0 ? "0px" : `minmax(0, ${safeLeft}fr)`;
  const centerTrack = center <= 0 ? "0px" : `minmax(0, ${center}fr)`;
  const rightTrack = safeRight <= 0 ? "0px" : `minmax(0, ${safeRight}fr)`;
  return `${leftTrack} 6px ${centerTrack} 6px ${rightTrack}`;
}

/** Left/right Diagnose panes. Unknown split keys (including old `picks`) fall back to defaults. */
export function diagnosePaneRatios(raw: unknown): { kb: number; signal: number } {
  const record = raw && typeof raw === "object" && !Array.isArray(raw)
    ? raw as Record<string, unknown>
    : {};
  return {
    kb: clampUnitRatio(record.kb ?? record.left, DEFAULT_DIAGNOSE_KB_RATIO),
    signal: clampUnitRatio(record.signal ?? record.right, DEFAULT_DIAGNOSE_SIGNAL_RATIO),
  };
}

export function readLocalUiPreferences(): UiPreferences | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    const raw = window.localStorage.getItem(UI_PREFERENCES_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw) as Partial<UiPreferences>;
    return normalizeUiPreferences(parsed);
  } catch {
    return null;
  }
}

export function writeLocalUiPreferences(prefs: UiPreferences): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    window.localStorage.setItem(UI_PREFERENCES_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore quota / private-mode failures; the API file is the durable store.
  }
}

function optionalText(value: unknown): string | undefined {
  if (typeof value !== "string") {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed || undefined;
}

function optionalVersionMap(value: unknown): Record<string, string> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return undefined;
  }
  const mapped: Record<string, string> = {};
  for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
    const name = key.trim();
    const version = typeof item === "string" ? item.trim() : "";
    if (name && version) {
      mapped[name] = version;
    }
  }
  return mapped;
}

function optionalNotesMap(value: unknown): BuilderSourceNotes | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return undefined;
  }
  const mapped: BuilderSourceNotes = {};
  for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
    const name = key.trim();
    if (!name || !item || typeof item !== "object" || Array.isArray(item)) {
      continue;
    }
    const versions: Record<string, string> = {};
    for (const [ver, note] of Object.entries(item as Record<string, unknown>)) {
      const version = ver.trim();
      if (!version || typeof note !== "string" || !note.trim()) {
        continue;
      }
      versions[version] = note;
    }
    if (Object.keys(versions).length > 0) {
      mapped[name] = versions;
    }
  }
  return mapped;
}

/** Positive integer token cap. Anything else is the full window (null). */
export function parseContextTokens(value: unknown): number | null {
  if (typeof value === "boolean" || value == null || value === "") {
    return null;
  }
  const number = typeof value === "number" ? value : Number(String(value).trim());
  if (!Number.isInteger(number) || number < 1) {
    return null;
  }
  return number;
}

/**
 * Slider positions for a model window.
 * Empty when the window is unknown or at most one step: the slider is hidden
 * and the run uses the full window. Otherwise every step up to the window,
 * and the window itself when it is not an exact multiple of the step.
 */
export function contextTokenTicks(modelWindow: number | null | undefined): number[] {
  if (typeof modelWindow !== "number" || !Number.isFinite(modelWindow) || modelWindow <= CONTEXT_STEP_TOKENS) {
    return [];
  }
  const window = Math.floor(modelWindow);
  const ticks: number[] = [];
  for (let tokens = CONTEXT_STEP_TOKENS; tokens < window; tokens += CONTEXT_STEP_TOKENS) {
    ticks.push(tokens);
  }
  ticks.push(window);
  return ticks;
}

/** Thumb index for a stored cap. The last tick is the full window. */
export function contextTickIndex(ticks: number[], stored: number | null | undefined): number {
  if (ticks.length === 0) {
    return 0;
  }
  const cap = parseContextTokens(stored);
  if (cap == null || cap >= ticks[ticks.length - 1]) {
    return ticks.length - 1;
  }
  const exact = ticks.indexOf(cap);
  if (exact >= 0) {
    return exact;
  }
  let best = 0;
  for (let index = 0; index < ticks.length; index += 1) {
    if (ticks[index] <= cap) {
      best = index;
    }
  }
  return best;
}

function optionalEvaluationSplits(value: unknown): Record<string, string | null> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return undefined;
  }
  const next: Record<string, string | null> = {};
  for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
    const name = key.trim();
    if (!name) {
      continue;
    }
    if (item == null) {
      next[name] = null;
    } else if (typeof item === "string") {
      const version = item.trim();
      next[name] = version || null;
    }
  }
  return next;
}

function optionalStringList(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) {
    return undefined;
  }
  const names: string[] = [];
  const seen = new Set<string>();
  for (const item of value) {
    const name = typeof item === "string" ? item.trim() : "";
    if (!name || seen.has(name)) {
      continue;
    }
    seen.add(name);
    names.push(name);
  }
  return names;
}

export type UiPreferencesWritePatch = Omit<Partial<UiPreferences>, "wiki_dock_default_layout"> & {
  wiki_dock_default_layout?: Record<string, unknown> | null;
  diagnose_ontology_ratio?: number;
};

export function normalizeUiPreferences(
  raw: UiPreferencesWritePatch | null | undefined,
): UiPreferences {
  const left = clampUnitRatio(
    raw?.left_pane_width_ratio ?? DEFAULT_LEFT_PANE_WIDTH_RATIO,
    DEFAULT_LEFT_PANE_WIDTH_RATIO,
  );
  const right = clampUnitRatio(
    raw?.right_pane_width_ratio ?? DEFAULT_RIGHT_PANE_WIDTH_RATIO,
    DEFAULT_RIGHT_PANE_WIDTH_RATIO,
  );
  const columns = snapColumnLayout(left, right, "left");
  return {
    graph_pane_height_ratio: snapGraphPaneHeightRatio(raw?.graph_pane_height_ratio),
    left_pane_width_ratio: columns.left,
    right_pane_width_ratio: columns.right,
    search_results_height_ratio: snapSearchResultsHeightRatio(raw?.search_results_height_ratio),
    search_results_open_height_ratio: snapSearchResultsOpenHeightRatio(
      raw?.search_results_open_height_ratio
        ?? (
          snapSearchResultsHeightRatio(raw?.search_results_height_ratio) > 0
            ? raw?.search_results_height_ratio
            : DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO
        ),
    ),
    reasoning_agent: Boolean(raw?.reasoning_agent),
    case_session_reasoning_agent: normalizeCaseSessionReasoningAgent(raw?.case_session_reasoning_agent),
    case_session_reasoning_agent_chosen: raw?.case_session_reasoning_agent_chosen === true,
    last_graph_path: optionalText(raw?.last_graph_path),
    last_signal_id: optionalText(raw?.last_signal_id),
    last_delineation_strategy: raw?.delineation_pref_epoch === DELINEATION_PREF_EPOCH
      ? optionalText(raw?.last_delineation_strategy)
      : "",
    delineation_pref_epoch: optionalText(raw?.delineation_pref_epoch),
    signal_icon_scale: normalizeSignalIconScale(raw?.signal_icon_scale),
    extractor_left_ratio: clampUnitRatio(
      raw?.extractor_left_ratio ?? DEFAULT_EXTRACTOR_LEFT_RATIO,
      DEFAULT_EXTRACTOR_LEFT_RATIO,
    ),
    extractor_pdf_ratio: clampUnitRatio(
      raw?.extractor_pdf_ratio ?? DEFAULT_EXTRACTOR_PDF_RATIO,
      DEFAULT_EXTRACTOR_PDF_RATIO,
    ),
    extractor_raw_ratio: clampUnitRatio(
      raw?.extractor_raw_ratio ?? DEFAULT_EXTRACTOR_RAW_RATIO,
      DEFAULT_EXTRACTOR_RAW_RATIO,
    ),
    extractor_prompt_ratio: clampUnitRatio(
      raw?.extractor_prompt_ratio ?? DEFAULT_EXTRACTOR_PROMPT_RATIO,
      DEFAULT_EXTRACTOR_PROMPT_RATIO,
    ),
    extractor_chat_ratio: clampUnitRatio(
      raw?.extractor_chat_ratio ?? DEFAULT_EXTRACTOR_CHAT_RATIO,
      DEFAULT_EXTRACTOR_CHAT_RATIO,
    ),
    extractor_selected_source: optionalText(raw?.extractor_selected_source),
    extractor_selected_versions: optionalVersionMap(raw?.extractor_selected_versions),
    builder_left_ratio: clampUnitRatio(
      raw?.builder_left_ratio ?? DEFAULT_BUILDER_LEFT_RATIO,
      DEFAULT_BUILDER_LEFT_RATIO,
    ),
    builder_right_ratio: clampUnitRatio(
      raw?.builder_right_ratio ?? DEFAULT_BUILDER_RIGHT_RATIO,
      DEFAULT_BUILDER_RIGHT_RATIO,
    ),
    builder_compare_left_ratio: clampUnitRatio(
      raw?.builder_compare_left_ratio ?? DEFAULT_BUILDER_COMPARE_LEFT_RATIO,
      DEFAULT_BUILDER_COMPARE_LEFT_RATIO,
    ),
    builder_compare_right_ratio: clampUnitRatio(
      raw?.builder_compare_right_ratio ?? DEFAULT_BUILDER_COMPARE_RIGHT_RATIO,
      DEFAULT_BUILDER_COMPARE_RIGHT_RATIO,
    ),
    builder_source_ratio: clampUnitRatio(
      raw?.builder_source_ratio ?? DEFAULT_BUILDER_SOURCE_RATIO,
      DEFAULT_BUILDER_SOURCE_RATIO,
    ),
    builder_source_list_ratio: clampUnitRatio(
      raw?.builder_source_list_ratio ?? DEFAULT_BUILDER_SOURCE_LIST_RATIO,
      DEFAULT_BUILDER_SOURCE_LIST_RATIO,
    ),
    builder_source_notes_ratio: clampUnitRatio(
      raw?.builder_source_notes_ratio ?? DEFAULT_BUILDER_SOURCE_NOTES_RATIO,
      DEFAULT_BUILDER_SOURCE_NOTES_RATIO,
    ),
    builder_selected_source: optionalText(raw?.builder_selected_source),
    builder_selected_versions: optionalVersionMap(raw?.builder_selected_versions),
    builder_enabled_sources: optionalStringList(raw?.builder_enabled_sources),
    builder_user_prompt: typeof raw?.builder_user_prompt === "string" ? raw.builder_user_prompt : "",
    builder_context_tokens: parseContextTokens(raw?.builder_context_tokens),
    reasoning_context_tokens: parseContextTokens(raw?.reasoning_context_tokens),
    builder_source_notes: optionalNotesMap(raw?.builder_source_notes) ?? {},
    patient_list_ratio: clampUnitRatio(
      raw?.patient_list_ratio ?? DEFAULT_PATIENT_LIST_RATIO,
      DEFAULT_PATIENT_LIST_RATIO,
    ),
    patient_docs_ratio: clampUnitRatio(
      raw?.patient_docs_ratio ?? DEFAULT_PATIENT_DOCS_RATIO,
      DEFAULT_PATIENT_DOCS_RATIO,
    ),
    diagnose_picks_ratio: clampUnitRatio(
      raw?.diagnose_picks_ratio ?? DEFAULT_DIAGNOSE_PICKS_RATIO,
      DEFAULT_DIAGNOSE_PICKS_RATIO,
    ),
    diagnose_kb_ratio: clampUnitRatio(
      raw?.diagnose_kb_ratio ?? raw?.diagnose_ontology_ratio ?? DEFAULT_DIAGNOSE_KB_RATIO,
      DEFAULT_DIAGNOSE_KB_RATIO,
    ),
    diagnose_signal_ratio: clampUnitRatio(
      raw?.diagnose_signal_ratio ?? DEFAULT_DIAGNOSE_SIGNAL_RATIO,
      DEFAULT_DIAGNOSE_SIGNAL_RATIO,
    ),
    diagnose_graph_path: optionalText(raw?.diagnose_graph_path),
    diagnose_patient_id: optionalText(raw?.diagnose_patient_id),
    diagnose_signal_id: optionalText(raw?.diagnose_signal_id),
    evaluation_splits: optionalEvaluationSplits(raw?.evaluation_splits),
    wiki_dock_default_layout: raw?.wiki_dock_default_layout === null
      ? undefined
      : normalizeWikiDockLayoutSnapshot(raw?.wiki_dock_default_layout),
    screen_states: (() => {
      const parsed = parseScreenStates(raw?.screen_states);
      if (Object.keys(parsed).length) {
        return parsed;
      }
      return migrateLegacyScreenStores(
        parseWikiTabStores(raw?.wiki_tab_stores),
        parseWikiDockLayouts(raw?.wiki_dock_layouts),
      );
    })(),
  };
}
