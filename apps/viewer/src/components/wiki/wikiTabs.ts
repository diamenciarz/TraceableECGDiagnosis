import {
  normalizeStoredWikiPageType,
  remapLegacyEntityTabId,
} from "./wikiGraphTypeMap";
import type { CaseSessionStageName, CaseStageRow } from "../../utils/caseSession";
import { mappingReviewOpen, stageHasContent, stageIsReady } from "../../utils/caseSession";
import { humanizeId } from "../../utils/displayFormat";

export type WikiTarget = {
  type: string;
  id: string;
  label?: string;
  /** Graph tab: fold root for a diagnosis subtree view. */
  foldRootId?: string | null;
  /** Graph tab: default visible node ids for a scoped widget view. */
  nodeIds?: readonly string[];
  /** Patient document page: underline these offsets in the document text. */
  highlights?: Array<{ start: number; end: number }>;
  /** Scroll the opened page to this block id (diagnosis evidence, mapped value). */
  block?: string;
  /** Agent changes tab: highlight these override entry ids and scroll to the first. */
  entryIds?: readonly string[];
  /** Beat-scoped signal link from an Agent changes row. */
  lead?: string;
  beat?: number;
  beats?: string | number;
};

export const WIKI_PANEL_KINDS = [
  "report",
  "signal",
  "timeline",
  "graph",
  "patient_context",
  "mapping_review",
  "rule_cards",
  "details",
  "sources",
  "agent_changes",
  "index",
] as const;

export type WikiPanelKind = (typeof WIKI_PANEL_KINDS)[number];
export const WIKI_CATEGORY_PAGE_TYPE = "category";

export type WikiTabKind = WikiPanelKind | "entity" | "category";

export const WIKI_PANEL_CATEGORY = "Panels";

export type WikiPanelSpec = {
  id: string;
  title: string;
  category: typeof WIKI_PANEL_CATEGORY;
  requiredStage: CaseSessionStageName;
};

export const WIKI_PANEL_REGISTRY: Record<WikiPanelKind, WikiPanelSpec> = {
  report: { id: "report", title: "Report", category: WIKI_PANEL_CATEGORY, requiredStage: "report" },
  signal: { id: "signal", title: "Signal", category: WIKI_PANEL_CATEGORY, requiredStage: "signal" },
  timeline: { id: "timeline", title: "Timeline", category: WIKI_PANEL_CATEGORY, requiredStage: "signal" },
  graph: { id: "graph", title: "Graph", category: WIKI_PANEL_CATEGORY, requiredStage: "mapping" },
  patient_context: {
    id: "patient_context",
    title: "Patient context",
    category: WIKI_PANEL_CATEGORY,
    requiredStage: "context",
  },
  mapping_review: {
    id: "mapping_review",
    title: "Mapping review",
    category: WIKI_PANEL_CATEGORY,
    requiredStage: "mapping",
  },
  rule_cards: { id: "rule_cards", title: "Rule cards", category: WIKI_PANEL_CATEGORY, requiredStage: "math" },
  details: { id: "details", title: "Details", category: WIKI_PANEL_CATEGORY, requiredStage: "mapping" },
  sources: { id: "sources", title: "Sources", category: WIKI_PANEL_CATEGORY, requiredStage: "mapping" },
  agent_changes: {
    id: "agent_changes",
    title: "Agent changes",
    category: WIKI_PANEL_CATEGORY,
    requiredStage: "reasoning",
  },
  index: { id: "index", title: "Index", category: WIKI_PANEL_CATEGORY, requiredStage: "signal" },
};

export function wikiPanelRequiredStage(kind: WikiPanelKind): CaseSessionStageName {
  return WIKI_PANEL_REGISTRY[kind].requiredStage;
}

export function wikiPanelContentReady(
  stages: Record<string, CaseStageRow> | undefined,
  kind: WikiPanelKind,
): boolean {
  if (!stages) {
    return true;
  }
  if (kind === "mapping_review") {
    return mappingReviewOpen(stages);
  }
  if (kind === "patient_context") {
    return stageIsReady(stages, wikiPanelRequiredStage(kind));
  }
  return stageHasContent(stages, wikiPanelRequiredStage(kind));
}

export type WikiTabScroll = {
  top: number;
  left: number;
  inner?: Record<string, number>;
};

export function emptyWikiTabScroll(): WikiTabScroll {
  return { top: 0, left: 0 };
}

export type WikiTab = {
  id: string;
  kind: WikiTabKind;
  target?: WikiTarget;
  history: WikiTarget[];
  cursor: number;
  /** Outer panel scroll plus named inner scrollers. Never creates a history entry. */
  scroll?: WikiTabScroll;
  /** Graph camera, selection, and other restoreable view fields. */
  view?: Record<string, unknown>;
};

export type WikiTabState = {
  tabs: WikiTab[];
  activeTabId: string;
  recentlyClosed: WikiTarget[];
};

export const WIKI_REPORT_TAB_ID = WIKI_PANEL_REGISTRY.report.id;
export const WIKI_SIGNAL_TAB_ID = WIKI_PANEL_REGISTRY.signal.id;
export const WIKI_TIMELINE_TAB_ID = WIKI_PANEL_REGISTRY.timeline.id;
export const WIKI_GRAPH_TAB_ID = WIKI_PANEL_REGISTRY.graph.id;
export const WIKI_PATIENT_CONTEXT_TAB_ID = WIKI_PANEL_REGISTRY.patient_context.id;
export const WIKI_MAPPING_REVIEW_TAB_ID = WIKI_PANEL_REGISTRY.mapping_review.id;
export const WIKI_RULE_CARDS_TAB_ID = WIKI_PANEL_REGISTRY.rule_cards.id;
export const WIKI_SOURCES_TAB_ID = WIKI_PANEL_REGISTRY.sources.id;
export const WIKI_AGENT_CHANGES_TAB_ID = WIKI_PANEL_REGISTRY.agent_changes.id;
export const WIKI_DETAILS_TAB_ID = WIKI_PANEL_REGISTRY.details.id;
/** @deprecated Use WIKI_DETAILS_TAB_ID */
export const WIKI_NODE_DETAILS_TAB_ID = WIKI_DETAILS_TAB_ID;
export const PATIENT_CONTEXT_PAGE_TYPE = "patient_context";
export const SIGNAL_CONTEXT_PAGE_TYPE = "signal_context";
export const PATIENT_CONTEXT_INDEX_ID = "index";

const PANEL_KIND_SET = new Set<string>(WIKI_PANEL_KINDS);

const LEGACY_WIKI_PANEL_KIND_ALIASES: Readonly<Record<string, WikiPanelKind>> = {
  node_details: "details",
};

export function isWikiPanelKind(value: string): value is WikiPanelKind {
  return PANEL_KIND_SET.has(value);
}

export function canonicalWikiPanelKind(value: string): WikiPanelKind | null {
  const trimmed = value.trim();
  if (isWikiPanelKind(trimmed)) {
    return trimmed;
  }
  return LEGACY_WIKI_PANEL_KIND_ALIASES[trimmed] ?? null;
}

export function remapLegacyWikiPanelTabId(tabId: string): string {
  const kind = canonicalWikiPanelKind(tabId);
  if (kind) {
    return WIKI_PANEL_REGISTRY[kind].id;
  }
  return tabId;
}

export function wikiPanelSpec(kind: WikiPanelKind): WikiPanelSpec {
  return WIKI_PANEL_REGISTRY[kind];
}

export function wikiPanelRootTarget(kind: WikiPanelKind): WikiTarget {
  const spec = WIKI_PANEL_REGISTRY[kind];
  if (kind === "patient_context") {
    return {
      type: PATIENT_CONTEXT_PAGE_TYPE,
      id: PATIENT_CONTEXT_INDEX_ID,
      label: spec.title,
    };
  }
  return { type: kind, id: spec.id, label: spec.title };
}

export function createPanelTab(kind: WikiPanelKind): WikiTab {
  const spec = WIKI_PANEL_REGISTRY[kind];
  const root = wikiPanelRootTarget(kind);
  return {
    id: spec.id,
    kind,
    history: [root],
    cursor: 0,
  };
}

export function createWikiTabState(): WikiTabState {
  const signal = createPanelTab("signal");
  return {
    tabs: [signal],
    activeTabId: signal.id,
    recentlyClosed: [],
  };
}

export function wikiRunStoreKey(graphPath: string, signalId: string): string {
  return `${graphPath}\0${signalId}`;
}

export function wikiCaseStoreKey(patientId: string, signalId: string): string {
  const patient = patientId.trim();
  const signal = signalId.trim();
  if (!patient || !signal) {
    return "";
  }
  return `${patient}\0${signal}`;
}

/** True when a wiki store key names a real graph/signal or patient/signal pair. */
export function isPersistedWikiStoreKey(key: string | null | undefined): boolean {
  return Boolean(key && key.replace(/\0/g, "").trim());
}

export function entityTabId(target: WikiTarget): string {
  return `${target.type}:${target.id}`;
}

export function isWikiCategoryTarget(target: WikiTarget): boolean {
  return target.type === WIKI_CATEGORY_PAGE_TYPE;
}

export function wikiCategoryTabId(chipType: string): string {
  return `${WIKI_CATEGORY_PAGE_TYPE}:${chipType.trim()}`;
}

export function wikiCategoryTarget(chipType: string, label?: string): WikiTarget {
  const id = chipType.trim();
  const out: WikiTarget = { type: WIKI_CATEGORY_PAGE_TYPE, id };
  if (label?.trim()) {
    out.label = label.trim();
  }
  return out;
}

export function wikiTabLabel(tab: WikiTab): string {
  if (tab.kind === "category") {
    const current = tab.history[tab.cursor];
    if (current?.label?.trim()) {
      return current.label.trim();
    }
    if (current && isWikiCategoryTarget(current)) {
      return wikiTargetLabel(current);
    }
    return tab.id;
  }
  if (isWikiPanelKind(tab.kind)) {
    return WIKI_PANEL_REGISTRY[tab.kind].title;
  }
  const current = tab.history[tab.cursor];
  return current?.label?.trim() || current?.id || tab.id;
}

export function wikiTargetLabel(target: WikiTarget): string {
  if (isWikiCategoryTarget(target)) {
    return target.label?.trim() || target.id.replace(/_/g, " ");
  }
  if (isWikiPanelKind(target.type)) {
    const spec = WIKI_PANEL_REGISTRY[target.type];
    if (target.type === "patient_context" && (target.id === PATIENT_CONTEXT_INDEX_ID || target.id === spec.id || !target.id)) {
      return target.label?.trim() || spec.title;
    }
    if (target.id === spec.id || !target.id) {
      return target.label?.trim() || spec.title;
    }
  }
  if (target.type === PATIENT_CONTEXT_PAGE_TYPE && (target.id === PATIENT_CONTEXT_INDEX_ID || !target.id)) {
    return target.label?.trim() || "Patient context";
  }
  if (target.type === SIGNAL_CONTEXT_PAGE_TYPE && (target.id === PATIENT_CONTEXT_INDEX_ID || !target.id)) {
    return target.label?.trim() || "Signal context";
  }
  return target.label?.trim() || humanizeId(target.id);
}

export function wikiPatientContextTarget(): WikiTarget {
  return wikiPanelRootTarget("patient_context");
}

export function wikiMappingReviewTarget(): WikiTarget {
  return wikiPanelRootTarget("mapping_review");
}

export function wikiPatientContextHighlightTarget(
  highlights: Array<{ start: number; end: number }>,
): WikiTarget {
  return {
    ...wikiPatientContextTarget(),
    highlights,
  };
}

export function wikiActiveTab(state: WikiTabState): WikiTab | null {
  return state.tabs.find((tab) => tab.id === state.activeTabId) ?? null;
}

export function wikiBreadcrumb(state: WikiTabState, tabId: string): WikiTarget[] {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  if (!tab) {
    return [];
  }
  return tab.history.slice(0, tab.cursor + 1);
}

export function wikiCanGoBack(state: WikiTabState, tabId: string): boolean {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  return Boolean(tab && tab.cursor > 0);
}

export function wikiCanGoForward(state: WikiTabState, tabId: string): boolean {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  return Boolean(tab && tab.cursor < tab.history.length - 1);
}

function replaceTab(state: WikiTabState, tabId: string, next: WikiTab): WikiTabState {
  return {
    ...state,
    tabs: state.tabs.map((tab) => (tab.id === tabId ? next : tab)),
  };
}

export function wikiActivateTab(state: WikiTabState, tabId: string): WikiTabState {
  if (!state.tabs.some((tab) => tab.id === tabId)) {
    return state;
  }
  return { ...state, activeTabId: tabId };
}

function targetsMatch(left: WikiTarget, right: WikiTarget): boolean {
  return left.type === right.type && left.id === right.id;
}

function dropClosedTarget(recentlyClosed: WikiTarget[] | undefined, target: WikiTarget): WikiTarget[] {
  return (recentlyClosed ?? []).filter((item) => !targetsMatch(item, target));
}

function tabReopenTarget(tab: WikiTab): WikiTarget {
  return tab.history[tab.cursor] ?? (isWikiPanelKind(tab.kind) ? wikiPanelRootTarget(tab.kind) : {
    type: tab.target?.type || "entity",
    id: tab.target?.id || tab.id,
    label: tab.target?.label,
  });
}

export function wikiCloseTab(state: WikiTabState, tabId: string): WikiTabState {
  const index = state.tabs.findIndex((entry) => entry.id === tabId);
  const tab = index >= 0 ? state.tabs[index] : undefined;
  if (!tab) {
    return state;
  }
  const target = tabReopenTarget(tab);
  const recentlyClosed = [target, ...dropClosedTarget(state.recentlyClosed, target)];
  const tabs = state.tabs.filter((entry) => entry.id !== tabId);
  let activeTabId = state.activeTabId;
  if (activeTabId === tabId) {
    const neighbor = tabs[Math.max(0, index - 1)] ?? tabs[0];
    activeTabId = neighbor?.id ?? "";
  }
  return { tabs, activeTabId, recentlyClosed };
}

export function wikiNavigateTab(
  state: WikiTabState,
  tabId: string,
  target: WikiTarget,
): WikiTabState {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  if (!tab) {
    return state;
  }
  const history = tab.history.slice(0, tab.cursor + 1);
  const last = history[history.length - 1];
  if (last && last.type === target.type && last.id === target.id) {
    return state;
  }
  history.push(target);
  return replaceTab(state, tabId, { ...tab, history, cursor: history.length - 1 });
}

export function wikiTabScroll(tab: WikiTab | undefined): WikiTabScroll {
  if (!tab?.scroll) {
    return emptyWikiTabScroll();
  }
  return {
    top: tab.scroll.top,
    left: tab.scroll.left,
    ...(tab.scroll.inner && Object.keys(tab.scroll.inner).length ? { inner: { ...tab.scroll.inner } } : {}),
  };
}

function normalizeWikiTabScroll(scroll: WikiTabScroll): WikiTabScroll {
  return {
    top: Number.isFinite(scroll.top) ? scroll.top : 0,
    left: Number.isFinite(scroll.left) ? scroll.left : 0,
    ...(scroll.inner && Object.keys(scroll.inner).length ? { inner: { ...scroll.inner } } : {}),
  };
}

export function wikiSetTabScroll(state: WikiTabState, tabId: string, scroll: WikiTabScroll): WikiTabState {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  if (!tab) {
    return state;
  }
  const next = normalizeWikiTabScroll(scroll);
  if (JSON.stringify(wikiTabScroll(tab)) === JSON.stringify(next)) {
    return state;
  }
  return replaceTab(state, tabId, { ...tab, scroll: next });
}

export function wikiSetTabView(
  state: WikiTabState,
  tabId: string,
  view: Record<string, unknown> | undefined,
): WikiTabState {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  if (!tab) {
    return state;
  }
  if (JSON.stringify(tab.view ?? null) === JSON.stringify(view ?? null)) {
    return state;
  }
  return replaceTab(state, tabId, { ...tab, view });
}

export function wikiTabCurrentTarget(tab: WikiTab): WikiTarget | undefined {
  return tab.history[tab.cursor] ?? tab.target;
}

export function wikiGoToHistoryIndex(state: WikiTabState, tabId: string, index: number): WikiTabState {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  if (!tab || index < 0 || index >= tab.history.length) {
    return state;
  }
  return replaceTab(state, tabId, { ...tab, cursor: index });
}

export function wikiBackTab(state: WikiTabState, tabId: string): WikiTabState {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  if (!tab || tab.cursor <= 0) {
    return state;
  }
  return replaceTab(state, tabId, { ...tab, cursor: tab.cursor - 1 });
}

export function wikiForwardTab(state: WikiTabState, tabId: string): WikiTabState {
  const tab = state.tabs.find((entry) => entry.id === tabId);
  if (!tab || tab.cursor >= tab.history.length - 1) {
    return state;
  }
  return replaceTab(state, tabId, { ...tab, cursor: tab.cursor + 1 });
}

export function panelKindForTarget(target: WikiTarget): WikiPanelKind | null {
  if (target.type === PATIENT_CONTEXT_PAGE_TYPE) {
    if (
      target.id === PATIENT_CONTEXT_INDEX_ID
      || target.id === WIKI_PATIENT_CONTEXT_TAB_ID
      || !target.id
    ) {
      return "patient_context";
    }
    return null;
  }
  if (isWikiPanelKind(target.type)) {
    return target.type;
  }
  return canonicalWikiPanelKind(target.type);
}

function applyTargetExtrasToTab(tab: WikiTab, target: WikiTarget): WikiTab {
  if (!target.block && target.entryIds === undefined && target.highlights === undefined) {
    return tab;
  }
  const history = [...tab.history];
  const current = history[tab.cursor] ?? target;
  const next: WikiTarget = { ...current };
  if (target.block) {
    next.block = target.block;
  }
  if (target.entryIds !== undefined) {
    next.entryIds = target.entryIds;
  }
  if (target.highlights !== undefined) {
    next.highlights = target.highlights;
  }
  history[tab.cursor] = next;
  return { ...tab, history, target: next };
}

function reopenPanelTab(state: WikiTabState, kind: WikiPanelKind, target: WikiTarget): WikiTabState {
  const spec = WIKI_PANEL_REGISTRY[kind];
  const existing = state.tabs.find((tab) => tab.id === spec.id);
  const recentlyClosed = dropClosedTarget(state.recentlyClosed, target);
  if (existing) {
    const activated = wikiActivateTab({ ...state, recentlyClosed }, spec.id);
    return (target.block || target.entryIds !== undefined || target.highlights !== undefined)
      ? replaceTab(activated, spec.id, applyTargetExtrasToTab(existing, target))
      : activated;
  }
  const tab = createPanelTab(kind);
  const root = tab.history[0];
  const openedBase: WikiTab = root && root.type === target.type && root.id === target.id
    ? tab
    : { ...tab, history: [root, target].filter((item): item is WikiTarget => Boolean(item)), cursor: root ? 1 : 0 };
  const opened = applyTargetExtrasToTab(openedBase, target);
  return {
    tabs: [...state.tabs, opened],
    activeTabId: spec.id,
    recentlyClosed,
  };
}

export function wikiOpenTab(state: WikiTabState, target: WikiTarget): WikiTabState {
  const panelKind = panelKindForTarget(target);
  if (panelKind) {
    return reopenPanelTab(state, panelKind, target);
  }
  if (isWikiCategoryTarget(target)) {
    const id = wikiCategoryTabId(target.id);
    const existing = state.tabs.find((tab) => tab.id === id);
    const recentlyClosed = dropClosedTarget(state.recentlyClosed, target);
    if (existing) {
      return wikiActivateTab({ ...state, recentlyClosed }, id);
    }
    const tab: WikiTab = {
      id,
      kind: "category",
      target,
      history: [target],
      cursor: 0,
    };
    return {
      tabs: [...state.tabs, tab],
      activeTabId: id,
      recentlyClosed,
    };
  }
  const id = entityTabId(target);
  const existing = state.tabs.find((tab) => tab.id === id);
  const recentlyClosed = dropClosedTarget(state.recentlyClosed, target);
  if (existing) {
    const activated = wikiActivateTab({ ...state, recentlyClosed }, id);
    if (!target.block) {
      return activated;
    }
    const tab = activated.tabs.find((entry) => entry.id === id);
    if (!tab) {
      return activated;
    }
    return {
      ...activated,
      tabs: activated.tabs.map((entry) => (
        entry.id === id ? applyTargetExtrasToTab(tab, target) : entry
      )),
    };
  }
  const tab: WikiTab = {
    id,
    kind: "entity",
    target,
    history: [target],
    cursor: 0,
  };
  return {
    tabs: [...state.tabs, tab],
    activeTabId: id,
    recentlyClosed,
  };
}

export function wikiTabCanClose(_tab: WikiTab): boolean {
  return true;
}

export function wikiOfferedPanelKinds(
  panes: Partial<Record<WikiPanelKind, unknown>>,
): Set<WikiPanelKind> {
  const offered = new Set<WikiPanelKind>();
  for (const kind of WIKI_PANEL_KINDS) {
    if (panes[kind] != null) {
      offered.add(kind);
    }
  }
  return offered;
}

export function pruneWikiTabState(
  state: WikiTabState,
  offered: ReadonlySet<WikiPanelKind>,
): WikiTabState {
  const tabs = state.tabs.filter(
    (tab) => tab.kind === "entity" || tab.kind === "category" || offered.has(tab.kind as WikiPanelKind),
  );
  if (tabs.length === state.tabs.length && tabs.some((tab) => tab.id === state.activeTabId)) {
    return state;
  }
  const activeTabId = tabs.some((tab) => tab.id === state.activeTabId)
    ? state.activeTabId
    : (tabs[0]?.id ?? "");
  return { ...state, tabs, activeTabId };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function parseHighlights(value: unknown): Array<{ start: number; end: number }> | undefined {
  if (!Array.isArray(value)) {
    return undefined;
  }
  const highlights: Array<{ start: number; end: number }> = [];
  for (const item of value) {
    if (!isRecord(item) || typeof item.start !== "number" || typeof item.end !== "number") {
      continue;
    }
    highlights.push({ start: item.start, end: item.end });
  }
  return highlights.length ? highlights : undefined;
}

export function parseWikiTarget(value: unknown): WikiTarget | undefined {
  if (!isRecord(value) || typeof value.type !== "string" || typeof value.id !== "string") {
    return undefined;
  }
  let type = normalizeStoredWikiPageType(value.type.trim());
  const panelKind = canonicalWikiPanelKind(type);
  if (panelKind) {
    type = panelKind;
  }
  let id = value.id.trim();
  if (!type || !id) {
    return undefined;
  }
  const panelId = panelKind ? WIKI_PANEL_REGISTRY[panelKind].id : null;
  if (panelId && (id === panelKind || id === "node_details" || canonicalWikiPanelKind(id) === panelKind)) {
    id = panelId;
  }
  const target: WikiTarget = { type, id };
  if (typeof value.label === "string" && value.label.trim()) {
    target.label = value.label;
  }
  if (typeof value.foldRootId === "string" || value.foldRootId === null) {
    target.foldRootId = value.foldRootId;
  }
  if (Array.isArray(value.nodeIds) && value.nodeIds.every((item) => typeof item === "string")) {
    target.nodeIds = value.nodeIds;
  }
  const highlights = parseHighlights(value.highlights);
  if (highlights) {
    target.highlights = highlights;
  }
  if (typeof value.block === "string" && value.block.trim()) {
    target.block = value.block;
  }
  if (Array.isArray(value.entryIds) && value.entryIds.every((item) => typeof item === "string")) {
    target.entryIds = value.entryIds;
  }
  if (typeof value.lead === "string" && value.lead.trim()) {
    target.lead = value.lead;
  }
  if (typeof value.beat === "number" && Number.isFinite(value.beat)) {
    target.beat = value.beat;
  }
  if (typeof value.beats === "string" || typeof value.beats === "number") {
    target.beats = value.beats;
  }
  return target;
}

function normalizeWikiTabKindAndId(kindRaw: string, idRaw: string): { kind: string; id: string } | undefined {
  if (!kindRaw || !idRaw) {
    return undefined;
  }
  const panelKind = canonicalWikiPanelKind(kindRaw);
  if (panelKind) {
    return { kind: panelKind, id: WIKI_PANEL_REGISTRY[panelKind].id };
  }
  if (kindRaw === "entity" || kindRaw === "category") {
    return { kind: kindRaw, id: idRaw };
  }
  return undefined;
}

function normalizeLoadedWikiTab(tab: WikiTab): WikiTab {
  const panelKind = canonicalWikiPanelKind(tab.kind);
  if (panelKind) {
    const spec = WIKI_PANEL_REGISTRY[panelKind];
    return {
      ...tab,
      id: spec.id,
      kind: panelKind,
      history: tab.history.map((item) => parseWikiTarget(item) ?? item),
    };
  }
  const remappedId = remapLegacyEntityTabId(tab.id);
  if (remappedId !== tab.id) {
    return { ...tab, id: remappedId };
  }
  return tab;
}

function dedupeWikiPanelTabs(tabs: WikiTab[]): WikiTab[] {
  const seenPanelKinds = new Set<WikiPanelKind>();
  const out: WikiTab[] = [];
  for (const tab of tabs) {
    if (isWikiPanelKind(tab.kind)) {
      if (seenPanelKinds.has(tab.kind)) {
        continue;
      }
      seenPanelKinds.add(tab.kind);
    }
    out.push(tab);
  }
  return out;
}

export function normalizeWikiTabStateForLoad(state: WikiTabState): WikiTabState {
  const tabs = dedupeWikiPanelTabs(state.tabs.map(normalizeLoadedWikiTab));
  const activeTabIdRaw = remapLegacyWikiPanelTabId(
    remapLegacyEntityTabId(state.activeTabId),
  );
  const activeTabId = tabs.some((tab) => tab.id === activeTabIdRaw)
    ? activeTabIdRaw
    : (tabs[0]?.id ?? "");
  const recentlyClosed = state.recentlyClosed
    .map((item) => parseWikiTarget(item) ?? item)
    .filter((item): item is WikiTarget => Boolean(item));
  return { tabs, activeTabId, recentlyClosed };
}

function parseWikiTab(value: unknown): WikiTab | undefined {
  if (!isRecord(value) || typeof value.id !== "string" || typeof value.kind !== "string") {
    return undefined;
  }
  const kindRaw = value.kind.trim();
  const idRaw = value.id.trim();
  const normalized = normalizeWikiTabKindAndId(kindRaw, idRaw);
  if (!normalized) {
    return undefined;
  }
  let { kind, id } = normalized;
  if (kind !== "entity" && kind !== "category" && !isWikiPanelKind(kind)) {
    return undefined;
  }
  const historyRaw = Array.isArray(value.history) ? value.history : [];
  const history = historyRaw.map(parseWikiTarget).filter((item): item is WikiTarget => Boolean(item));
  if (!history.length) {
    if (isWikiPanelKind(kind)) {
      history.push(wikiPanelRootTarget(kind));
    } else {
      return undefined;
    }
  }
  const cursor = typeof value.cursor === "number" && Number.isInteger(value.cursor)
    ? Math.min(history.length - 1, Math.max(0, value.cursor))
    : history.length - 1;
  const target = parseWikiTarget(value.target);
  if (kind === "entity" && history[cursor]) {
    const canonicalId = entityTabId(history[cursor]);
    if (id !== canonicalId) {
      id = canonicalId;
    }
  }
  const scroll = parseWikiTabScroll(value);
  const view = isRecord(value.view) ? { ...value.view } : undefined;
  return {
    id,
    kind: kind as WikiTabKind,
    history,
    cursor,
    ...(target ? { target } : {}),
    ...(scroll ? { scroll } : {}),
    ...(view ? { view } : {}),
  };
}

export function parseWikiTabScroll(value: unknown): WikiTabScroll | undefined {
  if (!isRecord(value)) {
    return undefined;
  }
  if (isRecord(value.scroll)) {
    const innerRaw = value.scroll.inner;
    const inner: Record<string, number> = {};
    if (isRecord(innerRaw)) {
      for (const [name, offset] of Object.entries(innerRaw)) {
        if (typeof offset === "number" && Number.isFinite(offset)) {
          inner[name] = offset;
        }
      }
    }
    return {
      top: typeof value.scroll.top === "number" && Number.isFinite(value.scroll.top) ? value.scroll.top : 0,
      left: typeof value.scroll.left === "number" && Number.isFinite(value.scroll.left) ? value.scroll.left : 0,
      ...(Object.keys(inner).length ? { inner } : {}),
    };
  }
  if (typeof value.scrollTop === "number" && Number.isFinite(value.scrollTop)) {
    return { top: value.scrollTop, left: 0 };
  }
  return undefined;
}

export function parseWikiTabState(value: unknown): WikiTabState | undefined {
  if (!isRecord(value) || !Array.isArray(value.tabs)) {
    return undefined;
  }
  const tabs = value.tabs.map(parseWikiTab).filter((item): item is WikiTab => Boolean(item));
  if (!tabs.length) {
    return undefined;
  }
  const recentlyClosed = Array.isArray(value.recentlyClosed)
    ? value.recentlyClosed.map(parseWikiTarget).filter((item): item is WikiTarget => Boolean(item))
    : [];
  const activeTabIdRaw = typeof value.activeTabId === "string" ? value.activeTabId : tabs[0].id;
  const remappedActive = remapLegacyWikiPanelTabId(remapLegacyEntityTabId(activeTabIdRaw));
  const activeTabId = tabs.some((tab) => tab.id === remappedActive)
    ? remappedActive
    : tabs[0].id;
  return normalizeWikiTabStateForLoad({ tabs, activeTabId, recentlyClosed });
}

export function parseWikiTabStores(value: unknown): Record<string, WikiTabState> {
  if (!isRecord(value)) {
    return {};
  }
  const mapped: Record<string, WikiTabState> = {};
  for (const [key, item] of Object.entries(value)) {
    const storeKey = key.trim();
    if (!storeKey) {
      continue;
    }
    const state = parseWikiTabState(item);
    if (state) {
      mapped[storeKey] = state;
    }
  }
  return mapped;
}

export function panelKindFromTabId(tabId: string): WikiPanelKind | null {
  return canonicalWikiPanelKind(tabId);
}
