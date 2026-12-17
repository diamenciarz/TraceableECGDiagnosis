import type { WikiTab, WikiTabState } from "./wikiTabs";
import {
  createPanelTab,
  createWikiTabState,
  entityTabId,
  isWikiPanelKind,
  panelKindFromTabId,
  parseWikiTarget,
  remapLegacyWikiPanelTabId,
  wikiCaseStoreKey,
  wikiRunStoreKey,
  wikiTabLabel,
  type WikiTarget,
} from "./wikiTabs";

export const WIKI_DOCK_PANEL_COMPONENT = "wikiTabPanel";
export const WIKI_DOCK_TAB_COMPONENT = "wikiTabTab";

/** Dockview `toJSON()` snapshot stored per case in UI preferences. */
export type WikiDockLayoutSnapshot = Record<string, unknown>;

export function wikiDockRunKey(graphPath: string, signalId: string): string {
  return wikiRunStoreKey(graphPath, signalId);
}

export function wikiDockCaseKey(patientId: string, signalId: string): string {
  return wikiCaseStoreKey(patientId, signalId);
}

export function wikiDockPanelClosable(_tabId: string): boolean {
  return true;
}

export function wikiDockPanelTitle(tab: WikiTab): string {
  return wikiTabLabel(tab);
}

export function wikiDockTabIds(state: WikiTabState): string[] {
  return state.tabs.map((tab) => tab.id);
}

export function wikiDockTabSyncPlan(
  state: WikiTabState,
  openPanelIds: readonly string[],
): { add: string[]; remove: string[] } {
  const desired = new Set(wikiDockTabIds(state));
  const open = new Set(openPanelIds);
  const add = [...desired].filter((id) => !open.has(id));
  const remove = [...open].filter((id) => !desired.has(id));
  return { add, remove };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function unpinPanelEntry(panel: unknown): unknown {
  if (!isRecord(panel)) {
    return panel;
  }
  const next: Record<string, unknown> = { ...panel, closable: true };
  if (isRecord(panel.params)) {
    next.params = { ...panel.params, closable: true };
  }
  return next;
}

export function normalizeWikiDockLayoutSnapshot(value: unknown): WikiDockLayoutSnapshot | undefined {
  if (!isRecord(value)) {
    return undefined;
  }
  if (!isRecord(value.panels)) {
    return undefined;
  }
  if (!isRecord(value.grid)) {
    return undefined;
  }
  return sanitizeWikiDockLayout(migrateLegacyWikiDockPanelIds(value));
}

export function parseWikiDockLayouts(value: unknown): Record<string, WikiDockLayoutSnapshot> {
  if (!isRecord(value)) {
    return {};
  }
  const mapped: Record<string, WikiDockLayoutSnapshot> = {};
  for (const [key, item] of Object.entries(value)) {
    const runKey = key.trim();
    if (!runKey) {
      continue;
    }
    const layout = normalizeWikiDockLayoutSnapshot(item);
    if (layout) {
      mapped[runKey] = layout;
    }
  }
  return mapped;
}

export function collectWikiDockLayoutPanelIds(layout: WikiDockLayoutSnapshot): string[] {
  const panels = layout.panels;
  if (!isRecord(panels)) {
    return [];
  }
  return Object.keys(panels);
}

function collectActiveViews(node: unknown, found: string[]): void {
  if (!isRecord(node)) {
    return;
  }
  const data = node.data;
  if (Array.isArray(data)) {
    for (const child of data) {
      collectActiveViews(child, found);
    }
    return;
  }
  if (isRecord(data) && typeof data.activeView === "string" && data.activeView) {
    found.push(data.activeView);
  }
}

function stripActiveViews(node: unknown): unknown {
  if (Array.isArray(node)) {
    return node.map(stripActiveViews);
  }
  if (!isRecord(node)) {
    return node;
  }
  const next: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(node)) {
    if (key === "activeView") {
      continue;
    }
    next[key] = stripActiveViews(value);
  }
  return next;
}

/** Structural dock identity: grouping and panel placement, not the focused tab. */
export function wikiDockLayoutStructure(layout: WikiDockLayoutSnapshot | undefined): string {
  if (!layout) {
    return "";
  }
  return JSON.stringify({
    panels: layout.panels,
    grid: stripActiveViews(layout.grid),
  });
}

export function wikiDockLayoutActiveView(layout: WikiDockLayoutSnapshot): string | undefined {
  const grid = layout.grid;
  if (!isRecord(grid)) {
    return undefined;
  }
  const found: string[] = [];
  collectActiveViews(grid.root, found);
  return found[0];
}

function entityTabFromPanelId(tabId: string): WikiTab | undefined {
  const separator = tabId.indexOf(":");
  if (separator <= 0 || separator === tabId.length - 1) {
    return undefined;
  }
  const target: WikiTarget = {
    type: tabId.slice(0, separator),
    id: tabId.slice(separator + 1),
    label: tabId.slice(separator + 1),
  };
  return {
    id: entityTabId(target),
    kind: "entity",
    target,
    history: [target],
    cursor: 0,
  };
}

export function wikiTabStateFromDockLayout(layout: WikiDockLayoutSnapshot): WikiTabState {
  const ids = collectWikiDockLayoutPanelIds(layout);
  const tabs: WikiTab[] = [];
  for (const id of ids) {
    const kind = panelKindFromTabId(id);
    if (kind) {
      tabs.push(createPanelTab(kind));
      continue;
    }
    const entity = entityTabFromPanelId(id);
    if (entity) {
      tabs.push(entity);
    }
  }
  if (!tabs.length) {
    return createWikiTabState();
  }
  const activeFromLayout = wikiDockLayoutActiveView(layout);
  const activeTabId = activeFromLayout && tabs.some((tab) => tab.id === activeFromLayout)
    ? activeFromLayout
    : tabs[0].id;
  return { tabs, activeTabId, recentlyClosed: [] };
}

/** Drop panel entries and grid leaf views that are not in `tabIds`. Unpin leftover panels. */
export function pruneWikiDockLayout(
  layout: WikiDockLayoutSnapshot,
  tabIds: readonly string[],
): WikiDockLayoutSnapshot {
  const allowed = new Set(tabIds);
  const panels = layout.panels;
  if (!isRecord(panels)) {
    return layout;
  }
  const nextPanels: Record<string, unknown> = {};
  for (const [id, panel] of Object.entries(panels)) {
    if (allowed.has(id)) {
      nextPanels[id] = unpinPanelEntry(panel);
    }
  }
  const next: WikiDockLayoutSnapshot = {
    ...layout,
    panels: nextPanels,
  };
  const grid = layout.grid;
  if (isRecord(grid) && isRecord(grid.root)) {
    const root = pruneGridViews(grid.root, allowed);
    next.grid = {
      ...grid,
      root: root ?? { type: "branch", data: [] },
    };
  }
  return next;
}

function pruneGridViews(node: unknown, allowed: Set<string>): unknown {
  if (!isRecord(node)) {
    return node;
  }
  const data = node.data;
  if (Array.isArray(data)) {
    const children = data
      .map((child) => pruneGridViews(child, allowed))
      .filter((child) => child != null);
    if (!children.length) {
      return null;
    }
    return { ...node, data: children };
  }
  if (isRecord(data) && Array.isArray(data.views)) {
    const views = data.views.filter((id) => typeof id === "string" && allowed.has(id));
    if (!views.length) {
      return null;
    }
    const activeView = typeof data.activeView === "string" && views.includes(data.activeView)
      ? data.activeView
      : views[0];
    return {
      ...node,
      data: {
        ...data,
        views,
        activeView,
      },
    };
  }
  return node;
}

function collectLeafGroupViews(node: unknown, found: string[][]): void {
  if (!isRecord(node)) {
    return;
  }
  const data = node.data;
  if (Array.isArray(data)) {
    for (const child of data) {
      collectLeafGroupViews(child, found);
    }
    return;
  }
  if (isRecord(data) && Array.isArray(data.views)) {
    found.push(data.views.filter((id): id is string => typeof id === "string"));
  }
}

/** Leaf dock groups in walk order. Empty `views` arrays are empty groups. */
export function collectDockLeafGroups(layout: WikiDockLayoutSnapshot | undefined): string[][] {
  if (!layout) {
    return [];
  }
  const grid = layout.grid;
  if (!isRecord(grid)) {
    return [];
  }
  const found: string[][] = [];
  collectLeafGroupViews(grid.root, found);
  return found;
}

export function countEmptyDockGroups(layout: WikiDockLayoutSnapshot | undefined): number {
  return collectDockLeafGroups(layout).filter((views) => views.length === 0).length;
}

/** Drop empty groups before saving a dock snapshot. */
export function sanitizeWikiDockLayout(layout: WikiDockLayoutSnapshot): WikiDockLayoutSnapshot {
  return pruneWikiDockLayout(layout, collectWikiDockLayoutPanelIds(layout));
}

export function wikiDockLayoutForRun(
  layouts: Record<string, WikiDockLayoutSnapshot> | undefined,
  runKey: string,
): WikiDockLayoutSnapshot | undefined {
  if (!layouts || !runKey) {
    return undefined;
  }
  return layouts[runKey];
}

export function wikiDockLayoutForCase(
  layouts: Record<string, WikiDockLayoutSnapshot> | undefined,
  caseKey: string,
  legacyRunKey?: string,
): WikiDockLayoutSnapshot | undefined {
  if (!layouts) {
    return undefined;
  }
  if (caseKey && layouts[caseKey]) {
    return layouts[caseKey];
  }
  if (legacyRunKey && layouts[legacyRunKey]) {
    return layouts[legacyRunKey];
  }
  return undefined;
}

export function wikiDefaultDockPanelIds(layout: WikiDockLayoutSnapshot): string[] {
  return collectWikiDockLayoutPanelIds(layout).filter((id) => isWikiPanelKind(id));
}

/** Keep only registry panel kinds; drop KB entity and context tabs. */
export function extractWikiDefaultDockLayout(
  layout: WikiDockLayoutSnapshot,
): WikiDockLayoutSnapshot | undefined {
  const panelIds = wikiDefaultDockPanelIds(layout);
  if (!panelIds.length) {
    return undefined;
  }
  return pruneWikiDockLayout(layout, panelIds);
}

export function wikiEffectiveDockLayoutForCase(input: {
  layouts: Record<string, WikiDockLayoutSnapshot> | undefined;
  caseKey: string;
  legacyRunKey?: string;
  defaultLayout?: WikiDockLayoutSnapshot | undefined;
}): WikiDockLayoutSnapshot | undefined {
  return wikiDockLayoutForCase(input.layouts, input.caseKey, input.legacyRunKey)
    ?? input.defaultLayout;
}

export function migrateWikiDockLayoutToCase(
  layouts: Record<string, WikiDockLayoutSnapshot>,
  caseKey: string,
  legacyRunKey: string,
): { layouts: Record<string, WikiDockLayoutSnapshot>; migrated: boolean } {
  if (!caseKey || layouts[caseKey] || !legacyRunKey || caseKey === legacyRunKey) {
    return { layouts, migrated: false };
  }
  const legacy = layouts[legacyRunKey];
  if (!legacy) {
    return { layouts, migrated: false };
  }
  const next = { ...layouts, [caseKey]: legacy };
  delete next[legacyRunKey];
  return { layouts: next, migrated: true };
}

export function migrateWikiTabStoreToCase(
  stores: Record<string, WikiTabState>,
  caseKey: string,
  legacyRunKey: string,
): { stores: Record<string, WikiTabState>; migrated: boolean } {
  if (!caseKey || stores[caseKey] || !legacyRunKey || caseKey === legacyRunKey) {
    return { stores, migrated: false };
  }
  const legacy = stores[legacyRunKey];
  if (!legacy) {
    return { stores, migrated: false };
  }
  const next = { ...stores, [caseKey]: legacy };
  delete next[legacyRunKey];
  return { stores: next, migrated: true };
}

export function restoreWikiTabStateForCase(input: {
  stored: WikiTabState | undefined;
  layout: WikiDockLayoutSnapshot | undefined;
  defaultLayout?: WikiDockLayoutSnapshot | undefined;
}): WikiTabState {
  if (input.stored) {
    return input.stored;
  }
  if (input.layout) {
    return wikiTabStateFromDockLayout(input.layout);
  }
  if (input.defaultLayout) {
    return wikiTabStateFromDockLayout(input.defaultLayout);
  }
  return createWikiTabState();
}

export function parseWikiTargetList(value: unknown): WikiTarget[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.map(parseWikiTarget).filter((item): item is WikiTarget => Boolean(item));
}

function dedupeDockViewIds(views: readonly string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of views) {
    const id = remapLegacyWikiPanelTabId(raw);
    if (seen.has(id)) {
      continue;
    }
    seen.add(id);
    out.push(id);
  }
  return out;
}

function migrateDockGridViews(node: unknown): unknown {
  if (!isRecord(node)) {
    return node;
  }
  const data = node.data;
  if (Array.isArray(data)) {
    return { ...node, data: data.map(migrateDockGridViews) };
  }
  if (isRecord(data) && Array.isArray(data.views)) {
    const views = dedupeDockViewIds(
      data.views.filter((item): item is string => typeof item === "string"),
    );
    const activeRaw = typeof data.activeView === "string" ? data.activeView : views[0];
    const activeView = activeRaw ? remapLegacyWikiPanelTabId(activeRaw) : views[0];
    return {
      ...node,
      data: {
        ...data,
        views,
        ...(activeView && views.includes(activeView) ? { activeView } : views[0] ? { activeView: views[0] } : {}),
      },
    };
  }
  return node;
}

/** Rename legacy `node_details` panel ids in stored dock snapshots and dedupe grid views. */
export function migrateLegacyWikiDockPanelIds(layout: WikiDockLayoutSnapshot): WikiDockLayoutSnapshot {
  const panels = layout.panels;
  if (!isRecord(panels)) {
    return layout;
  }
  const nextPanels: Record<string, unknown> = {};
  for (const [key, panel] of Object.entries(panels)) {
    const remappedKey = remapLegacyWikiPanelTabId(key);
    if (Object.prototype.hasOwnProperty.call(nextPanels, remappedKey)) {
      continue;
    }
    let nextPanel = panel;
    if (isRecord(panel) && typeof panel.id === "string") {
      nextPanel = { ...panel, id: remapLegacyWikiPanelTabId(panel.id) };
    }
    nextPanels[remappedKey] = unpinPanelEntry(nextPanel);
  }
  const next: WikiDockLayoutSnapshot = {
    ...layout,
    panels: nextPanels,
  };
  const grid = layout.grid;
  if (isRecord(grid)) {
    next.grid = {
      ...grid,
      ...(isRecord(grid.root) ? { root: migrateDockGridViews(grid.root) } : {}),
    };
  }
  return next;
}

export function isPanelTabId(tabId: string): boolean {
  return isWikiPanelKind(tabId);
}
