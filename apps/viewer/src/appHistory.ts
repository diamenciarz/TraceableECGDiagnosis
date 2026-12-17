import {
  createWikiTabState,
  emptyWikiTabScroll,
  parseWikiTabState,
  parseWikiTarget,
  wikiTabCurrentTarget,
  wikiTabScroll,
  type WikiTab,
  type WikiTabKind,
  type WikiTabScroll,
  type WikiTabState,
  type WikiTarget,
} from "./components/wiki/wikiTabs";
import {
  migrateLegacyWikiDockPanelIds,
  normalizeWikiDockLayoutSnapshot,
  type WikiDockLayoutSnapshot,
} from "./components/wiki/wikiDockLayout";
import { confirmDiscardUnsaved, hasUnsavedInput } from "./unsavedInput";

/** Browser history entries store only { gen, n } (or the guard). Snapshots live in memory. */
export type HistoryEntryState = {
  gen: number;
  n: number;
};

export type GuardEntryState = {
  gen: number;
  guard: true;
};

export type ScreenFlags = {
  homeOpen: boolean;
  patientContextOpen: boolean;
  diagnoseOpen: boolean;
  selectKbOpen: boolean;
  builderOpen: boolean;
  extractorOpen: boolean;
  compareOpen: boolean;
  evaluationOpen: boolean;
  llmProviderOpen: boolean;
  graphBrowserOpen: boolean;
  diagnosisReasoningOpen: boolean;
  inspectorOpen: boolean;
};

export type ScreenWikiTab = {
  id: string;
  kind: WikiTabKind;
  target?: WikiTarget;
  history: WikiTarget[];
  cursor: number;
  scroll: WikiTabScroll;
  view?: Record<string, unknown>;
};

export type ScreenWindow = {
  id: string;
  target: WikiTarget;
  rect: [number, number, number, number];
  minimized: boolean;
};

export type ScreenWikiState = {
  caseKey: string;
  tabs: ScreenWikiTab[];
  dock: WikiDockLayoutSnapshot | undefined;
  focusedTabId: string | null;
  recentlyClosed: WikiTarget[];
};

/**
 * Single source of truth for app Back/Forward (`window.history`).
 *
 * Contains: flags, tabs + current targets (including `category` tabs and the
 * `details` tab), the full dock JSON, the focused tab, per-tab scroll (outer +
 * named inner), graph camera and selection, floating windows, recently closed.
 *
 * Excludes: dropdowns/popovers/menus, search text and results, hover/tooltips,
 * text selection, in-flight loading, unsaved editor input, and developer-mode
 * Source Viewer scroll.
 */
export type ScreenState = {
  v: 2;
  flags: ScreenFlags;
  wiki: ScreenWikiState;
  windows?: ScreenWindow[];
  /** History target for the inspector. Not a ScreenFlags field. */
  inspectorRunId?: string | null;
};

/** @deprecated Use ScreenState */
export type ScreenSnapshot = ScreenState;

export const SCREEN_STATE_VERSION = 2;

export type HistoryLike = {
  state: unknown;
  pushState(data: unknown, unused: string, url?: string | null): void;
  replaceState(data: unknown, unused: string, url?: string | null): void;
  back(): void;
  forward(): void;
  go(delta: number): void;
};

export type AppHistoryApplyReason = "navigate" | "restore" | "reset";

export type AppHistoryOptions = {
  apply: (snapshot: ScreenState, reason: AppHistoryApplyReason) => void;
  defaultSnapshot: () => ScreenState;
  confirmDiscard?: () => boolean;
  newGeneration?: () => number;
};

const UNUSED_HISTORY_TITLE = "";

let generationSeed = 1;

export function nextHistoryGeneration(): number {
  const value = generationSeed;
  generationSeed += 1;
  return value;
}

export function emptyScreenFlags(): ScreenFlags {
  return {
    homeOpen: true,
    patientContextOpen: false,
    diagnoseOpen: false,
    selectKbOpen: false,
    builderOpen: false,
    extractorOpen: false,
    compareOpen: false,
    evaluationOpen: false,
    llmProviderOpen: false,
    graphBrowserOpen: false,
    diagnosisReasoningOpen: false,
    inspectorOpen: false,
  };
}

export function wikiTabToScreenTab(tab: WikiTab): ScreenWikiTab {
  const current = wikiTabCurrentTarget(tab);
  return {
    id: tab.id,
    kind: tab.kind,
    history: tab.history,
    cursor: tab.cursor,
    scroll: wikiTabScroll(tab),
    ...(current ? { target: current } : {}),
    ...(tab.view ? { view: tab.view } : {}),
  };
}

export function screenTabToWikiTab(tab: ScreenWikiTab): WikiTab {
  return {
    id: tab.id,
    kind: tab.kind,
    history: tab.history,
    cursor: tab.cursor,
    scroll: tab.scroll ?? emptyWikiTabScroll(),
    ...(tab.target ? { target: tab.target } : {}),
    ...(tab.view ? { view: tab.view } : {}),
  };
}

export function wikiTabStateFromScreen(wiki: ScreenWikiState): WikiTabState {
  const tabs = wiki.tabs.map(screenTabToWikiTab);
  const focused = wiki.focusedTabId && tabs.some((tab) => tab.id === wiki.focusedTabId)
    ? wiki.focusedTabId
    : (tabs[0]?.id ?? "");
  return {
    tabs,
    activeTabId: focused,
    recentlyClosed: wiki.recentlyClosed ?? [],
  };
}

export function screenWikiFromTabState(
  caseKey: string,
  state: WikiTabState,
  dock: WikiDockLayoutSnapshot | undefined,
): ScreenWikiState {
  return {
    caseKey,
    tabs: state.tabs.map(wikiTabToScreenTab),
    dock,
    focusedTabId: state.activeTabId || null,
    recentlyClosed: state.recentlyClosed ?? [],
  };
}

export function defaultScreenState(caseKey = ""): ScreenState {
  const tabs = createWikiTabState();
  return {
    v: SCREEN_STATE_VERSION,
    flags: emptyScreenFlags(),
    wiki: screenWikiFromTabState(caseKey, tabs, undefined),
  };
}

export function defaultScreenSnapshot(): ScreenState {
  return defaultScreenState();
}

export function cloneScreenState(snapshot: ScreenState): ScreenState {
  return JSON.parse(JSON.stringify(snapshot)) as ScreenState;
}

export function cloneScreenSnapshot(snapshot: ScreenState): ScreenState {
  return cloneScreenState(snapshot);
}

function wikiForCompare(wiki: ScreenWikiState): unknown {
  return {
    caseKey: wiki.caseKey,
    focusedTabId: wiki.focusedTabId,
    dock: wiki.dock ?? null,
    tabs: wiki.tabs.map((tab) => ({
      id: tab.id,
      kind: tab.kind,
      cursor: tab.cursor,
      history: tab.history,
      target: tab.target,
      scroll: tab.scroll,
      view: tab.view ?? null,
    })),
  };
}

export function screenStatesEqual(left: ScreenState, right: ScreenState): boolean {
  return JSON.stringify({
    v: left.v,
    flags: left.flags,
    wiki: wikiForCompare(left.wiki),
    windows: left.windows ?? [],
    inspectorRunId: left.inspectorRunId ?? null,
  }) === JSON.stringify({
    v: right.v,
    flags: right.flags,
    wiki: wikiForCompare(right.wiki),
    windows: right.windows ?? [],
    inspectorRunId: right.inspectorRunId ?? null,
  });
}

export function screenSnapshotsEqual(left: ScreenState, right: ScreenState): boolean {
  return screenStatesEqual(left, right);
}

export function docksEqual(
  left: WikiDockLayoutSnapshot | undefined,
  right: WikiDockLayoutSnapshot | undefined,
): boolean {
  return JSON.stringify(left ?? null) === JSON.stringify(right ?? null);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function parseScreenWindow(value: unknown): ScreenWindow | undefined {
  if (!isRecord(value) || typeof value.id !== "string" || !value.id.trim()) {
    return undefined;
  }
  const target = parseWikiTarget(value.target) ?? { type: "window", id: value.id };
  const rectRaw = Array.isArray(value.rect) ? value.rect : [];
  const rect: [number, number, number, number] = [
    typeof rectRaw[0] === "number" && Number.isFinite(rectRaw[0]) ? rectRaw[0] : 0,
    typeof rectRaw[1] === "number" && Number.isFinite(rectRaw[1]) ? rectRaw[1] : 0,
    typeof rectRaw[2] === "number" && Number.isFinite(rectRaw[2]) ? rectRaw[2] : 0,
    typeof rectRaw[3] === "number" && Number.isFinite(rectRaw[3]) ? rectRaw[3] : 0,
  ];
  return {
    id: value.id,
    target,
    rect,
    minimized: value.minimized === true,
  };
}

function parseScreenFlags(value: unknown): ScreenFlags {
  const raw = isRecord(value) ? value : {};
  const flags = emptyScreenFlags();
  for (const key of Object.keys(flags) as Array<keyof ScreenFlags>) {
    if (typeof raw[key] === "boolean") {
      flags[key] = raw[key];
    }
  }
  return flags;
}

export function parseScreenState(value: unknown, caseKey = ""): ScreenState | undefined {
  if (!isRecord(value)) {
    return undefined;
  }
  if (isRecord(value.wiki) && Array.isArray(value.wiki.tabs)) {
    const tabState = parseWikiTabState({
      tabs: value.wiki.tabs,
      activeTabId: typeof value.wiki.focusedTabId === "string"
        ? value.wiki.focusedTabId
        : value.wiki.activeTabId,
      recentlyClosed: value.wiki.recentlyClosed,
    });
    if (!tabState) {
      return undefined;
    }
    const dockRaw = value.wiki.dock;
    const dock = dockRaw == null ? undefined : normalizeWikiDockLayoutSnapshot(dockRaw);
    const windows = Array.isArray(value.windows)
      ? value.windows.map(parseScreenWindow).filter((item): item is ScreenWindow => Boolean(item))
      : undefined;
    const inspectorRunId = typeof value.inspectorRunId === "string" && value.inspectorRunId.trim()
      ? value.inspectorRunId
      : null;
    return {
      v: SCREEN_STATE_VERSION,
      flags: parseScreenFlags(value.flags),
      wiki: screenWikiFromTabState(
        typeof value.wiki.caseKey === "string" && value.wiki.caseKey.trim()
          ? value.wiki.caseKey
          : caseKey,
        tabState,
        dock ? migrateLegacyWikiDockPanelIds(dock) : undefined,
      ),
      ...(windows && windows.length ? { windows } : {}),
      ...(inspectorRunId ? { inspectorRunId } : {}),
    };
  }
  if (value.wikiTabs) {
    const tabState = parseWikiTabState(value.wikiTabs);
    if (!tabState) {
      return undefined;
    }
    const dock = value.wikiDockLayout == null
      ? undefined
      : normalizeWikiDockLayoutSnapshot(value.wikiDockLayout);
    const inspectorRunId = typeof value.inspectorRunId === "string" && value.inspectorRunId.trim()
      ? value.inspectorRunId
      : null;
    return {
      v: SCREEN_STATE_VERSION,
      flags: parseScreenFlags(value.flags),
      wiki: screenWikiFromTabState(
        caseKey,
        tabState,
        dock ? migrateLegacyWikiDockPanelIds(dock) : undefined,
      ),
      ...(inspectorRunId ? { inspectorRunId } : {}),
    };
  }
  return undefined;
}

export function parseScreenStates(value: unknown): Record<string, ScreenState> {
  if (!isRecord(value)) {
    return {};
  }
  const mapped: Record<string, ScreenState> = {};
  for (const [key, item] of Object.entries(value)) {
    const storeKey = key.trim();
    if (!storeKey) {
      continue;
    }
    const state = parseScreenState(item, storeKey);
    if (state) {
      mapped[storeKey] = state;
    }
  }
  return mapped;
}

export function migrateLegacyScreenStores(
  tabStores: Record<string, WikiTabState> | undefined,
  dockLayouts: Record<string, WikiDockLayoutSnapshot> | undefined,
): Record<string, ScreenState> {
  const keys = new Set([
    ...Object.keys(tabStores ?? {}),
    ...Object.keys(dockLayouts ?? {}),
  ]);
  const mapped: Record<string, ScreenState> = {};
  for (const key of keys) {
    const tabs = tabStores?.[key] ?? createWikiTabState();
    const dock = dockLayouts?.[key];
    mapped[key] = {
      v: SCREEN_STATE_VERSION,
      flags: emptyScreenFlags(),
      wiki: screenWikiFromTabState(
        key,
        tabs,
        dock ? migrateLegacyWikiDockPanelIds(dock) : undefined,
      ),
    };
  }
  return mapped;
}

export function isGuardState(value: unknown): value is GuardEntryState {
  if (!value || typeof value !== "object") {
    return false;
  }
  const record = value as { guard?: unknown; gen?: unknown };
  return record.guard === true && typeof record.gen === "number";
}

export function isHistoryEntryState(value: unknown): value is HistoryEntryState {
  if (!value || typeof value !== "object" || isGuardState(value)) {
    return false;
  }
  const record = value as { gen?: unknown; n?: unknown };
  return typeof record.gen === "number" && typeof record.n === "number" && Number.isInteger(record.n);
}

export class AppHistory {
  private snapshots: ScreenState[] = [];
  private n = 0;
  private gen = 0;
  private bound = false;
  private ignorePop = 0;
  private allowUnsavedPop = false;
  private listeners = new Set<() => void>();
  private popListener: ((event: PopStateEvent) => void) | null = null;
  private activationListener: (() => void) | null = null;
  private target: (Window & { history: HistoryLike }) | null = null;

  constructor(
    private readonly history: HistoryLike,
    private readonly options: AppHistoryOptions,
  ) {}

  generation(): number {
    return this.gen;
  }

  currentIndex(): number {
    return this.n;
  }

  snapshotAt(index: number): ScreenState | undefined {
    const snapshot = this.snapshots[index];
    return snapshot ? cloneScreenSnapshot(snapshot) : undefined;
  }

  currentSnapshot(): ScreenState | undefined {
    return this.snapshotAt(this.n);
  }

  canBack(): boolean {
    return this.n > 0;
  }

  canForward(): boolean {
    return this.n < this.snapshots.length - 1;
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  /** replaceState the load entry to the guard and push state 0 on top. */
  bind(first: ScreenState, target: Window & { history: HistoryLike } = window): void {
    this.unbind();
    this.target = target;
    this.gen = this.options.newGeneration?.() ?? nextHistoryGeneration();
    this.snapshots = [cloneScreenSnapshot(first)];
    this.n = 0;
    this.bound = true;
    this.installGuardAndFirst();
    this.popListener = (event: PopStateEvent) => {
      this.onPopState(event.state);
    };
    target.addEventListener("popstate", this.popListener);
    this.activationListener = () => {
      this.ensureGuardAfterUserActivation();
    };
    target.addEventListener("pointerdown", this.activationListener, true);
    target.addEventListener("keydown", this.activationListener, true);
    this.emit();
  }

  unbind(): void {
    if (this.target && this.popListener) {
      this.target.removeEventListener("popstate", this.popListener);
    }
    if (this.target && this.activationListener) {
      this.target.removeEventListener("pointerdown", this.activationListener, true);
      this.target.removeEventListener("keydown", this.activationListener, true);
    }
    this.popListener = null;
    this.activationListener = null;
    this.target = null;
    this.bound = false;
  }

  navigate(next: ScreenState): boolean {
    if (!this.bound) {
      return false;
    }
    const current = this.snapshots[this.n];
    if (current && screenStatesEqual(current, next)) {
      return false;
    }
    if (!this.confirmLeave()) {
      return false;
    }
    this.snapshots = this.snapshots.slice(0, this.n + 1);
    this.n += 1;
    const stored = cloneScreenSnapshot(next);
    this.snapshots.push(stored);
    this.history.pushState({ gen: this.gen, n: this.n }, UNUSED_HISTORY_TITLE);
    this.options.apply(cloneScreenSnapshot(stored), "navigate");
    this.emit();
    return true;
  }

  /** Live fields (scroll, camera, pane sizes) replace the current entry and never create one. */
  patchCurrent(patch: (current: ScreenState) => ScreenState): void {
    const current = this.snapshots[this.n];
    if (!current) {
      return;
    }
    this.snapshots[this.n] = cloneScreenState(patch(current));
  }

  replaceCurrent(patch: (current: ScreenState) => ScreenState): void {
    this.patchCurrent(patch);
  }

  reset(snapshot: ScreenState = this.options.defaultSnapshot()): void {
    this.gen = this.options.newGeneration?.() ?? nextHistoryGeneration();
    const stored = cloneScreenSnapshot(snapshot);
    this.snapshots = [stored];
    this.n = 0;
    this.history.pushState({ gen: this.gen, n: 0 }, UNUSED_HISTORY_TITLE);
    this.options.apply(cloneScreenSnapshot(stored), "reset");
    this.emit();
  }

  private confirmLeave(): boolean {
    return confirmDiscardUnsaved(this.options.confirmDiscard);
  }

  private installGuardAndFirst(): void {
    this.history.replaceState({ gen: this.gen, guard: true }, UNUSED_HISTORY_TITLE);
    this.history.pushState({ gen: this.gen, n: 0 }, UNUSED_HISTORY_TITLE);
  }

  /**
   * Chrome's history-manipulation intervention skips same-document entries
   * added without a user activation. Re-install the guard on the first
   * pointer/key while still at state 0 so Back keeps localhost.
   */
  private ensureGuardAfterUserActivation(): void {
    if (this.n !== 0) {
      return;
    }
    this.installGuardAndFirst();
    if (this.activationListener && this.target) {
      this.target.removeEventListener("pointerdown", this.activationListener, true);
      this.target.removeEventListener("keydown", this.activationListener, true);
      this.activationListener = null;
    }
  }

  handlePopState(state: unknown): void {
    this.onPopState(state);
  }

  private onPopState(state: unknown): void {
    if (this.ignorePop > 0) {
      this.ignorePop -= 1;
      return;
    }
    if (!this.allowUnsavedPop && hasUnsavedInput()) {
      this.putCurrentEntryBack(state);
      if (!this.confirmLeave()) {
        return;
      }
      this.allowUnsavedPop = true;
      const targetN = this.targetIndex(state);
      this.history.go(targetN - this.n);
      return;
    }
    this.allowUnsavedPop = false;
    if (!isHistoryEntryState(state) || state.gen !== this.gen) {
      this.showFirstAndPush();
      return;
    }
    const snapshot = this.snapshots[state.n];
    if (!snapshot) {
      this.showFirstAndPush();
      return;
    }
    this.n = state.n;
    this.options.apply(cloneScreenSnapshot(snapshot), "restore");
    this.emit();
  }

  private putCurrentEntryBack(target: unknown): void {
    const targetN = this.targetIndex(target);
    const delta = this.n - targetN;
    if (delta === 0) {
      return;
    }
    this.ignorePop += 1;
    this.history.go(delta);
  }

  private targetIndex(state: unknown): number {
    if (isHistoryEntryState(state) && state.gen === this.gen) {
      return state.n;
    }
    return -1;
  }

  private showFirstAndPush(): void {
    const first = this.snapshots[0] ?? cloneScreenSnapshot(this.options.defaultSnapshot());
    this.snapshots[0] = first;
    this.snapshots = this.snapshots.slice(0, 1);
    this.n = 0;
    this.history.pushState({ gen: this.gen, n: 0 }, UNUSED_HISTORY_TITLE);
    this.options.apply(cloneScreenSnapshot(first), "restore");
    this.emit();
  }

  private emit(): void {
    for (const listener of [...this.listeners]) {
      listener();
    }
  }
}

export function createMemoryHistory(pop: (state: unknown) => void): HistoryLike & { entries: unknown[]; index: number } {
  const entries: unknown[] = [null];
  const memory = {
    entries,
    index: 0,
    get state() {
      return entries[memory.index];
    },
    pushState(data: unknown) {
      entries.splice(memory.index + 1);
      entries.push(data);
      memory.index = entries.length - 1;
    },
    replaceState(data: unknown) {
      entries[memory.index] = data;
    },
    back() {
      memory.go(-1);
    },
    forward() {
      memory.go(1);
    },
    go(delta: number) {
      const next = memory.index + delta;
      if (next === memory.index || next < 0 || next >= entries.length) {
        return;
      }
      memory.index = next;
      pop(entries[memory.index]);
    },
  };
  return memory;
}
