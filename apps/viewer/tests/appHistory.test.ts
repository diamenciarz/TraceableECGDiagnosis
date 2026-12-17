import { afterEach, describe, expect, it, vi } from "vitest";

import {
  AppHistory,
  cloneScreenState,
  createMemoryHistory,
  defaultScreenState,
  emptyScreenFlags,
  isGuardState,
  isHistoryEntryState,
  migrateLegacyScreenStores,
  parseScreenState,
  screenSnapshotsEqual,
  screenWikiFromTabState,
  wikiTabStateFromScreen,
  type ScreenState,
} from "../src/appHistory";
import {
  cacheInputsGeneration,
  notifyCacheInputsChanged,
  resetCacheInputsChangedForTests,
  subscribeCacheInputsChanged,
} from "../src/cacheInputEvents";
import {
  collectDockLeafGroups,
  countEmptyDockGroups,
  migrateLegacyWikiDockPanelIds,
  pruneWikiDockLayout,
  wikiDockLayoutStructure,
} from "../src/components/wiki/wikiDockLayout";
import {
  createWikiTabState,
  normalizeWikiTabStateForLoad,
  parseWikiTabState,
  wikiOpenTab,
  wikiSetTabScroll,
  WIKI_DETAILS_TAB_ID,
  WIKI_SIGNAL_TAB_ID,
} from "../src/components/wiki/wikiTabs";
import {
  confirmDiscardUnsaved,
  DISCARD_UNSAVED_PROMPT,
  hasUnsavedInput,
  registerUnsavedReporter,
  resetUnsavedInputForTests,
} from "../src/unsavedInput";

function snapshot(
  patch: Partial<ScreenState["flags"]> = {},
  wiki = createWikiTabState(),
  dock: ScreenState["wiki"]["dock"] = undefined,
): ScreenState {
  const base = defaultScreenState();
  return {
    ...base,
    flags: { ...emptyScreenFlags(), ...patch },
    wiki: screenWikiFromTabState(base.wiki.caseKey, wiki, dock),
  };
}

function createSession(confirmDiscard?: () => boolean) {
  const applied: Array<{ snapshot: ScreenState; reason: string }> = [];
  let app!: AppHistory;
  const memory = createMemoryHistory((state) => {
    app.handlePopState(state);
  });
  app = new AppHistory(memory, {
    apply: (next, reason) => {
      applied.push({ snapshot: cloneScreenState(next), reason });
    },
    defaultSnapshot: () => snapshot(),
    confirmDiscard,
  });
  const host = {
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    history: memory,
  } as unknown as Window & { history: typeof memory };
  app.bind(snapshot(), host);
  return { app, memory, applied };
}

afterEach(() => {
  resetCacheInputsChangedForTests();
  resetUnsavedInputForTests();
});

describe("appHistory", () => {
  it("replaceState the load entry to the guard and pushState state 0 on top, URL unchanged", () => {
    const { app, memory } = createSession();
    expect(isGuardState(memory.entries[0])).toBe(true);
    expect(isHistoryEntryState(memory.entries[1])).toBe(true);
    expect(memory.entries[1]).toEqual({ gen: app.generation(), n: 0 });
    expect(memory.index).toBe(1);
    expect(app.currentIndex()).toBe(0);
    expect(app.canBack()).toBe(false);
    expect(app.canForward()).toBe(false);
  });

  it("each kind of screen change pushes exactly one entry", () => {
    const { app, memory } = createSession();
    const wikiOpen = wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" });
    const wikiFocus = { ...wikiOpen, activeTabId: WIKI_SIGNAL_TAB_ID };
    const dock = { grid: { root: { data: { activeView: "report" } } }, panels: { report: {} } };

    expect(app.navigate(snapshot({ patientContextOpen: true }))).toBe(true);
    expect(app.navigate(snapshot({ diagnoseOpen: true }))).toBe(true);
    expect(app.navigate(snapshot({}, wikiOpen))).toBe(true);
    expect(app.navigate(snapshot({}, wikiFocus))).toBe(true);
    expect(app.navigate(snapshot({}, wikiFocus, dock))).toBe(true);

    const entries = memory.entries.filter(isHistoryEntryState);
    expect(entries.map((entry) => entry.n)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(app.currentIndex()).toBe(5);
  });

  it("does not push when the snapshot is unchanged", () => {
    const { app, memory } = createSession();
    const open = snapshot({ patientContextOpen: true });
    expect(app.navigate(open)).toBe(true);
    const length = memory.entries.length;
    expect(app.navigate(open)).toBe(false);
    expect(memory.entries.length).toBe(length);
  });

  it("popstate to n restores the panel, tabs, active tab and layout, and pushes nothing", () => {
    const { app, memory, applied } = createSession();
    const tabs = wikiOpenTab(createWikiTabState(), { type: "graph", id: "graph", label: "Graph" });
    const layout = { grid: { root: { data: { activeView: "graph" } } }, panels: { graph: {} } };
    app.navigate(snapshot({ homeOpen: false }, tabs, layout));
    const pushed = memory.entries.length;
    applied.length = 0;
    memory.back();
    expect(memory.entries.length).toBe(pushed);
    expect(applied).toHaveLength(1);
    expect(applied[0]?.reason).toBe("restore");
    expect(applied[0]?.snapshot.flags.homeOpen).toBe(true);
    expect(applied[0]?.snapshot.wiki.focusedTabId).toBe(WIKI_SIGNAL_TAB_ID);
    applied.length = 0;
    memory.forward();
    expect(memory.entries.length).toBe(pushed);
    expect(applied[0]?.snapshot.flags.homeOpen).toBe(false);
    expect(applied[0]?.snapshot.wiki.focusedTabId).toBe("graph");
    expect(applied[0]?.snapshot.wiki.dock).toEqual(layout);
  });

  it("Back then Forward returns to the same snapshot", () => {
    const { app, memory } = createSession();
    const open = snapshot({ selectKbOpen: true });
    app.navigate(open);
    memory.back();
    memory.forward();
    expect(screenSnapshotsEqual(app.currentSnapshot()!, open)).toBe(true);
    expect(app.currentIndex()).toBe(1);
  });

  it("a new change after Back drops the Forward snapshots", () => {
    const { app, memory } = createSession();
    app.navigate(snapshot({ patientContextOpen: true }));
    app.navigate(snapshot({ diagnoseOpen: true }));
    memory.back();
    expect(app.canForward()).toBe(true);
    app.navigate(snapshot({ builderOpen: true }));
    expect(app.canForward()).toBe(false);
    expect(app.currentIndex()).toBe(2);
    expect(app.snapshotAt(2)?.flags.builderOpen).toBe(true);
    expect(app.snapshotAt(3)).toBeUndefined();
  });

  it("a stale-generation or guard entry opens the default view and stays on the first state", () => {
    const { app, memory, applied } = createSession();
    app.navigate(snapshot({ patientContextOpen: true }));
    applied.length = 0;
    memory.back();
    memory.back();
    expect(isGuardState(memory.state) || isHistoryEntryState(memory.state)).toBe(true);
    expect(applied.at(-1)?.snapshot.flags).toEqual(emptyScreenFlags());
    expect(app.currentIndex()).toBe(0);
    expect(isHistoryEntryState(memory.state)).toBe(true);
    expect((memory.state as { n: number }).n).toBe(0);

    const gen = app.generation();
    memory.pushState({ gen: gen - 1, n: 9 }, "");
    applied.length = 0;
    app.handlePopState({ gen: gen - 1, n: 9 });
    expect(applied.at(-1)?.snapshot.flags.homeOpen).toBe(true);
    expect(app.currentIndex()).toBe(0);
    expect(memory.state).toEqual({ gen, n: 0 });
  });

  it("a cache reset starts a new generation and shows the default view", () => {
    const { app, applied } = createSession();
    const firstGen = app.generation();
    app.navigate(snapshot({ patientContextOpen: true }));
    applied.length = 0;
    app.reset();
    expect(app.generation()).not.toBe(firstGen);
    expect(app.currentIndex()).toBe(0);
    expect(applied.at(-1)?.reason).toBe("reset");
    expect(applied.at(-1)?.snapshot.flags).toEqual(emptyScreenFlags());
    expect(app.canForward()).toBe(false);
  });

  it("pressing Back three times on the first state stays at the first state, before and after a cache reset", () => {
    const { app, memory } = createSession();
    memory.back();
    memory.back();
    memory.back();
    expect(app.currentIndex()).toBe(0);
    expect(isHistoryEntryState(memory.state) && memory.state.n === 0).toBe(true);

    app.navigate(snapshot({ compareOpen: true }));
    app.reset();
    memory.back();
    memory.back();
    memory.back();
    expect(app.currentIndex()).toBe(0);
    expect(app.currentSnapshot()?.flags.compareOpen).toBe(false);
    expect(isHistoryEntryState(memory.state) && memory.state.n === 0).toBe(true);
  });

  it("scroll is stored with the tab and does not create an entry", () => {
    const { app, memory } = createSession();
    const length = memory.entries.length;
    app.patchCurrent((current) => ({
      ...current,
      wiki: screenWikiFromTabState(
        current.wiki.caseKey,
        wikiSetTabScroll(wikiTabStateFromScreen(current.wiki), WIKI_SIGNAL_TAB_ID, { top: 80, left: 0 }),
        current.wiki.dock,
      ),
    }));
    expect(memory.entries.length).toBe(length);
    expect(app.currentSnapshot()?.wiki.tabs[0]?.scroll.top).toBe(80);
    app.navigate(snapshot({ patientContextOpen: true }));
    memory.back();
    expect(app.currentSnapshot()?.wiki.tabs[0]?.scroll.top).toBe(80);
    expect(parseWikiTabState({
      tabs: [{ id: "signal", kind: "signal", history: [{ type: "signal", id: "signal" }], cursor: 0, scrollTop: 80 }],
      activeTabId: "signal",
    })?.tabs[0]?.scroll).toEqual({ top: 80, left: 0 });
  });

  it("opening Manage Patient Context and then history.back() returns to the previous screen", () => {
    const { app, memory, applied } = createSession();
    app.navigate(snapshot({ patientContextOpen: true }));
    expect(app.currentSnapshot()?.flags.patientContextOpen).toBe(true);
    applied.length = 0;
    memory.back();
    expect(applied.at(-1)?.snapshot.flags.patientContextOpen).toBe(false);
    expect(applied.at(-1)?.snapshot.flags.homeOpen).toBe(true);
  });

  it("leaving a panel with unsaved input asks first, and cancelling keeps the panel", () => {
    const ask = vi.fn(() => false);
    const { app, memory, applied } = createSession(ask);
    app.navigate(snapshot({ patientContextOpen: true }));
    const stop = registerUnsavedReporter(() => true);
    applied.length = 0;
    memory.back();
    expect(ask).toHaveBeenCalled();
    expect(app.currentIndex()).toBe(1);
    expect(app.currentSnapshot()?.flags.patientContextOpen).toBe(true);
    expect(applied.filter((item) => item.reason === "restore")).toHaveLength(0);
    stop();
  });

  it("confirming unsaved input restores the target state", () => {
    const ask = vi.fn(() => true);
    const { app, memory, applied } = createSession(ask);
    app.navigate(snapshot({ patientContextOpen: true }));
    const stop = registerUnsavedReporter(() => true);
    applied.length = 0;
    memory.back();
    expect(ask).toHaveBeenCalled();
    expect(app.currentIndex()).toBe(0);
    expect(applied.at(-1)?.snapshot.flags.patientContextOpen).toBe(false);
    stop();
  });

  it("re-installs the guard on the first user activation while still at state 0", () => {
    const { app, memory } = createSession();
    const gen = app.generation();
    memory.replaceState({ gen, n: 0 }, "");
    expect(memory.entries).toHaveLength(2);
    const host = {
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      history: memory,
    } as unknown as Window & { history: typeof memory };
    void host;
    app.bind(snapshot(), {
      addEventListener: (_type: string, listener: EventListenerOrEventListenerObject) => {
        if (_type === "pointerdown" && typeof listener === "function") {
          listener(new Event("pointerdown"));
        }
      },
      removeEventListener: () => undefined,
      history: memory,
    } as unknown as Window & { history: typeof memory });
    expect(isGuardState(memory.entries[memory.index - 1])).toBe(true);
    expect(memory.state).toEqual({ gen: app.generation(), n: 0 });
  });

  it("normalizes legacy node_details wiki tabs when restoring snapshots", () => {
    const legacy = parseWikiTabState({
      activeTabId: "node_details",
      tabs: [{ id: "node_details", kind: "node_details", cursor: 0, history: [{ type: "node_details", id: "node_details" }] }],
    });
    expect(legacy).toBeDefined();
    const normalized = normalizeWikiTabStateForLoad(legacy!);
    expect(normalized.activeTabId).toBe(WIKI_DETAILS_TAB_ID);
    expect(normalized.tabs).toHaveLength(1);
    expect(normalized.tabs[0]?.kind).toBe("details");
    const dock = migrateLegacyWikiDockPanelIds({
      grid: { root: { data: { activeView: "node_details", views: ["node_details"] } } },
      panels: { node_details: { id: "node_details" } },
    });
    expect(Object.keys(dock.panels as object)).toEqual(["details"]);
  });

  it("does not push when the dock JSON equals the current entry", () => {
    const { app, memory } = createSession();
    const dock = { grid: { root: { data: { views: ["signal"], activeView: "signal" } } }, panels: { signal: {} } };
    const withDock = snapshot({}, createWikiTabState(), dock);
    expect(app.navigate(withDock)).toBe(true);
    const length = memory.entries.length;
    expect(app.navigate(withDock)).toBe(false);
    expect(memory.entries.length).toBe(length);
  });

  it("dragging a tab to a new right group adds one entry; Back and Forward restore groups", () => {
    const { app, memory } = createSession();
    const tabs = wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" });
    const oneGroup = {
      grid: { root: { type: "leaf", data: { id: "1", views: ["signal", "report"], activeView: "signal" } } },
      panels: { signal: {}, report: {} },
    };
    const twoGroups = {
      grid: {
        root: {
          type: "branch",
          data: [
            { type: "leaf", data: { id: "1", views: ["signal"], activeView: "signal" } },
            { type: "leaf", data: { id: "2", views: ["report"], activeView: "report" } },
          ],
        },
        orientation: "HORIZONTAL",
      },
      panels: { signal: {}, report: {} },
    };
    app.navigate(snapshot({}, tabs, oneGroup));
    const beforeDrag = app.currentIndex();
    expect(app.navigate(snapshot({}, tabs, twoGroups))).toBe(true);
    expect(app.currentIndex()).toBe(beforeDrag + 1);
    expect(collectDockLeafGroups(app.currentSnapshot()?.wiki.dock).map((views) => [...views].sort())).toEqual([
      ["signal"],
      ["report"],
    ]);
    memory.back();
    const afterBack = app.currentSnapshot()?.wiki.dock;
    expect(collectDockLeafGroups(afterBack)).toHaveLength(1);
    expect(countEmptyDockGroups(afterBack)).toBe(0);
    expect(collectDockLeafGroups(afterBack)[0]?.sort()).toEqual(["report", "signal"]);
    memory.forward();
    const afterForward = collectDockLeafGroups(app.currentSnapshot()?.wiki.dock);
    expect(afterForward).toHaveLength(2);
    expect(afterForward[1]).toEqual(["report"]);
  });

  it("scroll then Back/Forward restores scrollTop and adds 0 entries", () => {
    const { app, memory } = createSession();
    const start = memory.entries.length;
    app.replaceCurrent((current) => ({
      ...current,
      wiki: screenWikiFromTabState(
        current.wiki.caseKey,
        wikiSetTabScroll(wikiTabStateFromScreen(current.wiki), WIKI_SIGNAL_TAB_ID, { top: 120, left: 4 }),
        current.wiki.dock,
      ),
    }));
    expect(memory.entries.length).toBe(start);
    app.navigate(snapshot({ patientContextOpen: true }));
    memory.back();
    expect(app.currentSnapshot()?.wiki.tabs[0]?.scroll).toEqual({ top: 120, left: 4 });
    memory.forward();
    memory.back();
    expect(memory.entries.length).toBe(start + 1);
    expect(app.currentSnapshot()?.wiki.tabs[0]?.scroll.top).toBe(120);
  });

  it("an invalid snapshot falls back to the default layout without a partial apply", () => {
    const fallback = {
      grid: { root: { type: "leaf", data: { views: ["signal"], activeView: "signal" } } },
      panels: { signal: {} },
    };
    const applied: ScreenState[] = [];
    let app!: AppHistory;
    const memory = createMemoryHistory((state) => app.handlePopState(state));
    app = new AppHistory(memory, {
      apply: (next) => {
        applied.push(cloneScreenState(next));
      },
      defaultSnapshot: () => snapshot({}, createWikiTabState(), fallback),
    });
    const host = {
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      history: memory,
    } as unknown as Window & { history: typeof memory };
    app.bind(snapshot({}, createWikiTabState(), fallback), host);
    const invalid = snapshot({}, wikiOpenTab(createWikiTabState(), { type: "report", id: "report" }), {
      panels: { report: {} },
    } as never);
    app.navigate(invalid);
    memory.back();
    expect(applied.at(-1)?.wiki.dock).toEqual(fallback);
    expect(countEmptyDockGroups(applied.at(-1)?.wiki.dock)).toBe(0);
  });

  it("migrates old prefs wiki_tab_stores + node_details to one ScreenState", () => {
    const migrated = migrateLegacyScreenStores(
      {
        "pt\0sig": parseWikiTabState({
          activeTabId: "node_details",
          tabs: [{
            id: "node_details",
            kind: "node_details",
            cursor: 0,
            history: [{ type: "node_details", id: "node_details" }],
          }],
        })!,
      },
      {
        "pt\0sig": {
          grid: { root: { data: { activeView: "node_details", views: ["node_details"] } } },
          panels: { node_details: { id: "node_details" } },
        },
      },
    );
    const state = migrated["pt\0sig"];
    expect(state.v).toBe(2);
    expect(state.wiki.focusedTabId).toBe(WIKI_DETAILS_TAB_ID);
    expect(state.wiki.tabs[0]?.kind).toBe("details");
    expect(Object.keys(state.wiki.dock?.panels as object)).toEqual(["details"]);
    const parsed = parseScreenState(state, "pt\0sig");
    expect(parsed?.wiki.tabs[0]?.id).toBe(WIKI_DETAILS_TAB_ID);
  });
});

describe("cacheInputEvents", () => {
  it("advances one generation for any cache-input change", () => {
    const seen: number[] = [];
    const stop = subscribeCacheInputsChanged((value) => {
      seen.push(value);
    });
    expect(cacheInputsGeneration()).toBe(0);
    expect(notifyCacheInputsChanged()).toBe(1);
    expect(notifyCacheInputsChanged()).toBe(2);
    expect(seen).toEqual([1, 2]);
    stop();
  });
});

describe("unsavedInput", () => {
  it("asks only when a reporter is dirty", () => {
    expect(hasUnsavedInput()).toBe(false);
    expect(confirmDiscardUnsaved(() => {
      throw new Error("should not ask");
    })).toBe(true);
    const stop = registerUnsavedReporter(() => true);
    const ask = vi.fn(() => false);
    expect(confirmDiscardUnsaved(ask)).toBe(false);
    expect(ask).toHaveBeenCalled();
    stop();
    expect(DISCARD_UNSAVED_PROMPT.length).toBeGreaterThan(0);
  });
});

describe("wikiDockLayoutStructure", () => {
  it("drops groups with empty views", () => {
    const layout = {
      grid: {
        root: {
          type: "branch",
          data: [
            { type: "leaf", data: { id: "1", views: ["signal"], activeView: "signal" } },
            { type: "leaf", data: { id: "2", views: [], activeView: undefined } },
          ],
        },
      },
      panels: { signal: {} },
    };
    const pruned = pruneWikiDockLayout(layout, ["signal"]);
    expect(collectDockLeafGroups(pruned)).toEqual([["signal"]]);
    expect(countEmptyDockGroups(pruned)).toBe(0);
  });

  it("ignores activeView so a tab click is not a dock drop", () => {
    const a = { grid: { root: { data: { activeView: "signal", views: ["signal", "report"] } } }, panels: { signal: {}, report: {} } };
    const b = { grid: { root: { data: { activeView: "report", views: ["signal", "report"] } } }, panels: { signal: {}, report: {} } };
    const moved = { grid: { root: { data: { views: ["report"] } } }, panels: { report: {} } };
    expect(wikiDockLayoutStructure(a)).toBe(wikiDockLayoutStructure(b));
    expect(wikiDockLayoutStructure(a)).not.toBe(wikiDockLayoutStructure(moved));
  });
});
