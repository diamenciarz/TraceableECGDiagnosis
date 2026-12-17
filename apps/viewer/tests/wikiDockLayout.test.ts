import { describe, expect, it } from "vitest";

import {
  collectWikiDockLayoutPanelIds,
  migrateLegacyWikiDockPanelIds,
  migrateWikiDockLayoutToCase,
  normalizeWikiDockLayoutSnapshot,
  parseWikiDockLayouts,
  pruneWikiDockLayout,
  wikiDockLayoutStructure,
  wikiDockPanelClosable,
  wikiDockTabSyncPlan,
  wikiTabStateFromDockLayout,
} from "../src/components/wiki/wikiDockLayout";
import {
  createWikiTabState,
  wikiNavigateTab,
  wikiOpenTab,
  WIKI_REPORT_TAB_ID,
} from "../src/components/wiki/wikiTabs";

describe("wikiDockLayout", () => {
  it("plans panel adds when tabs open", () => {
    const state = wikiOpenTab(createWikiTabState(), {
      type: "diagnosis",
      id: "STEMI",
      label: "STEMI",
    });
    const plan = wikiDockTabSyncPlan(state, ["signal"]);
    expect(plan.add).toEqual(["diagnosis:STEMI"]);
    expect(plan.remove).toEqual([]);
    const closed = wikiDockTabSyncPlan(createWikiTabState(), ["signal", "report"]);
    expect(closed.add).toEqual([]);
    expect(closed.remove).toEqual(["report"]);
  });

  it("treats a focused-tab change as the same dock structure", () => {
    const grouped = {
      grid: { root: { data: { activeView: "signal", views: ["signal", "report"] } } },
      panels: { signal: {}, report: {} },
    };
    const focused = {
      grid: { root: { data: { activeView: "report", views: ["signal", "report"] } } },
      panels: { signal: {}, report: {} },
    };
    const split = {
      grid: { root: { data: { views: ["report"] } } },
      panels: { report: {} },
    };
    expect(wikiDockLayoutStructure(grouped)).toBe(wikiDockLayoutStructure(focused));
    expect(wikiDockLayoutStructure(grouped)).not.toBe(wikiDockLayoutStructure(split));
  });

  it("makes every panel closable including the report", () => {
    expect(wikiDockPanelClosable(WIKI_REPORT_TAB_ID)).toBe(true);
    expect(wikiDockPanelClosable("diagnosis:STEMI")).toBe(true);
  });

  it("parses and restores per-run layout snapshots", () => {
    const layout = {
      grid: { root: { type: "branch", data: [] }, height: 480, width: 640, orientation: "HORIZONTAL" },
      panels: {
        report: { id: "report", contentComponent: "wikiTabPanel", title: "Report" },
        signal: { id: "signal", contentComponent: "wikiTabPanel", title: "Signal" },
      },
    };
    const parsed = parseWikiDockLayouts({
      "demo.graph\0sig-1": layout,
      bad: { panels: null },
    });
    expect(normalizeWikiDockLayoutSnapshot(null)).toBeUndefined();
    expect(normalizeWikiDockLayoutSnapshot([])).toBeUndefined();
    expect(normalizeWikiDockLayoutSnapshot({ panels: {}, grid: null })).toBeUndefined();
    expect(normalizeWikiDockLayoutSnapshot(layout)).toEqual({
      ...layout,
      panels: {
        report: { id: "report", contentComponent: "wikiTabPanel", title: "Report", closable: true },
        signal: { id: "signal", contentComponent: "wikiTabPanel", title: "Signal", closable: true },
      },
    });
    expect(Object.keys(parsed)).toEqual(["demo.graph\0sig-1"]);
    expect(collectWikiDockLayoutPanelIds(parsed["demo.graph\0sig-1"])).toEqual(["report", "signal"]);
  });

  it("prunes layout panels to match open tabs and unpins a legacy report", () => {
    const layout = {
      grid: {
        root: {
          type: "leaf",
          data: { id: "1", views: ["report", "signal", "graph"], activeView: "graph" },
        },
        height: 480,
        width: 640,
        orientation: "HORIZONTAL",
      },
      panels: {
        report: { id: "report", closable: false, params: { closable: false } },
        signal: { id: "signal" },
        graph: { id: "graph" },
      },
    };
    const pruned = pruneWikiDockLayout(layout, ["report", "signal"]);
    expect(collectWikiDockLayoutPanelIds(pruned).sort()).toEqual(["report", "signal"]);
    const root = pruned.grid as { root: { data: { views: string[] } } };
    expect(root.root.data.views).toEqual(["report", "signal"]);
    const report = pruned.panels as { report: { closable: boolean; params: { closable: boolean } } };
    expect(report.report.closable).toBe(true);
    expect(report.report.params.closable).toBe(true);
  });

  it("migrates a legacy per-run layout to its case key", () => {
    const layout = {
      grid: { root: { type: "branch", data: [] }, height: 480, width: 640, orientation: "HORIZONTAL" },
      panels: {
        report: { id: "report" },
        signal: { id: "signal" },
      },
    };
    const runKey = "demo.graph\0sig-1";
    const caseKey = "ptb_xl\0sig-1";
    const migrated = migrateWikiDockLayoutToCase({ [runKey]: layout }, caseKey, runKey);
    expect(migrated.migrated).toBe(true);
    expect(migrated.layouts[caseKey]).toEqual(layout);
    expect(migrated.layouts[runKey]).toBeUndefined();
  });

  it("rebuilds tab state from a legacy pinned-report layout", () => {
    const layout = {
      grid: {
        root: {
          type: "leaf",
          data: { id: "1", views: ["report", "signal"], activeView: "signal" },
        },
        height: 480,
        width: 640,
        orientation: "HORIZONTAL",
      },
      panels: {
        report: { id: "report" },
        signal: { id: "signal" },
      },
    };
    const state = wikiTabStateFromDockLayout(layout);
    expect(state.tabs.map((tab) => tab.id)).toEqual(["report", "signal"]);
    expect(state.activeTabId).toBe("signal");
  });

  it("migrates legacy node_details dock panels to details and dedupes views", () => {
    const layout = {
      grid: {
        root: {
          type: "leaf",
          data: {
            id: "1",
            views: ["signal", "node_details", "details"],
            activeView: "node_details",
          },
        },
      },
      panels: {
        signal: { id: "signal" },
        node_details: { id: "node_details", title: "Node details" },
        details: { id: "details", title: "Details" },
      },
    };
    const migrated = migrateLegacyWikiDockPanelIds(layout);
    expect(collectWikiDockLayoutPanelIds(migrated).sort()).toEqual(["details", "signal"]);
    const root = migrated.grid as { root: { data: { views: string[]; activeView: string } } };
    expect(root.root.data.views).toEqual(["signal", "details"]);
    expect(root.root.data.activeView).toBe("details");
  });

  it("keeps tab history when only dock group placement changes", () => {
    let state = wikiOpenTab(createWikiTabState(), { type: "diagnosis", id: "LCx", label: "LCx" });
    state = wikiNavigateTab(state, "diagnosis:LCx", { type: "feature", id: "age", label: "Age" });
    const history = state.tabs.find((tab) => tab.id === "diagnosis:LCx")?.history;
    const plan = wikiDockTabSyncPlan(state, ["signal"]);
    expect(plan.add).toEqual(["diagnosis:LCx"]);
    expect(state.tabs.find((tab) => tab.id === "diagnosis:LCx")?.history).toEqual(history);
  });
});
