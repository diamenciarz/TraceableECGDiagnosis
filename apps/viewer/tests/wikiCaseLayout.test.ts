import { describe, expect, it } from "vitest";

import {
  migrateWikiDockLayoutToCase,
  migrateWikiTabStoreToCase,
  restoreWikiTabStateForCase,
  wikiTabStateFromDockLayout,
} from "../src/components/wiki/wikiDockLayout";
import {
  createWikiTabState,
  parseWikiTabStores,
  wikiCaseStoreKey,
  wikiOpenTab,
  wikiRunStoreKey,
} from "../src/components/wiki/wikiTabs";

const layout = {
  grid: {
    root: {
      type: "leaf",
      data: { id: "1", views: ["signal", "report"], activeView: "report" },
    },
    height: 480,
    width: 640,
    orientation: "HORIZONTAL",
  },
  panels: {
    signal: { id: "signal" },
    report: { id: "report" },
  },
};

describe("per-case wiki layout", () => {
  it("restores the same open tabs and active tab for a case", () => {
    const caseKey = wikiCaseStoreKey("ptb_xl", "sig-1");
    let state = wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" });
    state = wikiOpenTab(state, { type: "graph", id: "graph", label: "Graph" });
    const parsed = parseWikiTabStores({ [caseKey]: state });
    const restored = restoreWikiTabStateForCase({ stored: parsed[caseKey], layout });
    expect(restored.tabs.map((tab) => tab.id)).toEqual(["signal", "report", "graph"]);
    expect(restored.activeTabId).toBe("graph");
  });

  it("keeps a case layout across a rerun and shows the latest run path for a report tab", () => {
    const caseKey = wikiCaseStoreKey("ptb_xl", "sig-1");
    const firstRunKey = wikiRunStoreKey("demo.graph", "sig-1");
    const migrated = migrateWikiDockLayoutToCase({ [firstRunKey]: layout }, caseKey, firstRunKey);
    expect(migrated.layouts[caseKey]).toBeDefined();
    const tabs = migrateWikiTabStoreToCase({}, caseKey, firstRunKey);
    expect(tabs.migrated).toBe(false);
    const restored = restoreWikiTabStateForCase({
      stored: undefined,
      layout: migrated.layouts[caseKey],
    });
    expect(restored.tabs.map((tab) => tab.id)).toEqual(["signal", "report"]);
    expect(restored.activeTabId).toBe("report");
    const again = restoreWikiTabStateForCase({
      stored: restored,
      layout: migrated.layouts[caseKey],
    });
    expect(again.tabs.map((tab) => tab.id)).toEqual(restored.tabs.map((tab) => tab.id));
  });

  it("rebuilds tab groups from a stored dock layout when tab state is missing", () => {
    const state = wikiTabStateFromDockLayout(layout);
    expect(state.tabs.map((tab) => tab.id)).toEqual(["signal", "report"]);
    expect(state.activeTabId).toBe("report");
  });
});
