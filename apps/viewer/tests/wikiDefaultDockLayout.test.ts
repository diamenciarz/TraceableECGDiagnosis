import { describe, expect, it } from "vitest";

import {
  extractWikiDefaultDockLayout,
  restoreWikiTabStateForCase,
  wikiEffectiveDockLayoutForCase,
  wikiTabStateFromDockLayout,
} from "../src/components/wiki/wikiDockLayout";
import { normalizeUiPreferences, type UiPreferencesWritePatch } from "../src/utils/uiPreferences";
import {
  createWikiTabState,
  wikiCaseStoreKey,
  wikiOpenTab,
  WIKI_REPORT_TAB_ID,
} from "../src/components/wiki/wikiTabs";

const multiPanelLayout = {
  grid: {
    root: {
      type: "leaf",
      data: { id: "1", views: ["signal", "report", "graph"], activeView: "report" },
    },
    height: 480,
    width: 640,
    orientation: "HORIZONTAL",
  },
  panels: {
    signal: { id: "signal" },
    report: { id: "report" },
    graph: { id: "graph" },
    "diagnosis:STEMI": { id: "diagnosis:STEMI" },
    "patient_context:doc-1": { id: "patient_context:doc-1" },
  },
};

describe("wiki default dock layout", () => {
  it("stores only registry panel kinds when saving the default", () => {
    const extracted = extractWikiDefaultDockLayout(multiPanelLayout);
    expect(extracted).toBeDefined();
    expect(Object.keys(extracted?.panels as Record<string, unknown>).sort()).toEqual(
      ["graph", "report", "signal"],
    );
    const root = extracted?.grid as { root: { data: { views: string[]; activeView: string } } };
    expect(root.root.data.views).toEqual(["signal", "report", "graph"]);
    expect(root.root.data.activeView).toBe("report");
  });

  it("applies the default to a new case with the same panels and active tab", () => {
    const extracted = extractWikiDefaultDockLayout(multiPanelLayout);
    expect(extracted).toBeDefined();
    const state = restoreWikiTabStateForCase({
      stored: undefined,
      layout: undefined,
      defaultLayout: extracted,
    });
    expect(state.tabs.map((tab) => tab.id)).toEqual(["signal", "report", "graph"]);
    expect(state.activeTabId).toBe("report");
  });

  it("prefers a case layout over the default and falls back to signal-only without a default", () => {
    const caseKey = wikiCaseStoreKey("pt-a", "sig-1");
    const caseLayout = {
      grid: {
        root: { type: "leaf", data: { id: "1", views: ["timeline"], activeView: "timeline" } },
        height: 480,
        width: 640,
        orientation: "HORIZONTAL",
      },
      panels: { timeline: { id: "timeline" } },
    };
    const layouts = { [caseKey]: caseLayout };
    const defaultLayout = extractWikiDefaultDockLayout(multiPanelLayout);
    expect(
      wikiEffectiveDockLayoutForCase({
        layouts,
        caseKey,
        defaultLayout,
      }),
    ).toEqual(caseLayout);
    expect(
      restoreWikiTabStateForCase({
        stored: undefined,
        layout: caseLayout,
        defaultLayout,
      }).tabs.map((tab) => tab.id),
    ).toEqual(["timeline"]);

    expect(
      restoreWikiTabStateForCase({
        stored: undefined,
        layout: undefined,
        defaultLayout,
      }).activeTabId,
    ).toBe("report");

    expect(
      restoreWikiTabStateForCase({
        stored: undefined,
        layout: undefined,
        defaultLayout: undefined,
      }),
    ).toEqual(createWikiTabState());
  });

  it("round-trips the default layout through ui preferences normalization", () => {
    const extracted = extractWikiDefaultDockLayout(multiPanelLayout);
    const normalized = normalizeUiPreferences({ wiki_dock_default_layout: extracted });
    expect(normalized.wiki_dock_default_layout).toEqual(extracted);
    const legacy = normalizeUiPreferences({ graph_pane_height_ratio: 0.3 });
    expect(legacy.wiki_dock_default_layout).toBeUndefined();
    const cleared = normalizeUiPreferences({ wiki_dock_default_layout: null } satisfies UiPreferencesWritePatch);
    expect(cleared.wiki_dock_default_layout).toBeUndefined();
  });

  it("keeps default unchanged while a derived case tab list differs after edits", () => {
    const defaultLayout = extractWikiDefaultDockLayout(multiPanelLayout);
    expect(defaultLayout).toBeDefined();
    let caseState = wikiTabStateFromDockLayout(defaultLayout as typeof multiPanelLayout);
    caseState = wikiOpenTab(caseState, { type: "timeline", id: "timeline", label: "Timeline" });
    expect(caseState.tabs.map((tab) => tab.id)).toContain("timeline");
    expect(
      extractWikiDefaultDockLayout(defaultLayout as typeof multiPanelLayout)?.panels,
    ).toEqual(defaultLayout?.panels);
  });

  it("leaves only signal in the default snapshot when context and entity tabs were open at save time", () => {
    let state = wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" });
    state = wikiOpenTab(state, { type: "diagnosis", id: "LCx", label: "LCx" });
    state = wikiOpenTab(state, { type: "patient_context", id: "doc-9", label: "Doc" });
    const layout = {
      grid: {
        root: {
          type: "leaf",
          data: {
            id: "1",
            views: ["signal", "report", "diagnosis:LCx", "patient_context:doc-9"],
            activeView: WIKI_REPORT_TAB_ID,
          },
        },
        height: 480,
        width: 640,
        orientation: "HORIZONTAL",
      },
      panels: {
        signal: { id: "signal" },
        report: { id: "report" },
        "diagnosis:LCx": { id: "diagnosis:LCx" },
        "patient_context:doc-9": { id: "patient_context:doc-9" },
      },
    };
    const extracted = extractWikiDefaultDockLayout(layout);
    expect(Object.keys(extracted?.panels as Record<string, unknown>).sort()).toEqual(["report", "signal"]);
    expect(extracted && wikiTabStateFromDockLayout(extracted).tabs.map((tab) => tab.id)).toEqual(
      ["signal", "report"],
    );
    expect(extracted && wikiTabStateFromDockLayout(extracted).activeTabId).toBe(WIKI_REPORT_TAB_ID);
  });
});
