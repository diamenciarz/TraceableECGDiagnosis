import { describe, expect, it } from "vitest";

import {
  createPanelTab,
  createWikiTabState,
  entityTabId,
  parseWikiTarget,
  parseWikiTabState,
  wikiActivateTab,
  wikiActiveTab,
  wikiBackTab,
  wikiBreadcrumb,
  wikiCanGoBack,
  wikiCanGoForward,
  wikiCaseStoreKey,
  isPersistedWikiStoreKey,
  wikiCategoryTabId,
  wikiCategoryTarget,
  wikiCloseTab,
  wikiForwardTab,
  wikiGoToHistoryIndex,
  wikiNavigateTab,
  wikiOpenTab,
  wikiMappingReviewTarget,
  wikiPanelContentReady,
  wikiPatientContextHighlightTarget,
  wikiPatientContextTarget,
  wikiRunStoreKey,
  wikiSetTabScroll,
  wikiTabCanClose,
  wikiTabLabel,
  wikiTargetLabel,
  wikiOfferedPanelKinds,
  pruneWikiTabState,
  parseWikiTabStores,
  PATIENT_CONTEXT_PAGE_TYPE,
  PATIENT_CONTEXT_INDEX_ID,
  SIGNAL_CONTEXT_PAGE_TYPE,
  WIKI_DETAILS_TAB_ID,
  WIKI_GRAPH_TAB_ID,
  WIKI_PANEL_CATEGORY,
  WIKI_PANEL_KINDS,
  WIKI_PANEL_REGISTRY,
  WIKI_REPORT_TAB_ID,
  WIKI_SIGNAL_TAB_ID,
  type WikiTarget,
} from "../src/components/wiki/wikiTabs";
import { emptyCaseSessionState } from "../src/utils/caseSession";

describe("wikiTabs", () => {
  it("lists every panel kind with its id, title and the Panels category", () => {
    expect(WIKI_PANEL_KINDS).toEqual([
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
    ]);
    for (const kind of WIKI_PANEL_KINDS) {
      const spec = WIKI_PANEL_REGISTRY[kind];
      expect(spec.id).toBe(kind);
      expect(spec.title.trim().length).toBeGreaterThan(0);
      expect(spec.category).toBe(WIKI_PANEL_CATEGORY);
      expect(spec.requiredStage.trim().length).toBeGreaterThan(0);
    }
  });

  it("opens panel content only after its required stage is done", () => {
    const stages = emptyCaseSessionState().stages;
    expect(wikiPanelContentReady(stages, "report")).toBe(false);
    expect(wikiPanelContentReady(stages, "rule_cards")).toBe(false);
    stages.math.state = "done";
    expect(wikiPanelContentReady(stages, "rule_cards")).toBe(true);
    stages.mapping = { state: "action_required" };
    expect(wikiPanelContentReady(stages, "graph")).toBe(false);
    expect(wikiPanelContentReady(stages, "mapping_review")).toBe(true);
  });

  it("starts with only the signal tab", () => {
    const state = createWikiTabState();
    expect(state.activeTabId).toBe(WIKI_SIGNAL_TAB_ID);
    expect(state.tabs.map((tab) => tab.id)).toEqual([WIKI_SIGNAL_TAB_ID]);
    expect(state.recentlyClosed).toEqual([]);
    expect(wikiCanGoBack(state, WIKI_SIGNAL_TAB_ID)).toBe(false);
    expect(wikiCanGoForward(state, WIKI_SIGNAL_TAB_ID)).toBe(false);
    expect(wikiBreadcrumb(state, "missing")).toEqual([]);
    expect(wikiActivateTab(state, "missing")).toBe(state);
    expect(wikiActiveTab(state)?.id).toBe(WIKI_SIGNAL_TAB_ID);
  });

  it("closes every panel kind and records recentlyClosed newest first without duplicates", () => {
    let state = createWikiTabState();
    for (const kind of WIKI_PANEL_KINDS) {
      state = wikiOpenTab(state, { type: kind, id: kind, label: WIKI_PANEL_REGISTRY[kind].title });
    }
    expect(state.tabs).toHaveLength(WIKI_PANEL_KINDS.length);
    for (const tab of state.tabs) {
      expect(wikiTabCanClose(tab)).toBe(true);
    }
    const closedIds: string[] = [];
    for (const kind of WIKI_PANEL_KINDS) {
      const id = WIKI_PANEL_REGISTRY[kind].id;
      state = wikiCloseTab(state, id);
      closedIds.push(id);
    }
    expect(state.tabs).toEqual([]);
    expect(state.recentlyClosed.map((item) => item.id)).toEqual([...closedIds].reverse());
    state = wikiOpenTab(state, { type: "report", id: "report", label: "Report" });
    state = wikiCloseTab(state, WIKI_REPORT_TAB_ID);
    state = wikiOpenTab(state, { type: "report", id: "report", label: "Report" });
    state = wikiCloseTab(state, WIKI_REPORT_TAB_ID);
    expect(state.recentlyClosed[0]?.id).toBe("report");
    expect(state.recentlyClosed.filter((item) => item.id === "report")).toHaveLength(1);
  });

  it("reopens a closed tab and restores its history", () => {
    const view: WikiTarget = {
      type: "graph",
      id: "nodes:a+b",
      label: "Scope",
      nodeIds: ["a", "b"],
    };
    let state = wikiOpenTab(createWikiTabState(), { type: "graph", id: "graph", label: "Graph" });
    state = wikiNavigateTab(state, WIKI_GRAPH_TAB_ID, view);
    expect(wikiBreadcrumb(state, WIKI_GRAPH_TAB_ID).map((crumb) => crumb.label)).toEqual([
      "Graph",
      "Scope",
    ]);
    state = wikiCloseTab(state, WIKI_GRAPH_TAB_ID);
    expect(state.tabs.some((tab) => tab.id === WIKI_GRAPH_TAB_ID)).toBe(false);
    state = wikiOpenTab(state, view);
    const tab = state.tabs.find((entry) => entry.id === WIKI_GRAPH_TAB_ID);
    expect(tab).toBeDefined();
    expect(state.activeTabId).toBe(WIKI_GRAPH_TAB_ID);
    expect(tab?.history.map((item) => item.id)).toEqual(["graph", "nodes:a+b"]);
    expect(tab?.history[tab.cursor]?.label).toBe("Scope");
  });

  it("opens entity tabs by type:id and focuses an existing tab", () => {
    const target: WikiTarget = { type: "diagnosis", id: "STEMI", label: "STEMI" };
    const opened = wikiOpenTab(createWikiTabState(), target);
    expect(opened.tabs).toHaveLength(2);
    expect(opened.activeTabId).toBe(entityTabId(target));
    const again = wikiOpenTab(opened, { type: "diagnosis", id: "STEMI" });
    expect(again.tabs).toHaveLength(2);
    expect(again.activeTabId).toBe(entityTabId(target));
    const withBlock = wikiOpenTab(again, { type: "diagnosis", id: "STEMI", block: "STEMI" });
    const tab = withBlock.tabs.find((entry) => entry.id === entityTabId(target));
    expect(tab?.history[tab.cursor]?.block).toBe("STEMI");
  });

  it("navigates back and forward within a tab history", () => {
    const first: WikiTarget = { type: "diagnosis", id: "A", label: "A" };
    const second: WikiTarget = { type: "feature", id: "qrs", label: "QRS" };
    let state = wikiOpenTab(createWikiTabState(), first);
    const tabId = entityTabId(first);
    state = wikiNavigateTab(state, tabId, second);
    expect(wikiCanGoBack(state, tabId)).toBe(true);
    expect(wikiCanGoForward(state, tabId)).toBe(false);
    expect(wikiBreadcrumb(state, tabId).map((crumb) => crumb.label)).toEqual(["A", "QRS"]);
    state = wikiBackTab(state, tabId);
    expect(wikiCanGoForward(state, tabId)).toBe(true);
    expect(wikiBreadcrumb(state, tabId).map((crumb) => crumb.label)).toEqual(["A"]);
    state = wikiForwardTab(state, tabId);
    expect(wikiBreadcrumb(state, tabId).map((crumb) => crumb.label)).toEqual(["A", "QRS"]);
  });

  it("opens and focuses category tabs without duplicating", () => {
    const target = wikiCategoryTarget("feature", "Feature");
    let state = wikiOpenTab(createWikiTabState(), target);
    expect(state.activeTabId).toBe(wikiCategoryTabId("feature"));
    expect(state.tabs.filter((tab) => tab.id === wikiCategoryTabId("feature"))).toHaveLength(1);
    state = wikiOpenTab(state, target);
    expect(state.tabs.filter((tab) => tab.id === wikiCategoryTabId("feature"))).toHaveLength(1);
    expect(state.activeTabId).toBe(wikiCategoryTabId("feature"));
  });

  it("jumps breadcrumb crumbs to a prior history index", () => {
    const tabId = entityTabId({ type: "diagnosis", id: "root", label: "Root" });
    let state = wikiOpenTab(createWikiTabState(), { type: "diagnosis", id: "root", label: "Root" });
    state = wikiNavigateTab(state, tabId, { type: "diagnosis", id: "child", label: "Child" });
    state = wikiNavigateTab(state, tabId, { type: "feature", id: "age", label: "Age" });
    state = wikiGoToHistoryIndex(state, tabId, 0);
    expect(wikiBreadcrumb(state, tabId).map((crumb) => crumb.label)).toEqual(["Root"]);
  });

  it("activates and re-adds closed report, signal, and graph tabs from openTab", () => {
    let state = createWikiTabState();
    state = wikiOpenTab(state, { type: "signal", id: "signal" });
    expect(state.activeTabId).toBe(WIKI_SIGNAL_TAB_ID);
    state = wikiOpenTab(state, { type: "graph", id: "graph" });
    expect(state.activeTabId).toBe(WIKI_GRAPH_TAB_ID);
    state = wikiActivateTab(state, WIKI_SIGNAL_TAB_ID);
    state = wikiCloseTab(state, WIKI_GRAPH_TAB_ID);
    state = wikiOpenTab(state, { type: "report", id: "report" });
    expect(state.activeTabId).toBe(WIKI_REPORT_TAB_ID);
    expect(state.tabs.map((tab) => tab.id)).toEqual([
      WIKI_SIGNAL_TAB_ID,
      WIKI_REPORT_TAB_ID,
    ]);
  });

  it("navigates the graph tab with extended targets", () => {
    const view = {
      type: "graph",
      id: "nodes:a+b",
      label: "Scope",
      nodeIds: ["a", "b"],
    };
    let state = wikiOpenTab(createWikiTabState(), { type: "graph", id: "graph", label: "Graph" });
    state = wikiNavigateTab(state, WIKI_GRAPH_TAB_ID, view);
    expect(wikiBreadcrumb(state, WIKI_GRAPH_TAB_ID).map((crumb) => crumb.label)).toEqual([
      "Graph",
      "Scope",
    ]);
  });

  it("reopens Agent changes with highlighted entry ids", () => {
    let state = wikiOpenTab(createWikiTabState(), { type: "agent_changes", id: "agent_changes", label: "Agent changes" });
    state = wikiOpenTab(state, {
      type: "agent_changes",
      id: "agent_changes",
      label: "Agent changes",
      entryIds: ["e1", "e2"],
    });
    const tab = state.tabs.find((entry) => entry.id === "agent_changes");
    expect(state.activeTabId).toBe("agent_changes");
    expect(tab?.history[tab.cursor]?.entryIds).toEqual(["e1", "e2"]);
  });

  it("opens Patient context as a panel tab only when requested", () => {
    const state = createWikiTabState();
    expect(state.activeTabId).toBe(WIKI_SIGNAL_TAB_ID);
    const opened = wikiOpenTab(state, wikiPatientContextTarget());
    expect(opened.activeTabId).toBe("patient_context");
    expect(opened.tabs.some((tab) => tab.kind === "patient_context")).toBe(true);
    expect(state.activeTabId).toBe(WIKI_SIGNAL_TAB_ID);
  });

  it("opens or focuses one mapping_review panel tab", () => {
    const first = wikiOpenTab(createWikiTabState(), wikiMappingReviewTarget());
    expect(first.activeTabId).toBe("mapping_review");
    expect(first.tabs.filter((tab) => tab.kind === "mapping_review")).toHaveLength(1);
    const withOther = wikiOpenTab(first, wikiPatientContextTarget());
    const focused = wikiOpenTab(withOther, wikiMappingReviewTarget());
    expect(focused.activeTabId).toBe("mapping_review");
    expect(focused.tabs.filter((tab) => tab.kind === "mapping_review")).toHaveLength(1);
    const highlighted = wikiOpenTab(
      focused,
      wikiPatientContextHighlightTarget([{ start: 2, end: 7 }]),
    );
    expect(highlighted.activeTabId).toBe("patient_context");
    const patient = highlighted.tabs.find((tab) => tab.kind === "patient_context");
    expect(patient?.history[patient.cursor]?.highlights).toEqual([{ start: 2, end: 7 }]);
  });

  it("parses a wiki target and drops blank type or id", () => {
    expect(parseWikiTarget(null)).toBeUndefined();
    expect(parseWikiTarget({ type: "diagnosis", id: "  " })).toBeUndefined();
    expect(parseWikiTarget({ type: "category", id: "feature", label: "Feature" })).toEqual({
      type: "category",
      id: "feature",
      label: "Feature",
    });
    expect(
      parseWikiTarget({
        type: "diagnosis",
        id: "STEMI",
        label: "STEMI",
        block: "evidence",
        foldRootId: null,
      }),
    ).toEqual({
      type: "diagnosis",
      id: "STEMI",
      label: "STEMI",
      block: "evidence",
      foldRootId: null,
    });
  });

  it("restores a stored ecg entity tab as feature", () => {
    const restored = parseWikiTabState({
      activeTabId: "ecg:qrs_duration_lead_V1",
      tabs: [
        {
          id: "diagnosis:STEMI",
          kind: "entity",
          cursor: 0,
          history: [{ type: "diagnosis", id: "STEMI", label: "STEMI" }],
        },
        {
          id: "ecg:qrs_duration_lead_V1",
          kind: "entity",
          cursor: 0,
          history: [{ type: "ecg", id: "qrs_duration_lead_V1", label: "QRS duration V1" }],
        },
      ],
      recentlyClosed: [{ type: "ecg", id: "other", label: "Other" }],
    });
    expect(restored?.activeTabId).toBe("feature:qrs_duration_lead_V1");
    expect(restored?.tabs[1]?.id).toBe("feature:qrs_duration_lead_V1");
    expect(restored?.tabs[1]?.history[0]).toEqual({
      type: "feature",
      id: "qrs_duration_lead_V1",
      label: "QRS duration V1",
    });
    expect(restored?.recentlyClosed[0]).toEqual({
      type: "feature",
      id: "other",
      label: "Other",
    });
  });

  it("opens individual context tab pages as entity tabs", () => {
    const patientTab = wikiOpenTab(createWikiTabState(), {
      type: "patient_context",
      id: "labs",
      label: "Labs",
    });
    expect(patientTab.activeTabId).toBe("patient_context:labs");
    expect(patientTab.tabs.some((tab) => tab.kind === "entity" && tab.id === "patient_context:labs")).toBe(true);
    const signalTab = wikiOpenTab(createWikiTabState(), {
      type: "signal_context",
      id: "mapped",
      label: "Mapped",
    });
    expect(signalTab.activeTabId).toBe("signal_context:mapped");
    expect(signalTab.tabs.some((tab) => tab.kind === "entity" && tab.id === "signal_context:mapped")).toBe(true);
  });

  it("builds per-case and per-run store keys only when patient and signal are present", () => {
    expect(wikiCaseStoreKey(" pt ", " sig ")).toBe("pt\0sig");
    expect(wikiCaseStoreKey("", "sig")).toBe("");
    expect(wikiCaseStoreKey("pt", "  ")).toBe("");
    expect(wikiRunStoreKey("/graphs/demo.graph", "sig-1")).toBe("/graphs/demo.graph\0sig-1");
    expect(isPersistedWikiStoreKey("")).toBe(false);
    expect(isPersistedWikiStoreKey("\0")).toBe(false);
    expect(isPersistedWikiStoreKey("pt\0sig")).toBe(true);
  });

  it("labels panel and entity tabs from the current target", () => {
    expect(wikiTabLabel(createPanelTab("report"))).toBe("Report");
    expect(
      wikiTabLabel({
        id: "diagnosis:STEMI",
        kind: "entity",
        history: [{ type: "diagnosis", id: "STEMI", label: "  " }],
        cursor: 0,
      }),
    ).toBe("STEMI");
    expect(wikiTargetLabel({ type: "report", id: "report" })).toBe("Report");
    expect(wikiTargetLabel({ type: "patient_context", id: "index", label: "Overview" })).toBe("Overview");
    expect(wikiTargetLabel({ type: "signal_context", id: "index" })).toBe("Signal context");
    expect(wikiTargetLabel({ type: "diagnosis", id: "STEMI", label: "Anterior STEMI" })).toBe("Anterior STEMI");
  });

  it("prunes panel tabs that are no longer offered and fixes the active tab", () => {
    let state = createWikiTabState();
    state = wikiOpenTab(state, { type: "report", id: "report", label: "Report" });
    state = wikiOpenTab(state, { type: "diagnosis", id: "STEMI", label: "STEMI" });
    state = { ...state, activeTabId: WIKI_REPORT_TAB_ID };
    const offered = wikiOfferedPanelKinds({ signal: {}, report: null });
    expect([...offered]).toEqual(["signal"]);
    const pruned = pruneWikiTabState(state, offered);
    expect(pruned.tabs.map((tab) => tab.id)).toEqual([WIKI_SIGNAL_TAB_ID, "diagnosis:STEMI"]);
    expect(pruned.activeTabId).toBe(WIKI_SIGNAL_TAB_ID);
  });

  it("skips blank store keys when parsing saved tab state", () => {
    const state = createWikiTabState();
    expect(parseWikiTabStores({ "": state, "  ": state, ok: state })).toEqual({ ok: state });
  });

  it("does not push duplicate history entries when navigating to the same target", () => {
    const target: WikiTarget = { type: "diagnosis", id: "STEMI", label: "STEMI" };
    let state = wikiOpenTab(createWikiTabState(), target);
    const tabId = entityTabId(target);
    state = wikiNavigateTab(state, tabId, { type: "diagnosis", id: "STEMI" });
    expect(state.tabs.find((tab) => tab.id === tabId)?.history).toHaveLength(1);
  });

  it("activates the left neighbour when closing the active tab", () => {
    let state = createWikiTabState();
    state = wikiOpenTab(state, { type: "report", id: "report", label: "Report" });
    state = wikiOpenTab(state, { type: "graph", id: "graph", label: "Graph" });
    state = { ...state, activeTabId: WIKI_GRAPH_TAB_ID };
    state = wikiCloseTab(state, WIKI_GRAPH_TAB_ID);
    expect(state.activeTabId).toBe(WIKI_REPORT_TAB_ID);
    expect(state.tabs.map((tab) => tab.id)).toEqual([WIKI_SIGNAL_TAB_ID, WIKI_REPORT_TAB_ID]);
  });

  it("parses optional target fields for stored tabs", () => {
    expect(
      parseWikiTarget({
        type: "document",
        id: "note-1",
        highlights: [{ start: 1, end: 4 }, { start: "x", end: 2 }],
        beat: 2,
        beats: "0,1",
        lead: "V1",
        entryIds: ["e1"],
        nodeIds: ["n1"],
      }),
    ).toEqual({
      type: "document",
      id: "note-1",
      highlights: [{ start: 1, end: 4 }],
      beat: 2,
      beats: "0,1",
      lead: "V1",
      entryIds: ["e1"],
      nodeIds: ["n1"],
    });
  });

  it("labels patient and signal context pages and panel roots by rule", () => {
    expect(wikiTargetLabel({ type: "patient_context", id: PATIENT_CONTEXT_INDEX_ID })).toBe("Patient context");
    expect(wikiTargetLabel({ type: PATIENT_CONTEXT_PAGE_TYPE, id: PATIENT_CONTEXT_INDEX_ID, label: " Labs " })).toBe("Labs");
    expect(wikiTargetLabel({ type: SIGNAL_CONTEXT_PAGE_TYPE, id: PATIENT_CONTEXT_INDEX_ID })).toBe("Signal context");
    expect(wikiTargetLabel({ type: "graph", id: "nodes:a+b", label: "Scope" })).toBe("Scope");
    expect(wikiTargetLabel({ type: "report", id: "report", label: "Custom" })).toBe("Custom");
  });

  it("ignores navigation and close requests for missing tabs", () => {
    const state = createWikiTabState();
    expect(wikiCloseTab(state, "missing")).toBe(state);
    expect(wikiNavigateTab(state, "missing", { type: "diagnosis", id: "X" })).toBe(state);
    expect(wikiBackTab(state, "missing")).toBe(state);
    expect(wikiForwardTab(state, "missing")).toBe(state);
    expect(wikiGoToHistoryIndex(state, "missing", 0)).toBe(state);
    expect(wikiGoToHistoryIndex(state, WIKI_SIGNAL_TAB_ID, 99)).toBe(state);
    expect(wikiSetTabScroll(state, "missing", { top: 10, left: 0 })).toBe(state);
    expect(wikiSetTabScroll(state, WIKI_SIGNAL_TAB_ID, { top: 24, left: 0 }).tabs[0]?.scroll).toEqual({ top: 24, left: 0 });
  });

  it("restores entity tabs from target metadata when history is empty", () => {
    const broken: WikiTarget = { type: "diagnosis", id: "STEMI", label: "STEMI" };
    let state = createWikiTabState();
    state = {
      ...state,
      tabs: [
        ...state.tabs,
        { id: "diagnosis:STEMI", kind: "entity", target: broken, history: [], cursor: 0 },
      ],
    };
    state = wikiCloseTab(state, "diagnosis:STEMI");
    expect(state.recentlyClosed[0]).toEqual(broken);
  });

  it("drops invalid stored tabs and remaps legacy active ids", () => {
    expect(parseWikiTabState({ tabs: [{ id: "", kind: "entity", history: [] }] })).toBeUndefined();
    expect(parseWikiTabState({ tabs: [{ id: "x", kind: "nope", history: [{ type: "diagnosis", id: "A" }] }] })).toBeUndefined();
    const restored = parseWikiTabState({
      activeTabId: "ecg:feat",
      tabs: [
        {
          id: "wrong",
          kind: "entity",
          cursor: 0,
          history: [{ type: "feature", id: "feat", label: "Feat" }],
        },
      ],
    });
    expect(restored?.tabs[0]?.id).toBe("feature:feat");
    expect(restored?.activeTabId).toBe("feature:feat");
    const withPanel = parseWikiTabState({
      activeTabId: "missing",
      tabs: [{ id: "signal", kind: "signal", cursor: 0, history: [] }],
    });
    expect(withPanel?.activeTabId).toBe("signal");
    expect(parseWikiTabState(null)).toBeUndefined();
  });

  it("applies block navigation on an existing entity tab", () => {
    const target: WikiTarget = { type: "diagnosis", id: "STEMI", label: "STEMI" };
    let state = wikiOpenTab(createWikiTabState(), target);
    state = wikiOpenTab(state, { type: "diagnosis", id: "STEMI", block: "evidence-1" });
    const tab = state.tabs.find((entry) => entry.id === entityTabId(target));
    expect(tab?.history[tab.cursor]?.block).toBe("evidence-1");
  });

  it("restores stored node_details panel tabs as details with one panel", () => {
    const restored = parseWikiTabState({
      activeTabId: "node_details",
      tabs: [
        { id: "signal", kind: "signal", cursor: 0, history: [{ type: "signal", id: "signal" }] },
        { id: "node_details", kind: "node_details", cursor: 0, history: [{ type: "node_details", id: "node_details" }] },
        { id: "details", kind: "details", cursor: 0, history: [{ type: "details", id: "details" }] },
      ],
      recentlyClosed: [{ type: "node_details", id: "node_details", label: "Node details" }],
    });
    expect(restored?.activeTabId).toBe(WIKI_DETAILS_TAB_ID);
    expect(restored?.tabs.filter((tab) => tab.kind === "details")).toHaveLength(1);
    expect(restored?.tabs.some((tab) => tab.id === "node_details")).toBe(false);
    expect(restored?.recentlyClosed[0]).toEqual({
      type: "details",
      id: "details",
      label: "Node details",
    });
  });

  it("parses legacy node_details targets in lists", () => {
    expect(parseWikiTarget({ type: "node_details", id: "node_details" })).toEqual({
      type: "details",
      id: "details",
    });
  });

  it("humanizes raw ids when a wiki target has no label", () => {
    expect(wikiTargetLabel({ type: "diagnosis", id: "Right_Bundle_Branch_Block" })).toBe(
      "Right Bundle Branch Block",
    );
  });
});
