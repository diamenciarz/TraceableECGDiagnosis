import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ReactNode } from "react";

import { StageProgress } from "../src/components/kit/StageProgress";
import { WikiWorkspace, type WikiWorkspaceHandle } from "../src/components/wiki/WikiWorkspace";
import { emptyCaseSessionState } from "../src/utils/caseSession";
import {
  createWikiTabState,
  wikiCloseTab,
  wikiNavigateTab,
  wikiOpenTab,
  WIKI_REPORT_TAB_ID,
  WIKI_SIGNAL_TAB_ID,
  type WikiTabState,
} from "../src/components/wiki/wikiTabs";
import { wikiHeaderBreadcrumb } from "../src/components/wiki/wikiHeaderBreadcrumb";

const FEATURE_FIXTURE = [
  { type: "feature", id: "qrs_duration", title: "QRS duration", aliases: [], status: "ready" as const },
  { type: "feature", id: "f2", title: "Other feature", aliases: [], status: "ready" as const },
];

const mocks = vi.hoisted(() => ({
  fetchWikiPage: vi.fn(),
  fetchWikiIndex: vi.fn(),
}));

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchWikiPage: (...args: unknown[]) => mocks.fetchWikiPage(...args),
    fetchWikiIndex: (...args: unknown[]) => mocks.fetchWikiIndex(...args),
    fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
  };
});

const defaultPanes = {
  report: <div data-testid="report-body">report</div>,
  signal: <div data-testid="signal-body">signal</div>,
  graph: <div data-testid="graph-body">graph</div>,
  patient_context: <div data-testid="patient-context-body">patient context</div>,
};

function renderWorkspace(
  state = createWikiTabState(),
  extra: {
    onStateChange?: (next: WikiTabState) => void;
    panes?: Partial<typeof defaultPanes>;
    header?: ReactNode;
    graphPath?: string;
    runPath?: string;
    caseSessionStages?: ReturnType<typeof emptyCaseSessionState>["stages"];
    onOpenHome?: () => void;
  } = {},
) {
  return render(
    <WikiWorkspace
      state={state}
      onStateChange={extra.onStateChange ?? vi.fn()}
      panes={{ ...defaultPanes, ...extra.panes }}
      header={extra.header}
      graphPath={extra.graphPath}
      runPath={extra.runPath}
      caseSessionStages={extra.caseSessionStages}
      onOpenHome={extra.onOpenHome}
    />,
  );
}

describe("WikiWorkspace shell", () => {
  beforeEach(() => {
    mocks.fetchWikiIndex.mockResolvedValue([]);
    mocks.fetchWikiPage.mockResolvedValue({
      type: "feature",
      id: "placeholder",
      title: "Placeholder",
      blocks: [],
    });
  });

  afterEach(() => {
    cleanup();
    mocks.fetchWikiPage.mockReset();
    mocks.fetchWikiIndex.mockReset();
  });

  it("renders a case-session header above the tab strip", () => {
    renderWorkspace(createWikiTabState(), {
      header: <div data-testid="stage-progress-slot">stage progress</div>,
    });
    expect(screen.getByTestId("stage-progress-slot")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-tab-strip")).toBeInTheDocument();
  });

  it("starts on the signal tab only", () => {
    renderWorkspace();
    expect(screen.getByTestId("wiki-workspace")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-context-entry")).not.toBeInTheDocument();
    expect(screen.getByTestId("wiki-tab-signal")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-tab-report")).not.toBeInTheDocument();
    expect(screen.queryByTestId("wiki-tab-graph")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-body")).toBeInTheDocument();
  });

  it("reopens a closed report tab from openTab", () => {
    const ref: { current: WikiWorkspaceHandle | null } = { current: null };
    const onStateChange = vi.fn();
    const closed = wikiCloseTab(
      wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" }),
      WIKI_REPORT_TAB_ID,
    );
    render(
      <WikiWorkspace
        ref={(handle) => {
          ref.current = handle;
        }}
        state={closed}
        onStateChange={onStateChange}
        panes={defaultPanes}
      />,
    );
    expect(screen.queryByTestId("wiki-tab-report")).not.toBeInTheDocument();
    ref.current?.openTab({ type: "report", id: "report", label: "Report" });
    expect(onStateChange).toHaveBeenCalled();
    const next = onStateChange.mock.calls.at(-1)?.[0] as { activeTabId: string; tabs: Array<{ id: string }> };
    expect(next.activeTabId).toBe(WIKI_REPORT_TAB_ID);
    expect(next.tabs.some((tab) => tab.id === WIKI_REPORT_TAB_ID)).toBe(true);
  });

  it("does not offer a panel kind with no pane", () => {
    const onStateChange = vi.fn();
    render(
      <WikiWorkspace
        state={wikiOpenTab(createWikiTabState(), { type: "graph", id: "graph", label: "Graph" })}
        onStateChange={onStateChange}
        panes={{
          report: defaultPanes.report,
          signal: defaultPanes.signal,
        }}
      />,
    );
    expect(screen.queryByTestId("wiki-tab-graph")).not.toBeInTheDocument();
    expect(screen.getByTestId("wiki-tab-signal")).toBeInTheDocument();
  });

  it("exposes openTab through ref", () => {
    const ref: { current: WikiWorkspaceHandle | null } = { current: null };
    const onStateChange = vi.fn();
    render(
      <WikiWorkspace
        ref={(handle) => {
          ref.current = handle;
        }}
        state={createWikiTabState()}
        onStateChange={onStateChange}
        panes={defaultPanes}
      />,
    );
    ref.current?.openTab({ type: "diagnosis", id: "STEMI", label: "STEMI" });
    expect(onStateChange).toHaveBeenCalled();
    const next = onStateChange.mock.calls.at(-1)?.[0];
    expect(next.activeTabId).toBe("diagnosis:STEMI");
  });

  it("shows Category › Tab breadcrumb for entity pages", () => {
    const state = wikiOpenTab(createWikiTabState(), {
      type: "feature",
      id: "qrs_duration",
      label: "QRS duration",
    });
    renderWorkspace(state);
    expect(screen.getByTestId("wiki-breadcrumb-0")).toHaveTextContent("Feature");
    expect(screen.getByTestId("wiki-breadcrumb-1")).toHaveTextContent("QRS duration");
    expect(screen.queryByTestId("wiki-breadcrumb-2")).not.toBeInTheDocument();
  });

  it("shows a single breadcrumb segment on the Index panel", () => {
    const state = wikiOpenTab(createWikiTabState(), { type: "index", id: "index", label: "Index" });
    renderWorkspace(state, { graphPath: "demo/Graph.graphml" });
    expect(screen.getByTestId("wiki-breadcrumb-0")).toHaveTextContent("Index");
    expect(screen.queryByTestId("wiki-breadcrumb-1")).not.toBeInTheDocument();
  });

  it("opens a category tab from the breadcrumb and focuses it on repeat click", async () => {
    mocks.fetchWikiIndex.mockResolvedValue(FEATURE_FIXTURE);
    let state = wikiOpenTab(createWikiTabState(), {
      type: "feature",
      id: "qrs_duration",
      label: "QRS duration",
    });
    const onStateChange = vi.fn((next: WikiTabState) => {
      state = next;
    });
    const { rerender } = renderWorkspace(state, {
      graphPath: "demo/Graph.graphml",
      onStateChange,
    });
    await waitFor(() => expect(mocks.fetchWikiIndex).toHaveBeenCalled());
    fireEvent.click(screen.getByTestId("wiki-breadcrumb-0"));
    rerender(
      <WikiWorkspace
        state={state}
        onStateChange={onStateChange}
        panes={defaultPanes}
        graphPath="demo/Graph.graphml"
      />,
    );
    expect(state.tabs.filter((tab) => tab.id === "category:feature")).toHaveLength(1);
    expect(state.activeTabId).toBe("category:feature");
    expect(screen.getByTestId("wiki-index-entry-feature-qrs_duration")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-index-entry-feature-f2")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("wiki-breadcrumb-0"));
    expect(state.tabs.filter((tab) => tab.id === "category:feature")).toHaveLength(1);
  });

  it("places per-tab Back/Forward left of the search box and moves only that tab's cursor", () => {
    let state = wikiNavigateTab(
      wikiOpenTab(createWikiTabState(), { type: "diagnosis", id: "LCx", label: "LCx" }),
      "diagnosis:LCx",
      { type: "feature", id: "age", label: "Age" },
    );
    const onStateChange = vi.fn((next: WikiTabState) => {
      state = next;
    });
    renderWorkspace(state, { graphPath: "demo/Graph.graphml", onStateChange });
    const back = screen.getByTestId("wiki-nav-back");
    const forward = screen.getByTestId("wiki-nav-forward");
    const search = screen.getByTestId("wiki-search-input");
    expect(back.compareDocumentPosition(search) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(forward.compareDocumentPosition(search) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(back).not.toBeDisabled();
    expect(state.tabs.find((tab) => tab.id === "diagnosis:LCx")?.cursor).toBe(1);
    fireEvent.click(back);
    const next = onStateChange.mock.calls.at(-1)?.[0] as WikiTabState;
    expect(next.tabs.find((tab) => tab.id === "diagnosis:LCx")?.cursor).toBe(0);
    expect(next.tabs.find((tab) => tab.id === WIKI_SIGNAL_TAB_ID)?.cursor).toBe(0);
  });

  it("shows entity breadcrumb labels and a wiki page shell", () => {
    const tab = wikiOpenTab(createWikiTabState(), { type: "diagnosis", id: "LCx", label: "LCx occlusion" }).tabs.find(
      (entry) => entry.id === "diagnosis:LCx",
    );
    expect(tab).toBeDefined();
    const segments = wikiHeaderBreadcrumb(tab!);
    expect(segments.map((segment) => segment.label)).toEqual(["Diagnosis", "LCx occlusion"]);
    const state = wikiNavigateTab(
      wikiOpenTab(createWikiTabState(), { type: "diagnosis", id: "LCx", label: "LCx occlusion" }),
      "diagnosis:LCx",
      { type: "feature", id: "age", label: "Age" },
    );
    renderWorkspace(state);
    expect(screen.getByTestId("wiki-page")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-breadcrumb-0")).toHaveTextContent("Feature");
    expect(screen.getByTestId("wiki-breadcrumb-1")).toHaveTextContent("Age");
  });

  it("entity tab shows a fetched wiki page", async () => {
    mocks.fetchWikiPage.mockResolvedValue({
      type: "diagnosis",
      id: "LCx",
      title: "LCx occlusion",
      blocks: [{ id: "LCx", kind: "facts", items: [{ key: "type", value: "Diagnosis" }] }],
    });
    const state = wikiOpenTab(createWikiTabState(), { type: "diagnosis", id: "LCx", label: "LCx occlusion" });
    renderWorkspace(state, { graphPath: "demo/Graph.graphml", runPath: "demo/run" });
    await waitFor(() => expect(mocks.fetchWikiPage).toHaveBeenCalled());
    expect(mocks.fetchWikiPage).toHaveBeenCalledWith("diagnosis", "LCx", {
      graph: "demo/Graph.graphml",
      run: "demo/run",
      audience: "clinician",
    });
    expect(await screen.findByTestId("wiki-block-facts")).toHaveAttribute("data-block-id", "LCx");
    expect(within(screen.getByTestId("wiki-page")).getByText("Diagnosis")).toBeInTheDocument();
  });

  it("switches bodies when parent state activates signal tab", () => {
    const activeSignal = createWikiTabState();
    expect(activeSignal.activeTabId).toBe(WIKI_SIGNAL_TAB_ID);
    renderWorkspace(activeSignal);
    expect(screen.getByTestId("signal-body")).toBeInTheDocument();
    expect(screen.queryByTestId("report-body")).not.toBeInTheDocument();
  });

  it("keeps the wiki usable while the context stage is running", () => {
    const stages = emptyCaseSessionState().stages;
    stages.context = { state: "running", detail: { tabs_done: 1 } };
    renderWorkspace(createWikiTabState(), {
      header: <StageProgress stages={stages} forceLabels />,
      graphPath: "demo/Graph.graphml",
      caseSessionStages: stages,
    });
    expect(screen.getByTestId("stage-progress-context")).toHaveAttribute("data-state", "running");
    expect(screen.getByTestId("wiki-search-input")).toBeEnabled();
    expect(screen.getByTestId("signal-body")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-open-panel")).toBeEnabled();
  });

  it("opens Patient context from the Open panel picker", () => {
    const onStateChange = vi.fn();
    renderWorkspace(createWikiTabState(), { onStateChange });
    expect(screen.getByTestId("signal-body")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-page")).not.toBeInTheDocument();
    fireEvent.change(screen.getByTestId("wiki-open-panel"), { target: { value: "patient_context" } });
    expect(onStateChange).toHaveBeenCalled();
    const next = onStateChange.mock.calls.at(-1)?.[0] as { activeTabId: string };
    expect(next.activeTabId).toBe("patient_context");
    expect(next.activeTabId).not.toBe(WIKI_SIGNAL_TAB_ID);
  });

  it("places Home in the header with tooltips on wiki chrome controls", () => {
    renderWorkspace(createWikiTabState(), {
      header: <div data-testid="stage-progress-slot">stage progress</div>,
      onOpenHome: vi.fn(),
      graphPath: "demo/Graph.graphml",
    });
    expect(screen.getByTestId("stage-progress-slot")).toBeInTheDocument();
    expect(screen.getByTestId("open-home")).toHaveAttribute("title", "Open the home screen");
    expect(screen.getByTestId("open-home")).toHaveAttribute("aria-label", "Open home");
    expect(screen.getByTestId("wiki-nav-back")).toHaveAttribute("title", "Go back");
    expect(screen.getByTestId("wiki-nav-forward")).toHaveAttribute("title", "Go forward");
    expect(screen.getByTestId("wiki-search-input")).toHaveAttribute("title", "Search wiki page titles and aliases");
  });

  it("reopens a closed report tab from recently closed search results", () => {
    let state = wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" });
    state = wikiCloseTab(state, WIKI_REPORT_TAB_ID);
    const onStateChange = vi.fn((next: WikiTabState) => {
      state = next;
    });
    const { rerender } = render(
      <WikiWorkspace
        state={state}
        onStateChange={onStateChange}
        panes={defaultPanes}
        graphPath="demo/Graph.graphml"
      />,
    );
    fireEvent.focus(screen.getByTestId("wiki-search-input"));
    fireEvent.click(screen.getByTestId("wiki-search-recent-report-report"));
    rerender(
      <WikiWorkspace
        state={state}
        onStateChange={onStateChange}
        panes={defaultPanes}
        graphPath="demo/Graph.graphml"
      />,
    );
    expect(onStateChange).toHaveBeenCalled();
    expect(state.activeTabId).toBe(WIKI_REPORT_TAB_ID);
    expect(state.tabs.some((tab) => tab.id === WIKI_REPORT_TAB_ID)).toBe(true);
    expect(screen.getByTestId("report-body")).toBeInTheDocument();
  });
});
