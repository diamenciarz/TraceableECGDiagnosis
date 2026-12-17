import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { WikiTabStrip } from "../src/components/wiki/WikiTabStrip";
import { WikiWorkspace } from "../src/components/wiki/WikiWorkspace";
import { emptyCaseSessionState } from "../src/utils/caseSession";
import {
  createWikiTabState,
  wikiOpenTab,
  WIKI_REPORT_TAB_ID,
} from "../src/components/wiki/wikiTabs";
import { WikiStagePane } from "../src/components/wiki/WikiStagePane";
import { WikiPatientContextPane } from "../src/components/wiki/WikiPatientContextPane";

const mocks = vi.hoisted(() => ({
  fetchWikiIndex: vi.fn(),
  fetchWikiPage: vi.fn(),
}));

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchWikiIndex: (...args: unknown[]) => mocks.fetchWikiIndex(...args),
    fetchWikiPage: (...args: unknown[]) => mocks.fetchWikiPage(...args),
    fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
  };
});

describe("wiki default view actions", () => {
  afterEach(() => {
    cleanup();
    mocks.fetchWikiIndex.mockReset();
    mocks.fetchWikiPage.mockReset();
    mocks.fetchWikiIndex.mockResolvedValue([]);
  });

  it("wires save and reset default view buttons in the tab strip", () => {
    const onSave = vi.fn();
    const onReset = vi.fn();
    render(
      <WikiTabStrip
        state={createWikiTabState()}
        showTabList={false}
        onActivate={vi.fn()}
        onClose={vi.fn()}
        onBack={vi.fn()}
        onForward={vi.fn()}
        onBreadcrumbClick={vi.fn()}
        onSaveDefaultView={onSave}
        onResetDefaultView={onReset}
        hasDefaultView
      />,
    );
    fireEvent.click(screen.getByTestId("wiki-save-default-view"));
    fireEvent.click(screen.getByTestId("wiki-reset-default-view"));
    expect(onSave).toHaveBeenCalledTimes(1);
    expect(onReset).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("wiki-save-default-view")).toHaveAttribute(
      "title",
      "Save the current dock layout as your default view",
    );
    expect(screen.getByTestId("wiki-save-default-view")).toHaveAttribute("aria-label", "Save as default view");
    expect(screen.getByTestId("wiki-reset-default-view")).toHaveAttribute(
      "title",
      "Reset the dock layout to your saved default view",
    );
    expect(screen.getByTestId("wiki-reset-default-view")).toHaveAttribute("aria-label", "Reset default view");
  });

  it("shows report and patient-context placeholders when default panels are open on a fresh case", async () => {
    const stages = emptyCaseSessionState().stages;
    stages.context.state = "done";
    mocks.fetchWikiPage.mockResolvedValue({
      type: "patient_context",
      id: "index",
      title: "Patient context",
      blocks: [],
    });
    const onStateChange = vi.fn();
    render(
      <WikiWorkspace
        state={wikiOpenTab(
          wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" }),
          { type: "patient_context", id: "patient_context", label: "Patient context" },
        )}
        onStateChange={onStateChange}
        panes={{
          report: (
            <WikiStagePane panelKind="report" stages={stages}>
              <div data-testid="report-body">report</div>
            </WikiStagePane>
          ),
          signal: <div data-testid="signal-body">signal</div>,
          patient_context: (
            <WikiStagePane panelKind="patient_context" stages={stages}>
              <WikiPatientContextPane graphPath="demo.graph" runPath="run-1" stages={stages} />
            </WikiStagePane>
          ),
        }}
        graphPath="demo.graph"
        runPath="run-1"
      />,
    );
    const workspace = screen.getByTestId("wiki-workspace");
    expect(within(workspace).getByTestId("wiki-tab-report")).toBeInTheDocument();
    expect(within(workspace).getByTestId("wiki-tab-patient_context")).toBeInTheDocument();
    const reportPlaceholder = within(workspace).getByTestId("report-stage-waiting");
    expect(reportPlaceholder).toHaveAttribute("data-stage-waiting", "not_started");
    expect(reportPlaceholder).toHaveTextContent("Appears after you run reasoning");
    await waitFor(() => {
      expect(within(workspace).getByTestId("wiki-page")).toHaveAttribute("data-page-type", "patient_context");
    });
    fireEvent.click(within(workspace).getByTestId("wiki-tab-patient_context-close"));
    expect(onStateChange).toHaveBeenCalled();
    const closed = onStateChange.mock.calls.at(-1)?.[0];
    expect(closed.tabs.some((tab: { id: string }) => tab.id === "patient_context")).toBe(false);
  });

  it("closes a report tab opened from the default layout", () => {
    const onStateChange = vi.fn();
    render(
      <WikiWorkspace
        state={wikiOpenTab(createWikiTabState(), { type: "report", id: "report", label: "Report" })}
        onStateChange={onStateChange}
        panes={{
          report: <div data-testid="report-body">report</div>,
          signal: <div data-testid="signal-body">signal</div>,
        }}
      />,
    );
    fireEvent.click(screen.getByTestId("wiki-tab-report-close"));
    expect(onStateChange).toHaveBeenCalled();
    const next = onStateChange.mock.calls.at(-1)?.[0];
    expect(next.tabs.some((tab: { id: string }) => tab.id === WIKI_REPORT_TAB_ID)).toBe(false);
  });
});
