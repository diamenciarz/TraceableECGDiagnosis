import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { StageWaiting } from "../src/components/wiki/StageWaiting";
import { WikiStagePane } from "../src/components/wiki/WikiStagePane";
import { WikiPatientContextPane } from "../src/components/wiki/WikiPatientContextPane";
import {
  CASE_STAGE_UNAVAILABLE_HINT,
  NO_EXTRA_CONTEXT_TABS_LINE,
  emptyCaseSessionState,
  panelPlaceholderLabel,
} from "../src/utils/caseSession";

const mocks = vi.hoisted(() => ({
  fetchWikiPage: vi.fn(),
}));

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchWikiPage: (...args: unknown[]) => mocks.fetchWikiPage(...args),
  };
});

afterEach(() => {
  cleanup();
  mocks.fetchWikiPage.mockReset();
});

describe("StageWaiting", () => {
  it("shows a loading animation while the report stage is running and replaces it when data arrives", () => {
    const stages = emptyCaseSessionState().stages;
    stages.report.state = "running";
    const { rerender } = render(
      <WikiStagePane panelKind="report" stages={stages}>
        <div data-testid="report-body">report</div>
      </WikiStagePane>,
    );
    expect(screen.getByTestId("report-stage-waiting")).toHaveAttribute("data-stage-waiting", "loading");
    expect(screen.getByTestId("report-stage-waiting-loading")).toBeInTheDocument();
    expect(screen.getByText(panelPlaceholderLabel("report"))).toBeInTheDocument();
    expect(screen.queryByTestId("report-body")).not.toBeInTheDocument();
    stages.report.state = "done";
    rerender(
      <WikiStagePane panelKind="report" stages={stages}>
        <div data-testid="report-body">report</div>
      </WikiStagePane>,
    );
    expect(screen.queryByTestId("report-stage-waiting")).not.toBeInTheDocument();
    expect(screen.getByTestId("report-body")).toBeInTheDocument();
  });

  it("shows the not-started message and awaited stage name before any run", () => {
    const stages = emptyCaseSessionState().stages;
    render(
      <WikiStagePane panelKind="report" stages={stages}>
        <div data-testid="report-body">report</div>
      </WikiStagePane>,
    );
    const waiting = screen.getByTestId("report-stage-waiting");
    expect(waiting).toHaveAttribute("data-stage-waiting", "not_started");
    expect(waiting).toHaveTextContent("Appears after you run reasoning");
    expect(waiting).toHaveTextContent(panelPlaceholderLabel("report"));
    expect(screen.queryByTestId("report-stage-waiting-loading")).not.toBeInTheDocument();
  });

  it("shows the not-available message when a stage fails", () => {
    const stages = emptyCaseSessionState().stages;
    stages.report.state = "error";
    render(
      <WikiStagePane panelKind="report" stages={stages}>
        <div data-testid="report-body">report</div>
      </WikiStagePane>,
    );
    const waiting = screen.getByTestId("report-stage-waiting");
    expect(waiting).toHaveAttribute("data-stage-waiting", "unavailable");
    expect(waiting).toHaveTextContent(CASE_STAGE_UNAVAILABLE_HINT);
  });

  it("shows a mapping review button while mapping waits on the clinician", () => {
    const stages = emptyCaseSessionState().stages;
    stages.mapping = { state: "action_required", detail: { escalated: 1, decided: 0, notes: 0 } };
    const onOpenMappingReview = vi.fn();
    render(
      <StageWaiting
        panelKind="graph"
        requiredStage="mapping"
        stages={stages}
        onOpenMappingReview={onOpenMappingReview}
        testId="graph-stage-waiting"
      />,
    );
    expect(screen.getByTestId("graph-stage-waiting")).toHaveAttribute("data-stage-waiting", "action_required");
    expect(screen.getByText(panelPlaceholderLabel("mapping"))).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("graph-stage-waiting-mapping-review-button"));
    expect(onOpenMappingReview).toHaveBeenCalledTimes(1);
  });

  it("shows StageWaiting for patient context while the context stage runs", () => {
    const stages = emptyCaseSessionState().stages;
    stages.context.state = "running";
    render(
      <WikiStagePane panelKind="patient_context" stages={stages}>
        <WikiPatientContextPane graphPath="demo.graph" runPath="run-1" stages={stages} />
      </WikiStagePane>,
    );
    const waiting = screen.getByTestId("patient_context-stage-waiting");
    expect(waiting).toHaveAttribute("data-stage-waiting", "loading");
    expect(waiting).toHaveTextContent(panelPlaceholderLabel("context"));
  });

  it("shows not-started for the context stage before it runs", () => {
    const stages = emptyCaseSessionState().stages;
    render(
      <WikiStagePane panelKind="patient_context" stages={stages}>
        <WikiPatientContextPane graphPath="demo.graph" runPath="run-1" stages={stages} />
      </WikiStagePane>,
    );
    expect(screen.getByTestId("patient_context-stage-waiting")).toHaveAttribute(
      "data-stage-waiting",
      "not_started",
    );
  });

  it("shows the mapping list and context-step error line when the context stage errored", async () => {
    mocks.fetchWikiPage.mockResolvedValue({
      type: "patient_context",
      id: "index",
      title: "Patient context",
      blocks: [
        {
          id: "mapping",
          kind: "table",
          columns: ["node", "value", "quote"],
          rows: [{ node: "age", value: 64, quote: "Age 64 years" }],
        },
        {
          id: "context-error",
          kind: "text",
          text: "OpenRouter API key is missing. You can fix this.",
        },
      ],
    });
    const stages = emptyCaseSessionState().stages;
    stages.context = { state: "error", detail: { tabs_done: 0, error: "OpenRouter API key is missing. You can fix this." } };
    render(
      <WikiStagePane panelKind="patient_context" stages={stages}>
        <WikiPatientContextPane
          graphPath="demo.graph"
          runPath="run-1"
          sessionId="sess-1"
          stages={stages}
        />
      </WikiStagePane>,
    );
    expect(await screen.findByTestId("wiki-page")).toBeInTheDocument();
    expect(mocks.fetchWikiPage).toHaveBeenCalled();
    expect(screen.getByTestId("wiki-context-table")).toHaveTextContent("age");
    expect(screen.getByTestId("wiki-context-table")).toHaveTextContent("Age 64 years");
    expect(screen.getByText("OpenRouter API key is missing. You can fix this.")).toBeInTheDocument();
    expect(screen.queryByText(CASE_STAGE_UNAVAILABLE_HINT)).not.toBeInTheDocument();
  });

  it("shows the no-extra-tabs line under the mapping list", async () => {
    mocks.fetchWikiPage.mockResolvedValue({
      type: "patient_context",
      id: "index",
      title: "Patient context",
      blocks: [
        {
          id: "mapping",
          kind: "table",
          columns: ["node", "value", "quote"],
          rows: [{ node: "age", value: 64, quote: "Age 64 years" }],
        },
        { id: "no-extra-tabs", kind: "text", text: NO_EXTRA_CONTEXT_TABS_LINE },
      ],
    });
    const stages = emptyCaseSessionState().stages;
    stages.context.state = "done";
    render(
      <WikiStagePane panelKind="patient_context" stages={stages}>
        <WikiPatientContextPane
          graphPath="demo.graph"
          runPath="run-1"
          stages={stages}
        />
      </WikiStagePane>,
    );
    expect(await screen.findByTestId("wiki-page")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-context-table")).toHaveTextContent("age");
    expect(screen.getByText(NO_EXTRA_CONTEXT_TABS_LINE)).toBeInTheDocument();
    expect(screen.queryByText(CASE_STAGE_UNAVAILABLE_HINT)).not.toBeInTheDocument();
  });

  it("shows the page-load HTTP error when the wiki request fails", async () => {
    mocks.fetchWikiPage.mockRejectedValue(new Error("500 Internal Server Error"));
    const stages = emptyCaseSessionState().stages;
    stages.context.state = "done";
    render(
      <WikiPatientContextPane
        graphPath="demo.graph"
        runPath="run-1"
        stages={stages}
      />,
    );
    const placeholder = await screen.findByTestId("patient-context-fetch-placeholder");
    expect(placeholder).toHaveTextContent("The page could not be loaded: 500 Internal Server Error");
    expect(placeholder).not.toHaveTextContent(CASE_STAGE_UNAVAILABLE_HINT);
  });
});
