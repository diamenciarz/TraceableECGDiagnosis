import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const agentMocks = vi.hoisted(() => ({
  fetchReasoningAgents: vi.fn(async () => [
    { name: "V8", description: "V8" },
    { name: "V9", description: "V9" },
    { name: "V10", description: "V10" },
  ]),
}));

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return { ...actual, fetchReasoningAgents: agentMocks.fetchReasoningAgents };
});

import { CaseStagePlaceholder } from "../src/components/caseSession/CaseStagePlaceholder";
import { MathVerdictsPanel } from "../src/components/caseSession/MathVerdictsPanel";
import { MissingPatientContextLine } from "../src/components/caseSession/MissingPatientContextLine";
import { ModelUnreachableNotice } from "../src/components/caseSession/ModelUnreachableNotice";
import { PatientContextPanel } from "../src/components/caseSession/PatientContextPanel";
import { ReportOutOfDateBanner } from "../src/components/caseSession/ReportOutOfDateBanner";
import { StageProgress } from "../src/components/kit/StageProgress";
import {
  emptyCaseSessionState,
  mathVerdictsFromDetail,
  parsePatientContext,
  runButtonEnabled,
} from "../src/utils/caseSession";
import { ANALYSIS_WINDOW_SECONDS, samplesForSeconds } from "../src/analysisWindow";

afterEach(() => {
  cleanup();
});

describe("StageProgress", () => {
  it("renders stage states and reasoning sub-steps", () => {
    const stages = emptyCaseSessionState().stages;
    stages.signal.state = "done";
    stages.delineation.state = "running";
    stages.reasoning = {
      state: "running",
      detail: {
        sub_steps: [
          { id: "R0", state: "done", label: "Orient" },
          { id: "R1", state: "running", label: "Hypothesise" },
        ],
      },
    };
    stages.report.state = "done";
    const onReport = vi.fn();
    render(<StageProgress stages={stages} forceLabels onReportReadyClick={onReport} />);
    expect(screen.getByTestId("stage-progress-signal")).toHaveAttribute("data-state", "done");
    expect(screen.getByTestId("stage-progress-delineation")).toHaveAttribute("data-state", "running");
    expect(screen.getByTestId("stage-progress-reasoning-substeps")).toBeInTheDocument();
    expect(screen.getByTestId("stage-progress-substep-R0")).toHaveClass("is-done");
    fireEvent.click(screen.getByTestId("stage-progress-report-button"));
    expect(onReport).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("stage-progress-run-button")).toBeDisabled();
  });

  it("lists reasoning agents, shows V10, and reports a V9 pick", async () => {
    const onChange = vi.fn();
    render(
      <StageProgress
        stages={emptyCaseSessionState().stages}
        forceLabels
        reasoningAgent=""
        onReasoningAgentChange={onChange}
      />,
    );
    const select = await screen.findByTestId("stage-progress-reasoning-agent");
    expect(select).toHaveValue("V10");
    await waitFor(() => {
      expect(within(select).getByRole("option", { name: "V9" })).toBeInTheDocument();
    });
    expect(agentMocks.fetchReasoningAgents).toHaveBeenCalled();
    fireEvent.change(select, { target: { value: "V9" } });
    expect(onChange).toHaveBeenCalledWith("V9");
  });

  it("renders the context stage while it runs", () => {
    const stages = emptyCaseSessionState().stages;
    stages.context = { state: "running", detail: { tabs_done: 2 } };
    render(<StageProgress stages={stages} forceLabels />);
    expect(screen.getByTestId("stage-progress-context")).toHaveAttribute("data-state", "running");
    expect(screen.getByTestId("stage-progress-context")).toHaveTextContent("Context");
    expect(screen.getByTestId("stage-progress-context-count")).toHaveTextContent("2");
    expect(screen.getByTestId("stage-progress-context-count")).toHaveTextContent("tabs done");
  });

  it("puts the context error reason on the red bar title", () => {
    const stages = emptyCaseSessionState().stages;
    stages.context = { state: "error", detail: { tabs_done: 0, error: "provider overloaded" } };
    render(<StageProgress stages={stages} forceLabels />);
    const bar = screen.getByTestId("stage-progress-context");
    expect(bar).toHaveAttribute("data-state", "error");
    expect(bar).toHaveAttribute("title", "provider overloaded");
    expect(bar).toHaveTextContent("0");
  });

  it("enables the run button for a completed recorded session", () => {
    const stages = emptyCaseSessionState().stages;
    stages.delineation.state = "done";
    stages.mapping.state = "done";
    stages.math.state = "done";
    const onRun = vi.fn();
    render(<StageProgress stages={stages} forceLabels runEnabled onRunClick={onRun} />);
    const button = screen.getByTestId("stage-progress-run-button");
    expect(button).toBeEnabled();
    expect(screen.getByTestId("stage-progress-cost-limit")).toHaveValue("2");
    fireEvent.click(button);
    expect(onRun).toHaveBeenCalledWith(2);
    fireEvent.change(screen.getByTestId("stage-progress-cost-limit"), { target: { value: "" } });
    fireEvent.click(button);
    expect(onRun).toHaveBeenLastCalledWith(null);
  });

  it("opens mapping review from the mapping segment", () => {
    const stages = emptyCaseSessionState().stages;
    stages.mapping = {
      state: "action_required",
      detail: { escalated: 1, decided: 2, notes: 0 },
    };
    const onMapping = vi.fn();
    render(<StageProgress stages={stages} forceLabels onMappingClick={onMapping} />);
    expect(screen.getByTestId("stage-progress-mapping")).toHaveAttribute("data-state", "action_required");
    expect(screen.getByTestId("stage-progress-mapping-count")).toHaveTextContent("3");
    fireEvent.click(screen.getByTestId("stage-progress-mapping-button"));
    expect(onMapping).toHaveBeenCalledTimes(1);
  });
});

describe("runButtonEnabled", () => {
  it("follows recorded completion and live gap plus window rules", () => {
    const stages = emptyCaseSessionState().stages;
    expect(runButtonEnabled({
      live: false,
      stages,
      coveredRanges: [],
      samplingRate: 100,
      lastRunEndSample: null,
    })).toBe(false);
    stages.delineation.state = "done";
    stages.mapping.state = "done";
    stages.math.state = "done";
    expect(runButtonEnabled({
      live: false,
      stages,
      coveredRanges: [{ start_sample: 0, end_sample: 200 }],
      samplingRate: 100,
      lastRunEndSample: null,
    })).toBe(true);
    stages.reasoning.state = "running";
    expect(runButtonEnabled({
      live: false,
      stages,
      coveredRanges: [{ start_sample: 0, end_sample: 200 }],
      samplingRate: 100,
      lastRunEndSample: null,
    })).toBe(false);
    stages.reasoning.state = "queued";
    expect(runButtonEnabled({
      live: true,
      stages,
      coveredRanges: [{ start_sample: 0, end_sample: 40 }, { start_sample: 70, end_sample: 100 }],
      samplingRate: 100,
      lastRunEndSample: null,
    })).toBe(false);
    const needed = samplesForSeconds(ANALYSIS_WINDOW_SECONDS, 100);
    expect(runButtonEnabled({
      live: true,
      stages,
      coveredRanges: [{ start_sample: 0, end_sample: needed }],
      samplingRate: 100,
      lastRunEndSample: null,
    })).toBe(true);
    expect(runButtonEnabled({
      live: true,
      stages,
      coveredRanges: [{ start_sample: 0, end_sample: needed }],
      samplingRate: 100,
      lastRunEndSample: needed,
    })).toBe(false);
    expect(runButtonEnabled({
      live: true,
      stages,
      coveredRanges: [{ start_sample: 0, end_sample: needed * 2 }],
      samplingRate: 100,
      lastRunEndSample: needed,
    })).toBe(true);
  });
});

describe("case session parsers", () => {
  it("parses patient context and math verdicts", () => {
    expect(parsePatientContext([{ id: "age", value: 64 }, { id: "", value: 1 }, { id: "troponin" }])).toEqual([
      { id: "age", value: 64 },
      { id: "troponin", value: null },
    ]);
    expect(mathVerdictsFromDetail({
      candidates: [{ id: "STEMI", math_status: "present", confidence_value: "Class IIa" }],
    })).toEqual([
      { id: "STEMI", math_status: "present", confidence_value: "Class IIa", missing_patient: undefined },
    ]);
  });
});

describe("CaseStagePlaceholder", () => {
  it("disappears when its wait stage is done", () => {
    const stages = emptyCaseSessionState().stages;
    const { rerender } = render(<CaseStagePlaceholder waitStage="signal" stages={stages} />);
    expect(screen.getByTestId("case-stage-placeholder")).toBeInTheDocument();
    stages.signal.state = "done";
    rerender(<CaseStagePlaceholder waitStage="signal" stages={stages} />);
    expect(screen.queryByTestId("case-stage-placeholder")).not.toBeInTheDocument();
  });
});

describe("MathVerdictsPanel", () => {
  it("shows verdicts when the math stage is ready", () => {
    const stages = emptyCaseSessionState().stages;
    stages.math = {
      state: "done",
      detail: { candidates: [{ id: "STEMI", math_status: "present", confidence_value: "Class IIa" }] },
    };
    const onReportLink = vi.fn();
    render(
      <MathVerdictsPanel
        stages={stages}
        onReportLink={onReportLink}
      />,
    );
    expect(screen.queryByTestId("show-verdict-button")).not.toBeInTheDocument();
    expect(screen.getByTestId("math-verdict-STEMI")).toHaveTextContent("present");
    expect(screen.getByTestId("report-confidence")).toHaveTextContent("Class IIa");
    fireEvent.click(screen.getByTestId("math-verdict-evidence-STEMI"));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({
      scheme: "node",
      id: "STEMI",
      query: { block: "STEMI" },
    }));
  });

  it("shows a placeholder while math is not ready", () => {
    const stages = emptyCaseSessionState().stages;
    render(<MathVerdictsPanel stages={stages} />);
    expect(screen.getByTestId("math-stage-placeholder")).toBeInTheDocument();
    expect(screen.queryByTestId("math-verdict-list")).not.toBeInTheDocument();
  });
});

describe("PatientContextPanel", () => {
  it("shows mapped fields when mapping is ready", () => {
    const stages = emptyCaseSessionState().stages;
    stages.mapping.state = "done";
    render(
      <PatientContextPanel
        stages={stages}
        fields={[{ id: "age", value: 64 }]}
      />,
    );
    expect(screen.queryByTestId("show-patient-context-button")).not.toBeInTheDocument();
    expect(screen.getByTestId("patient-context-age")).toHaveTextContent("64");
  });

  it("shows a placeholder while mapping is not ready", () => {
    const stages = emptyCaseSessionState().stages;
    render(
      <PatientContextPanel
        stages={stages}
        fields={[{ id: "age", value: 64 }]}
      />,
    );
    expect(screen.getByTestId("mapping-stage-placeholder")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-context-list")).not.toBeInTheDocument();
  });
});

describe("ReportOutOfDateBanner", () => {
  it("shows when the report is marked out of date", () => {
    render(
      <ReportOutOfDateBanner
        outOfDate
        changes={[{ node: "troponin", before: 1, after: 2 }]}
      />,
    );
    expect(screen.getByTestId("report-out-of-date-banner")).toHaveTextContent(
      "Patient values changed after this report",
    );
    expect(screen.getByTestId("report-out-of-date-change-troponin")).toBeInTheDocument();
  });
});

describe("ModelUnreachableNotice", () => {
  it("renders one app-wide line when visible", () => {
    const { rerender } = render(<ModelUnreachableNotice />);
    expect(screen.queryByTestId("model-unreachable-notice")).not.toBeInTheDocument();
    rerender(<ModelUnreachableNotice visible />);
    expect(screen.getByTestId("model-unreachable-notice")).toHaveTextContent("Model unreachable");
  });

  it("shows the classified message and a you-can-fix marker", () => {
    render(
      <ModelUnreachableNotice
        notice={{
          cause: "bad_key",
          message: "The model API key is missing or invalid. Set it in settings.",
          user_fixable: true,
          wait: false,
        }}
      />,
    );
    expect(screen.getByTestId("model-unreachable-message")).toHaveTextContent(
      "The model API key is missing or invalid. Set it in settings.",
    );
    expect(screen.getByTestId("model-unreachable-marker")).toHaveTextContent("You can fix this");
  });

  it("shows just wait for rate limits and outages", () => {
    render(
      <ModelUnreachableNotice
        notice={{
          cause: "rate_limited",
          message: "The provider is rate-limiting requests. Wait a minute and retry.",
          user_fixable: false,
          wait: true,
        }}
      />,
    );
    expect(screen.getByTestId("model-unreachable-marker")).toHaveTextContent("Just wait");
  });

  it("does not guess a marker for an unknown provider message", () => {
    render(
      <ModelUnreachableNotice
        notice={{
          cause: "unknown",
          message: "400: invalid or missing params",
          user_fixable: false,
          wait: false,
        }}
      />,
    );
    expect(screen.getByTestId("model-unreachable-message")).toHaveTextContent("400: invalid or missing params");
    expect(screen.queryByTestId("model-unreachable-marker")).not.toBeInTheDocument();
  });
});

describe("MissingPatientContextLine", () => {
  it("renders the plain missing-context line", () => {
    render(<MissingPatientContextLine visible />);
    expect(screen.getByTestId("missing-patient-context-line")).toHaveTextContent(
      "No patient context: the documents gave no values",
    );
  });
});
