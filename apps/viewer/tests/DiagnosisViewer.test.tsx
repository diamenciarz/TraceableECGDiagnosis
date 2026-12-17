import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DiagnosisViewer } from "../src/components/DiagnosisViewer";
import type { ReasoningLog, ReportBlock, SignalDataPayload, SignalLeadOverlay } from "../src/types";

const chrome = {
  open: true,
  topInset: 0,
  leftPaneWidth: 360,
  maximizedLeftInset: 0,
  maximizedRightInset: 0,
  onClose: () => undefined,
};

const reportBlocks: ReportBlock[] = [
  {
    type: "text",
    markdown: `# Impression

Not [anterior STEMI](node:STEMI).
`,
  },
  {
    type: "fold",
    title: "STEMI evidence",
    id: "dx:STEMI",
    blocks: [{ type: "text", markdown: "Fold body for STEMI." }],
  },
];

const reportLog: ReasoningLog = {
  status: "committed",
  report: reportBlocks,
};

const fallbackLog: ReasoningLog = {
  status: "committed",
  diagnoses: [
    {
      name: "STEMI",
      math_active: true,
      overlay_active: false,
      math_r_peaks: [100],
      overlay_r_peaks: [],
      change: "disabled",
      impact: 1,
      beat_delta: { added: [], removed: [100] },
      motivations: [
        {
          text: "Because {Q}",
          citations: [{ kind: "node", id: "Q" }],
        },
      ],
    },
  ],
};

afterEach(() => {
  cleanup();
});

describe("DiagnosisViewer", () => {
  it("opens in the left pane without using a previous window rect", () => {
    const { rerender } = render(
      <DiagnosisViewer {...chrome} open={false} log={reportLog} onReportLink={vi.fn()} />,
    );
    expect(screen.queryByTestId("diagnosis-viewer")).not.toBeInTheDocument();
    rerender(
      <DiagnosisViewer
        {...chrome}
        open
        log={reportLog}
        maximizeRequestToken={1}
        onReportLink={vi.fn()}
      />,
    );
    expect(screen.getByTestId("diagnosis-viewer")).toHaveStyle({
      left: "0px",
      top: "0px",
      width: "356px",
    });
  });

  it("shows the empty copy when no run exists", () => {
    render(<DiagnosisViewer {...chrome} log={null} onReportLink={vi.fn()} />);
    expect(screen.getByText("No reasoning run yet.")).toBeInTheDocument();
    expect(screen.getByTestId("diagnosis-viewer")).toBeInTheDocument();
    expect(screen.queryByTestId("diagnosis-live-badge")).not.toBeInTheDocument();
  });

  it("shows a Live badge with token use while a live session is open", () => {
    render(
      <DiagnosisViewer
        {...chrome}
        log={null}
        live={{ tokensUsed: 42, tokenCap: null }}
        onReportLink={vi.fn()}
      />,
    );
    const badge = screen.getByTestId("diagnosis-live-badge");
    expect(badge).toHaveTextContent("Live · 42 tokens");
    expect(badge).toHaveAttribute("title", "Token cap off");
  });

  it("shows the token cap on the live badge tooltip", () => {
    render(
      <DiagnosisViewer
        {...chrome}
        log={null}
        live={{ tokensUsed: 42, tokenCap: 1000 }}
        onReportLink={vi.fn()}
      />,
    );
    const badge = screen.getByTestId("diagnosis-live-badge");
    expect(badge).toHaveTextContent("Live · 42 tokens");
    expect(badge).toHaveAttribute("title", "Token cap 1000");
  });

  it("renders a stored report instead of the numeric summary", () => {
    render(<DiagnosisViewer {...chrome} log={reportLog} onReportLink={vi.fn()} />);
    expect(screen.getByRole("link", { name: "anterior STEMI" })).toBeInTheDocument();
    expect(screen.queryByText(/Run summary/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Enabled 0/)).not.toBeInTheDocument();
    expect(screen.getByTestId("report-fold-dx:STEMI")).toBeInTheDocument();
  });

  it("unfolds dx:STEMI once on a maximize token", async () => {
    render(
      <DiagnosisViewer
        {...chrome}
        log={reportLog}
        focusDiagnosis="STEMI"
        maximizeRequestToken={3}
        onReportLink={vi.fn()}
      />,
    );
    await waitFor(() => {
      expect(screen.getByText("Fold body for STEMI.")).toBeInTheDocument();
    });
    expect(screen.getByTestId("report-fold-dx:STEMI").querySelector("[aria-expanded='true']")).not.toBeNull();
  });

  it("falls back to the motivation list when the report list is empty", () => {
    render(
      <DiagnosisViewer
        {...chrome}
        log={{ ...fallbackLog, report: [] }}
        onCitationClick={vi.fn()}
      />,
    );
    expect(screen.getByTestId("diagnosis-viewer-entry-STEMI")).toBeInTheDocument();
    expect(screen.queryByTestId("report-markdown")).not.toBeInTheDocument();
  });

  it("shift-clicks a diagnosis to unfold motivations and Fold all / Unfold all work", () => {
    render(
      <DiagnosisViewer
        {...chrome}
        log={{ ...fallbackLog, report: [] }}
        onCitationClick={vi.fn()}
      />,
    );
    expect(screen.queryByText("Motivation 1")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Expand STEMI" }), { shiftKey: true });
    expect(screen.getByText("Motivation 1")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Q" })).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("diagnosis-viewer-fold-all"));
    expect(screen.queryByText("Motivation 1")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("diagnosis-viewer-unfold-all"));
    expect(screen.getByText("Motivation 1")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Q" })).toBeInTheDocument();
    const body = screen.getByTestId("diagnosis-viewer-body");
    expect(body.querySelector("[data-testid='diagnosis-viewer-fold-all']")).not.toBeNull();
    expect(document.querySelector(".source-viewer-header [data-testid='diagnosis-viewer-fold-all']")).toBeNull();
  });

  it("unfolds nested report folds from Fold all", () => {
    render(
      <DiagnosisViewer
        {...chrome}
        log={{
          status: "committed",
          report: [
            {
              type: "fold",
              title: "outer",
              id: "dx:STEMI",
              blocks: [
                {
                  type: "fold",
                  title: "inner",
                  id: "dx:inner",
                  blocks: [{ type: "text", markdown: "inner body" }],
                },
              ],
            },
          ],
        }}
        onReportLink={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByTestId("diagnosis-viewer-unfold-all"));
    expect(screen.getByText("inner body")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Collapse outer" }), { shiftKey: true });
    expect(screen.queryByText("inner body")).not.toBeInTheDocument();
  });

  it("falls back to the motivation list when there is no report", () => {
    render(<DiagnosisViewer {...chrome} log={fallbackLog} onCitationClick={vi.fn()} />);
    expect(screen.getByTestId("diagnosis-viewer-entry-STEMI")).toBeInTheDocument();
    expect(screen.getByText(/Run summary/)).toBeInTheDocument();
    expect(screen.queryByTestId("report-markdown")).not.toBeInTheDocument();
  });

  it("shows STE bars and duration brackets on report figures only while the main plot overlays do", () => {
    const figureLog: ReasoningLog = {
      status: "committed",
      report: [{ type: "figure", lead: "II", beats: [0, 2] }],
    };
    const signal: SignalDataPayload = {
      signal_id: "signal-1",
      source_kind: "builtin",
      label: "Fixture",
      sampling_rate: 100,
      lead_order: ["II"],
      data: { II: Array.from({ length: 12 }, (_, index) => index) },
    };
    const intervals: Array<[number, number]> = [[0, 3], [3, 6], [6, 9], [9, 12]];
    const hover: SignalLeadOverlay[] = [{
      lead: "II",
      points: [1],
      ranges: [[0, 2]],
      delineation_features: ["R_offsets"],
      range_markers: [{ start: 0, end: 2, depth: 0 }],
      ste_arrows: [{ sample: 1, value: 0.2 }],
    }];
    const { rerender } = render(
      <DiagnosisViewer
        {...chrome}
        log={figureLog}
        onReportLink={vi.fn()}
        signal={signal}
        heartbeatIntervals={intervals}
        interactionHoverOverlays={hover}
      />,
    );

    expect(screen.getByTestId("signal-ste-bar-II-1")).toBeInTheDocument();
    expect(screen.getByTestId("signal-range-bracket-active-II-0")).toHaveClass("signal-range-trace-hover");

    rerender(
      <DiagnosisViewer
        {...chrome}
        log={figureLog}
        onReportLink={vi.fn()}
        signal={signal}
        heartbeatIntervals={intervals}
      />,
    );

    expect(screen.queryByTestId("signal-ste-bar-II-1")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-range-bracket-active-II-0")).not.toBeInTheDocument();
  });

  it("shows heartbeat fills, index guides, and delineation focus on report figures with the main plot", () => {
    const figureLog: ReasoningLog = {
      status: "committed",
      report: [{ type: "figure", lead: "II", beats: [0, 2] }],
    };
    const signal: SignalDataPayload = {
      signal_id: "signal-1",
      source_kind: "builtin",
      label: "Fixture",
      sampling_rate: 100,
      lead_order: ["II"],
      data: { II: Array.from({ length: 12 }, (_, index) => index) },
      delineation: {
        II: {
          R_onsets: [1, 7],
          R_peaks: [2],
        },
      },
    };
    const intervals: Array<[number, number]> = [[0, 3], [3, 6], [6, 9], [9, 12]];
    const { rerender } = render(
      <DiagnosisViewer
        {...chrome}
        log={figureLog}
        onReportLink={vi.fn()}
        signal={signal}
        heartbeatIntervals={intervals}
        interactionHoverOverlays={[{
          lead: "II",
          points: [1],
          ranges: [[0, 2]],
          delineation_features: ["R_onsets"],
        }]}
        indexGuideOverlays={[{
          lead: "II",
          points: [1],
          ranges: [],
          index_guides: [{ sample: 1, status: "used" }],
          heartbeat_fills: [
            { start: 0, end: 3, present: true, status: "used" },
            { start: 6, end: 9, present: false, status: "missing" },
          ],
        }]}
      />,
    );

    expect(screen.getByTestId("signal-heartbeat-fill-II-used-0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-fill-II-missing-3")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-missing-II-3")).toHaveTextContent("?");
    expect(screen.getByTestId("signal-index-hover-guide-II-1")).toBeInTheDocument();
    expect(screen.getByTestId("report-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-tone", "hover");
    expect(screen.getByTestId("report-delineation-II-R_peaks-2")).toHaveAttribute("data-trace-aligned", "false");

    rerender(
      <DiagnosisViewer
        {...chrome}
        log={figureLog}
        onReportLink={vi.fn()}
        signal={signal}
        heartbeatIntervals={intervals}
      />,
    );

    expect(screen.queryByTestId("signal-heartbeat-fill-II-used-0")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-index-hover-guide-II-1")).not.toBeInTheDocument();
    expect(screen.getByTestId("report-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-aligned", "false");
  });
});
