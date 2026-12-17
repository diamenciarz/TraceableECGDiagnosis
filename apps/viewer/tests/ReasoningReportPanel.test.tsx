import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchReasoningReport: vi.fn(),
  };
});

import { fetchReasoningReport, type ReasoningReportPayload } from "../src/services/api";
import { ReasoningReportPanel } from "../src/components/reasoning/ReasoningReportPanel";

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

const incompleteReport: ReasoningReportPayload = {
  submitted: false,
  draft: false,
  incomplete: true,
  stop_reason: "cost limit reached",
  fallback_reason: "cost limit reached",
  status: "completed",
  sections: {},
  document: {
    schema_version: 1,
    sections: [
      {
        id: "findings",
        title: "Findings",
        body: "Incomplete report (automated fallback). The run ended without submit_report (cost limit reached).",
      },
      {
        id: "conclusion",
        title: "Conclusion",
        body: "Still-open rows (math status):\n- Long QT ([[Long_QT]]): ledger open",
      },
    ],
  },
};

describe("ReasoningReportPanel", () => {
  it("shows an incomplete report with the cost-limit stop reason, never an error or draft", async () => {
    vi.mocked(fetchReasoningReport).mockResolvedValue(incompleteReport);
    render(<ReasoningReportPanel path="demo/zero_beat/V5" />);
    const label = await screen.findByTestId("reasoning-report-incomplete-label");
    expect(label).toHaveTextContent("Incomplete report — cost limit reached");
    expect(screen.getByTestId("reasoning-report-panel")).toHaveAttribute("data-incomplete", "true");
    expect(screen.getByTestId("reasoning-report-panel")).toHaveAttribute("data-draft", "false");
    expect(screen.queryByTestId("reasoning-report-draft-label")).not.toBeInTheDocument();
    expect(screen.queryByText(/error/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Still-open rows/)).toBeVisible();
  });

  it("reuses the incomplete label for a legacy post-commit cost stop", () => {
    render(
      <ReasoningReportPanel
        path=""
        incomplete
        stopReason="cost limit reached"
        legacyMarkdown="partial draft"
      />,
    );
    expect(screen.getByTestId("reasoning-report-incomplete-label")).toHaveTextContent(
      "Incomplete report — cost limit reached",
    );
    expect(screen.getByTestId("reasoning-report-panel")).toHaveAttribute("data-incomplete", "true");
    expect(screen.getByTestId("reasoning-report-panel")).toHaveAttribute("data-draft", "false");
    expect(screen.queryByTestId("reasoning-report-draft-label")).not.toBeInTheDocument();
    expect(screen.queryByText(/error/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/did not commit/i)).not.toBeInTheDocument();
    expect(screen.getByTestId("reasoning-report-legacy")).toHaveTextContent("partial draft");
  });
});
