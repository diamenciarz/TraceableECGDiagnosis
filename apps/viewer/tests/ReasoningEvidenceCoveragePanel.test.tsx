import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ReasoningEvidenceCoveragePanel } from "../src/components/reasoning/ReasoningEvidenceCoveragePanel";
import {
  EVIDENCE_LEVEL_CLASS,
  LEDGER_STATUS_CLASS,
  ledgerStatusClass,
} from "../src/components/reasoning/reasoningCoverageStatus";
import * as api from "../src/services/api";

const fixtureVisits = [
  {
    file_name: "Long_QT",
    version: "present:code",
    sections: [
      { index: 0, title: "Rules", source_id: "rules", write_count: 2, writes: [] },
      { index: 1, title: "Features", source_id: "features", write_count: 3, writes: [] },
      { index: 2, title: "Qualifiers", source_id: "qualifiers", write_count: 1, writes: [] },
      { index: 3, title: "Quotes", source_id: "quotes", write_count: 0, writes: [] },
      { index: 4, title: "Patient fields", source_id: "patient", write_count: 1, writes: [] },
      { index: 5, title: "Documents", source_id: "documents", write_count: 0, writes: [] },
    ],
  },
  {
    file_name: "RBBB",
    version: "open:",
    sections: [
      { index: 0, title: "Rules", source_id: "rules", write_count: 1, writes: [] },
      { index: 1, title: "Features", source_id: "features", write_count: 1, writes: [] },
      { index: 2, title: "Qualifiers", source_id: "qualifiers", write_count: 1, writes: [] },
      { index: 3, title: "Quotes", source_id: "quotes", write_count: 1, writes: [] },
      { index: 4, title: "Patient fields", source_id: "patient", write_count: 1, writes: [] },
      { index: 5, title: "Documents", source_id: "documents", write_count: 1, writes: [] },
    ],
  },
  {
    file_name: "STEMI",
    version: "present:agent",
    sections: [
      { index: 0, title: "Rules", source_id: "rules", write_count: 3, writes: [] },
      { index: 1, title: "Features", source_id: "features", write_count: 2, writes: [] },
      { index: 2, title: "Qualifiers", source_id: "qualifiers", write_count: 2, writes: [] },
      { index: 3, title: "Quotes", source_id: "quotes", write_count: 2, writes: [] },
      { index: 4, title: "Patient fields", source_id: "patient", write_count: 2, writes: [] },
      { index: 5, title: "Documents", source_id: "documents", write_count: 2, writes: [] },
    ],
  },
];

const fixtureLedger = [
  { diagnosis: "Long_QT", status: "present", decided_by: "code" },
  { diagnosis: "RBBB", status: "open", decided_by: "" },
  { diagnosis: "STEMI", status: "present", decided_by: "agent" },
];

describe("ReasoningEvidenceCoveragePanel", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("loads coverage from the API and groups rows by status and decided-by", async () => {
    vi.spyOn(api, "fetchReasoningCoverage").mockResolvedValue({
      ledger_rows: fixtureLedger,
      section_visits: fixtureVisits,
    });

    render(<ReasoningEvidenceCoveragePanel path="g1/offline/ds1/run_a" />);

    await waitFor(() => {
      expect(screen.getByTestId("reasoning-coverage-group-open|")).toBeInTheDocument();
    });

    expect(screen.getByTestId("reasoning-coverage-group-present|code")).toBeInTheDocument();
    expect(screen.getByTestId("reasoning-coverage-group-present|agent")).toBeInTheDocument();
    expect(screen.getByTestId("reasoning-coverage-columns")).toHaveTextContent("Rules");
    expect(screen.getByTestId("reasoning-coverage-heatmap-open|")).toHaveTextContent("RBBB");
    expect(screen.getByTestId("reasoning-coverage-group-present|code-decided-by")).toHaveTextContent("code");
    expect(screen.getByTestId("reasoning-coverage-group-present|agent-decided-by")).toHaveTextContent("agent");
  });

  it("folds pre-closed groups by default and keeps open rows visible", async () => {
    vi.spyOn(api, "fetchReasoningCoverage").mockResolvedValue({
      ledger_rows: fixtureLedger,
      section_visits: fixtureVisits,
    });

    render(<ReasoningEvidenceCoveragePanel path="g1/offline/ds1/run_a" />);

    await waitFor(() => {
      expect(screen.getByTestId("reasoning-coverage-heatmap-open|")).toBeInTheDocument();
    });

    expect(screen.queryByTestId("reasoning-coverage-heatmap-present|code")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("reasoning-coverage-group-present|code"));
    expect(screen.getByTestId("reasoning-coverage-heatmap-present|code")).toBeInTheDocument();
  });

  it("selects a diagnosis when a row is clicked", async () => {
    vi.spyOn(api, "fetchReasoningCoverage").mockResolvedValue({
      ledger_rows: fixtureLedger,
      section_visits: fixtureVisits,
    });
    const onDiagnosisSelect = vi.fn();

    render(
      <ReasoningEvidenceCoveragePanel
        path="g1/offline/ds1/run_a"
        onDiagnosisSelect={onDiagnosisSelect}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("reasoning-coverage-heatmap-open|")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("reasoning-coverage-heatmap-open|-row-RBBB"));
    expect(onDiagnosisSelect).toHaveBeenCalledWith("RBBB");
  });

  it("shows evidence level tooltips via cell aria labels", async () => {
    vi.spyOn(api, "fetchReasoningCoverage").mockResolvedValue({
      ledger_rows: fixtureLedger,
      section_visits: fixtureVisits,
    });

    render(<ReasoningEvidenceCoveragePanel path="g1/offline/ds1/run_a" />);

    await waitFor(() => {
      expect(screen.getByTestId("reasoning-coverage-cell-RBBB/rules")).toBeInTheDocument();
    });

    expect(screen.getByTestId("reasoning-coverage-cell-RBBB/rules")).toHaveAttribute(
      "aria-label",
      "Rules, Not inspected",
    );
  });

  it("applies the shared ledger-status classes to legend, chips, bars, and summary controls", async () => {
    vi.spyOn(api, "fetchReasoningCoverage").mockResolvedValue({
      ledger_rows: fixtureLedger,
      section_visits: fixtureVisits,
    });

    render(<ReasoningEvidenceCoveragePanel path="g1/offline/ds1/run_a" />);

    await waitFor(() => {
      expect(screen.getByTestId("reasoning-coverage-legend-open")).toBeInTheDocument();
    });

    for (const status of ["open", "present"] as const) {
      const className = ledgerStatusClass(status);
      expect(screen.getByTestId(`reasoning-coverage-legend-${status}`)).toHaveClass(className);
      expect(screen.getByTestId(`reasoning-coverage-summary-${status}`)).toHaveClass(className);
      expect(LEDGER_STATUS_CLASS[status]).toBe(className);
    }

    expect(screen.getByTestId("reasoning-coverage-group-open|-status-chip")).toHaveClass(
      ledgerStatusClass("open"),
    );
    expect(screen.getByTestId("reasoning-coverage-group-open|-status-bar")).toHaveClass(
      ledgerStatusClass("open"),
    );
  });

  it("applies shared evidence-level classes to heatmap cells and the level legend", async () => {
    vi.spyOn(api, "fetchReasoningCoverage").mockResolvedValue({
      ledger_rows: fixtureLedger,
      section_visits: fixtureVisits,
    });

    render(<ReasoningEvidenceCoveragePanel path="g1/offline/ds1/run_a" />);

    await waitFor(() => {
      expect(screen.getByTestId("reasoning-coverage-cell-RBBB/rules")).toBeInTheDocument();
    });

    expect(screen.getByTestId("reasoning-coverage-evidence-legend-1")).toHaveClass(EVIDENCE_LEVEL_CLASS[1]);
    expect(screen.getByTestId("reasoning-coverage-cell-RBBB/rules")).toHaveClass(EVIDENCE_LEVEL_CLASS[1]);
  });

  it("expands every group for a status when its summary segment is clicked", async () => {
    vi.spyOn(api, "fetchReasoningCoverage").mockResolvedValue({
      ledger_rows: fixtureLedger,
      section_visits: fixtureVisits,
    });

    render(<ReasoningEvidenceCoveragePanel path="g1/offline/ds1/run_a" />);

    await waitFor(() => {
      expect(screen.getByTestId("reasoning-coverage-summary-present")).toBeInTheDocument();
    });

    expect(screen.queryByTestId("reasoning-coverage-heatmap-present|code")).not.toBeInTheDocument();
    expect(screen.queryByTestId("reasoning-coverage-heatmap-present|agent")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("reasoning-coverage-summary-present"));
    expect(screen.getByTestId("reasoning-coverage-heatmap-present|code")).toBeInTheDocument();
    expect(screen.getByTestId("reasoning-coverage-heatmap-present|agent")).toBeInTheDocument();
  });

  it("tags diagnosis row buttons with the ledger status class for their group", async () => {
    vi.spyOn(api, "fetchReasoningCoverage").mockResolvedValue({
      ledger_rows: fixtureLedger,
      section_visits: fixtureVisits,
    });

    render(<ReasoningEvidenceCoveragePanel path="g1/offline/ds1/run_a" />);

    await waitFor(() => {
      expect(screen.getByTestId("reasoning-coverage-heatmap-open|-row-RBBB")).toBeInTheDocument();
    });

    expect(screen.getByTestId("reasoning-coverage-heatmap-open|-row-RBBB")).toHaveClass(
      ledgerStatusClass("open"),
    );

    fireEvent.click(screen.getByTestId("reasoning-coverage-group-present|code"));
    expect(screen.getByTestId("reasoning-coverage-heatmap-present|code-row-Long_QT")).toHaveClass(
      ledgerStatusClass("present"),
    );
  });
});
