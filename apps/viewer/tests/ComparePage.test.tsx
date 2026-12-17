import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ComparePage } from "../src/components/compare/ComparePage";
import type { BuilderRunSummary, CompareReport } from "../src/services/api";

const mocks = vi.hoisted(() => ({
  fetchBuilderRuns: vi.fn(),
  compareBuilderGraphs: vi.fn(),
  matchBuilderDiagnoses: vi.fn(),
  saveActiveKb: vi.fn(),
}));

vi.mock("../src/services/api", () => ({
  fetchBuilderRuns: mocks.fetchBuilderRuns,
  compareBuilderGraphs: mocks.compareBuilderGraphs,
  matchBuilderDiagnoses: mocks.matchBuilderDiagnoses,
  saveActiveKb: mocks.saveActiveKb,
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

const runs: BuilderRunSummary[] = [
  {
    id: "run_a",
    agent_name: "V9",
    builder: "V9",
    parent: "parent_run",
    status: "completed",
    has_graph: true,
    graphs: ["run_a/Graph.graphml", "run_a/checkpoints/0001_dx/Graph.graphml"],
  },
  {
    id: "run_b",
    agent_name: "V4",
    builder: "V4",
    parent: null,
    status: "completed",
    has_graph: true,
    graphs: ["run_b/Graph.graphml"],
  },
];

const report: CompareReport = {
  summary: {
    diagnosis_overlap: {
      value: 0.5,
      explanation: "2 matched diagnoses out of 4 in the union.",
      matched: 2,
      union: 4,
    },
    rule_agreement: {
      value: 0.8,
      explanation: "Mean rule-tree similarity across 1 paired rules on matched diagnoses.",
      paired_rules: 1,
    },
    threshold_agreement: {
      value: 0,
      explanation: "0 of 1 shared numeric cut-offs have equal values.",
      equal: 0,
      shared: 1,
    },
    citation_overlap: {
      value: 0.5,
      explanation: "1 of 2 cited passages are shared (same section, overlapping [start, end) offsets).",
      shared_passages: 1,
      passages: 2,
    },
    patient_agreement: {
      value: null,
      explanation: "Patient agreement stays empty until an evaluation test set is chosen.",
    },
  },
  source_coverage: {
    passage_rule: "Two spans are the same passage when section_id is the same and the half-open offsets [start, end) overlap.",
    sources: [
      {
        source_id: "Book",
        sections: [
          {
            source_id: "Book",
            section_id: "Book/S1",
            section: "S1",
            a: true,
            b: true,
            spans_a: 1,
            spans_b: 1,
          },
          {
            source_id: "Book",
            section_id: "Book/S2",
            section: "S2",
            a: true,
            b: false,
            spans_a: 1,
            spans_b: 0,
          },
        ],
      },
    ],
  },
  diagnoses: {
    decisions_applied: false,
    rows: [
      { a: "STEMI", b: "STEMI", a_name: "STEMI", b_name: "STEMI", kind: "exact", score: 100, reason: "" },
      { a: "LBBB", b: "LBBB_b", a_name: "LBBB", b_name: "Left bundle", kind: "llm", score: 90, reason: "same conduction delay" },
      { a: "RCA", b: "LCx", a_name: "RCA", b_name: "LCx", kind: "candidate", score: 40, reason: "" },
      { a: "Pericarditis", b: "", a_name: "Pericarditis", b_name: "", kind: "only_a", score: null },
      { a: "", b: "NSTEMI", a_name: "", b_name: "NSTEMI", kind: "only_b", score: null },
    ],
  },
  rules: {
    boards: [
      {
        diagnosis_a: "STEMI",
        diagnosis_b: "STEMI",
        diagnosis_a_name: "STEMI",
        diagnosis_b_name: "STEMI",
        rows: [
          {
            rule_a: { id: "st", name: "ST rule", type: "Rule", formula: "ST >= 1", text: "", children: [] },
            rule_b: { id: "st", name: "ST rule", type: "Rule", formula: "ST >= 2", text: "", children: [] },
            differences: [
              {
                kind: "changed_threshold",
                feature: "ST_deviation_J_point_lead_aVL",
                operator: ">=",
                value_a: 1,
                value_b: 2,
              },
              { kind: "removed_condition", expression: "iii_cut" },
              { kind: "different_quote", side: "a", section_id: "Book/S1", start: 0, end: 4 },
            ],
          },
        ],
      },
    ],
  },
};

function renderPage() {
  return render(<ComparePage open onClose={() => {}} />);
}

describe("ComparePage", () => {
  afterEach(() => {
    cleanup();
    mocks.fetchBuilderRuns.mockReset();
    mocks.compareBuilderGraphs.mockReset();
    mocks.matchBuilderDiagnoses.mockReset();
  });

  it("picks two knowledge bases, showing parent, builder, and checkpoints", async () => {
    mocks.fetchBuilderRuns.mockResolvedValue(runs);
    mocks.compareBuilderGraphs.mockResolvedValue(report);
    renderPage();

    expect(await screen.findByTestId("compare-parent-a-run_a")).toHaveTextContent("Parent parent_run");
    expect(screen.getByTestId("compare-builder-a-run_a")).toHaveTextContent("Builder V9");
    expect(screen.getByTestId("compare-parent-b-run_b")).toHaveTextContent("Parent —");
    expect(screen.getByTestId("compare-builder-b-run_b")).toHaveTextContent("Builder V4");
    expect(screen.getByTestId("compare-choice-a-run_a/checkpoints/0001_dx/Graph.graphml")).toHaveTextContent("0001_dx");

    fireEvent.click(screen.getByTestId("compare-choice-a-run_a/Graph.graphml"));
    fireEvent.click(screen.getByTestId("compare-choice-b-run_a/Graph.graphml"));
    expect(screen.getByTestId("compare-confirm")).toBeDisabled();

    fireEvent.click(screen.getByTestId("compare-choice-b-run_b/Graph.graphml"));
    expect(screen.getByTestId("compare-confirm")).toBeEnabled();
    fireEvent.click(screen.getByTestId("compare-confirm"));
    await waitFor(() => {
      expect(mocks.compareBuilderGraphs).toHaveBeenCalledWith(
        "run_a/Graph.graphml",
        "run_b/Graph.graphml",
      );
    });
  });

  it("shows the five scores, an empty patient agreement, alignment bands, and marked differences", async () => {
    mocks.fetchBuilderRuns.mockResolvedValue(runs);
    mocks.compareBuilderGraphs.mockResolvedValue(report);
    renderPage();
    await screen.findByTestId("compare-choice-a-run_a/Graph.graphml");
    fireEvent.click(screen.getByTestId("compare-choice-a-run_a/Graph.graphml"));
    fireEvent.click(screen.getByTestId("compare-choice-b-run_b/Graph.graphml"));
    fireEvent.click(screen.getByTestId("compare-confirm"));

    const summary = await screen.findByTestId("compare-summary");
    expect(within(summary).getByTestId("compare-score-diagnosis-overlap")).toHaveTextContent("50.0%");
    expect(within(summary).getByTestId("compare-score-diagnosis-overlap")).toHaveTextContent(
      "2 matched diagnoses out of 4 in the union.",
    );
    expect(within(summary).getByTestId("compare-score-rule-agreement")).toHaveTextContent("80.0%");
    expect(within(summary).getByTestId("compare-score-threshold-agreement")).toHaveTextContent("0.0%");
    expect(within(summary).getByTestId("compare-score-citation-overlap")).toHaveTextContent("50.0%");
    const patient = within(summary).getByTestId("compare-score-patient-agreement");
    expect(patient).toHaveTextContent("—");
    expect(patient).toHaveTextContent("Patient agreement stays empty until an evaluation test set is chosen.");
    expect(patient).toHaveClass("is-empty");

    expect(screen.getByTestId("compare-patient-empty")).toHaveTextContent(
      "Patient agreement stays empty until an evaluation test set is chosen.",
    );
    const grid = screen.getByTestId("compare-patient-grid");
    expect(grid).toHaveTextContent("A only");
    expect(grid).toHaveTextContent("B only");
    expect(grid).toHaveTextContent("Both");
    expect(grid).toHaveTextContent("Neither");
    expect(grid).toHaveTextContent("No evaluation test set is chosen, so this grid is empty.");
    expect(within(grid).queryByRole("button")).not.toBeInTheDocument();

    expect(screen.getByTestId("compare-band-STEMI")).toHaveAttribute("data-kind", "exact");
    expect(screen.getByTestId("compare-band-LBBB")).toHaveAttribute("data-kind", "llm");
    expect(screen.getByTestId("compare-reason-LBBB")).toHaveTextContent("same conduction delay");
    expect(screen.getByTestId("compare-proposed-RCA")).toHaveAttribute("data-kind", "candidate");
    expect(screen.getByTestId("compare-proposed-note")).toHaveTextContent("not counted");
    expect(screen.queryByTestId("compare-band-RCA")).not.toBeInTheDocument();
    expect(screen.queryByTestId("compare-unmatched-a-RCA")).not.toBeInTheDocument();
    expect(screen.queryByTestId("compare-unmatched-b-LCx")).not.toBeInTheDocument();
    expect(screen.getByTestId("compare-unmatched-a-Pericarditis")).toBeInTheDocument();
    expect(screen.getByTestId("compare-unmatched-b-NSTEMI")).toBeInTheDocument();
    expect(screen.getByTestId("compare-unmatched-a")).not.toHaveTextContent("STEMI");
    expect(screen.getByTestId("compare-match-diagnoses")).toHaveTextContent("Match diagnoses");

    expect(screen.queryByTestId("compare-differences-0")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-compare-rule-diagnosis-toggle-0"));
    const diffs = screen.getByTestId("compare-differences-0");
    expect(diffs).toHaveTextContent("Changed threshold: ST_deviation_J_point_lead_aVL >= 1 vs 2");
    expect(diffs).toHaveTextContent("Removed condition: iii_cut");
    expect(diffs).toHaveTextContent("Different quote (A): Book/S1 [0, 4)");
    expect(screen.getByTestId("builder-compare-rule-card-a-st")).toHaveTextContent("ST rule");

    expect(screen.getByTestId("compare-coverage-Book/S1-a")).toHaveClass("is-cited");
    expect(screen.getByTestId("compare-coverage-Book/S2-b")).toHaveClass("is-gap");
  });

  it("matches diagnoses from the button and shows the saved decision", async () => {
    mocks.fetchBuilderRuns.mockResolvedValue(runs);
    mocks.compareBuilderGraphs.mockResolvedValue(report);
    const matched = {
      ...report,
      diagnoses: {
        decisions_applied: true,
        rows: [
          { a: "STEMI", b: "STEMI", a_name: "STEMI", b_name: "STEMI", kind: "exact", score: 100, reason: "" },
          { a: "LBBB", b: "LBBB_b", a_name: "LBBB", b_name: "Left bundle", kind: "llm", score: 90, reason: "same conduction delay" },
          { a: "RCA", b: "", a_name: "RCA", b_name: "", kind: "only_a", score: null },
          { a: "", b: "LCx", a_name: "", b_name: "LCx", kind: "only_b", score: null },
          { a: "Pericarditis", b: "", a_name: "Pericarditis", b_name: "", kind: "only_a", score: null },
          { a: "", b: "NSTEMI", a_name: "", b_name: "NSTEMI", kind: "only_b", score: null },
        ],
      },
    };
    mocks.matchBuilderDiagnoses.mockResolvedValue(matched);
    renderPage();
    await screen.findByTestId("compare-choice-a-run_a/Graph.graphml");
    fireEvent.click(screen.getByTestId("compare-choice-a-run_a/Graph.graphml"));
    fireEvent.click(screen.getByTestId("compare-choice-b-run_b/Graph.graphml"));
    fireEvent.click(screen.getByTestId("compare-confirm"));
    const button = await screen.findByTestId("compare-match-diagnoses");
    fireEvent.click(button);
    await waitFor(() => {
      expect(mocks.matchBuilderDiagnoses).toHaveBeenCalledWith(
        "run_a/Graph.graphml",
        "run_b/Graph.graphml",
        { matcher: "earlier", costLimitUsd: 2 },
      );
      expect(screen.getByTestId("compare-matcher")).toHaveValue("earlier");
      expect(screen.getByTestId("compare-cost-limit")).toHaveValue("2");
    });
    expect(screen.getByTestId("compare-match-diagnoses")).toHaveTextContent("Match again");
    expect(screen.queryByTestId("compare-proposed-RCA")).not.toBeInTheDocument();
    expect(screen.getByTestId("compare-unmatched-a-RCA")).toBeInTheDocument();
    expect(screen.getByTestId("compare-unmatched-b-LCx")).toBeInTheDocument();
    expect(screen.getByTestId("compare-reason-LBBB")).toHaveTextContent("same conduction delay");
  });
});
