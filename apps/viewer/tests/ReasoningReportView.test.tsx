import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("../src/services/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/api")>();
  return {
    ...actual,
    fetchWikiIndex: vi.fn(async () => []),
    fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
    fetchPatientAssignmentCache: vi.fn(),
    savePatientAssignmentCache: vi.fn(),
    evaluateSignal: vi.fn(),
    startReasoningRun: vi.fn(),
    runLiveSession: vi.fn(),
  };
});

import type { ReasoningReportSection } from "../src/services/api";
import { ReasoningReportView } from "../src/components/reasoning/ReasoningReportView";
import { StepLink } from "../src/components/report/widgetData";

const ZERO_BEAT_SECTIONS: ReasoningReportSection[] = [
  {
    id: "header_note",
    title: "Header note",
    body: "Automated ECG interpretation for physician review.",
    folds: [{ id: "system_limits", title: "System limits", body: "Limits copy.", open: false }],
  },
  {
    id: "technical_quality",
    title: "Technical quality",
    body: "The recording window cannot be interpreted (0 analysable beats).",
    folds: [{ id: "lead_quality", title: "Lead quality", body: "No beats detail.", open: false }],
  },
  {
    id: "not_assessed",
    title: "Not assessed",
    body: "Summary line for not assessed.",
    items: [
      { kind: "not_assessed", diagnosis: "STEMI", label: "STEMI", reason: "No ECG rule", serious: false },
      { kind: "not_assessed", diagnosis: "Long_QT", label: "Long QT", reason: "No ECG rule", serious: true },
      {
        kind: "not_assessed",
        diagnosis: "Right_Bundle_Branch_Block",
        label: "Right Bundle Branch Block",
        reason: "No ECG rule",
        serious: false,
      },
    ],
    folds: [
      { id: "not_assessed_STEMI", title: "STEMI", body: "Fold detail STEMI", open: false },
      { id: "not_assessed_Long_QT", title: "Long QT", body: "Fold detail Long QT", open: false },
      {
        id: "not_assessed_Right_Bundle_Branch_Block",
        title: "Right Bundle Branch Block",
        body: "Fold detail RBBB",
        open: false,
      },
    ],
  },
  {
    id: "considered_excluded",
    title: "Considered and excluded",
    body: "None ruled out.",
    folds: [{ id: "ruled_out_by_category", title: "Ruled-out diagnoses", body: "None.", open: false }],
  },
];

afterEach(() => {
  cleanup();
});

describe("ReasoningReportView", () => {
  it("shows every Not assessed item as a collapsed fold", () => {
    render(<ReasoningReportView sections={ZERO_BEAT_SECTIONS} />);
    expect(screen.getByTestId("reasoning-report-fold-not_assessed_STEMI")).toBeVisible();
    expect(screen.getByTestId("reasoning-report-fold-not_assessed_Long_QT")).toBeVisible();
    expect(screen.getByTestId("reasoning-report-fold-not_assessed_Right_Bundle_Branch_Block")).toBeVisible();
    expect(screen.queryByTestId("reasoning-report-fold-body-not_assessed_STEMI")).not.toBeInTheDocument();
  });

  it("expands all fold bodies in print mode", () => {
    render(<ReasoningReportView sections={ZERO_BEAT_SECTIONS} expandAllForPrint />);
    expect(screen.getByTestId("reasoning-report-fold-body-system_limits")).toBeVisible();
    expect(screen.getByTestId("reasoning-report-fold-body-lead_quality")).toBeVisible();
    expect(screen.getByTestId("reasoning-report-fold-body-not_assessed_STEMI")).toBeVisible();
    expect(screen.getByTestId("reasoning-report-fold-body-ruled_out_by_category")).toBeVisible();
  });

  it("wraps Findings and Conclusion with AiText when showAiMarker is set", () => {
    render(
      <ReasoningReportView
        showAiMarker
        sections={[
          { id: "header_note", title: "Header", body: "Code-written header." },
          { id: "findings", title: "Findings", body: "Model findings." },
          { id: "conclusion", title: "Conclusion", body: "Model conclusion." },
        ]}
      />,
    );
    const markers = screen.getAllByTestId("ai-text");
    expect(markers).toHaveLength(2);
    expect(screen.getByTestId("reasoning-report-section-header_note").querySelector("[data-testid='ai-text']")).toBeNull();
  });

  it("does not wrap code sections when showAiMarker is false", () => {
    render(
      <ReasoningReportView
        sections={[
          { id: "findings", title: "Findings", body: "Model findings." },
        ]}
      />,
    );
    expect(screen.queryByTestId("ai-text")).not.toBeInTheDocument();
  });

  it("renders the changes made during review section", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "changes_during_review",
            title: "Changes made during review",
            body: "- Feature st_deviation_j_point V3 all beats all — 0.2 → 1 — Rechecked.",
          },
        ]}
      />,
    );
    expect(screen.getByTestId("reasoning-report-section-changes_during_review")).toBeVisible();
    expect(screen.getByText(/0.2 → 1/)).toBeVisible();
  });

  it("opens the evidence drawer with code checks when present", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "findings",
            title: "Findings",
            body: "Borderline QT [E1: preview text].",
          },
        ]}
        codeChecks={{ by_evidence_id: { E1: { ref_resolved: true } } }}
      />,
    );
    fireEvent.click(screen.getByTestId("reasoning-evidence-ref-E1"));
    expect(screen.getByTestId("reasoning-report-evidence-drawer")).toBeVisible();
    expect(screen.getByTestId("reasoning-report-code-checks")).toHaveTextContent("ref_resolved");
  });

  it("renders an inline value embed without treating it as a widget", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "findings",
            title: "Findings",
            body: "QRS duration {{value feature=qrs_duration lead=V1}}.",
          },
        ]}
      />,
    );
    const value = screen.getByTestId("reasoning-report-value");
    expect(value).toHaveTextContent("{{value feature=qrs_duration lead=V1}}");
    expect(value).toHaveAttribute("data-feature", "qrs_duration");
    expect(value).toHaveAttribute("data-lead", "V1");
    expect(screen.queryByTestId("reasoning-report-not-measured")).not.toBeInTheDocument();
  });

  it("renders not measured for gauge embeds flagged in preview", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "findings",
            title: "Findings",
            body: "QT {{gauge feature=qt_interval lead=V2}} (not measured)",
          },
        ]}
      />,
    );
    expect(screen.getByTestId("reasoning-report-not-measured")).toHaveTextContent("not measured");
  });

  it("renders multiple wiki target links on a multi-feature table widget", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "findings",
            title: "Findings",
            body: "{{table features=qrs_duration,pr_interval beats=0,1}}",
            widgets: [
              {
                raw: "{{table features=qrs_duration,pr_interval beats=0,1}}",
                not_measured: false,
                block: {
                  type: "table",
                  features: ["qrs_duration", "pr_interval"],
                  beats: [0, 1],
                },
                wiki_targets: [
                  { type: "feature", id: "qrs_duration" },
                  { type: "feature", id: "pr_interval" },
                ],
              },
            ],
          },
        ]}
      />,
    );
    expect(screen.getByTestId("reasoning-wiki-findings-0-feature-qrs_duration")).toBeVisible();
    expect(screen.getByTestId("reasoning-wiki-findings-0-feature-pr_interval")).toBeVisible();
  });

  it("renders gauge, trend, strip and missing values from the filled payload", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "findings",
            title: "Findings",
            body:
              "{{gauge feature=qrs_duration lead=V1}} {{trend feature=qt_interval range=all}} {{strip lead=V1 beats=0,1,2}} {{missing diagnosis=Long_QT}}",
            widgets: [
              {
                raw: "{{gauge feature=qrs_duration lead=V1}}",
                not_measured: false,
                block: {
                  type: "gauge",
                  feature: "qrs_duration",
                  group: "V1",
                  value: 80,
                  threshold: 120,
                  unit: "ms",
                },
              },
              {
                raw: "{{trend feature=qt_interval range=all}}",
                not_measured: false,
                block: {
                  type: "trend",
                  feature: "qt_interval",
                  range: "all",
                  points: [{ ordinal: 0, value: 400, window: null }],
                },
              },
              {
                raw: "{{strip lead=V1 beats=0,1,2}}",
                not_measured: false,
                block: {
                  type: "strip",
                  lead: "V1",
                  beats: [0, 1, 2],
                  feature_values: { qrs_duration: { "0": 80, "1": 80, "2": 80 } },
                },
              },
              {
                raw: "{{missing diagnosis=Long_QT}}",
                not_measured: false,
                block: {
                  type: "missing",
                  entries: [{ diagnosis: "Long_QT", fields: [{ id: "age", label: "age", datatype: "number" }] }],
                },
              },
            ],
          },
        ]}
      />,
    );
    expect(screen.getByTestId("report-gauge")).toHaveTextContent("80");
    expect(screen.getByTestId("report-gauge")).toHaveTextContent("120");
    expect(screen.getByTestId("report-trend")).toHaveTextContent("400");
    expect(screen.getByTestId("report-strip-values")).toHaveTextContent("80");
    expect(screen.getByTestId("missing-patient-info")).toHaveTextContent("age");
  });

  it("keeps excluded collapsed and opens nested conclusion evidence folds", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "conclusion",
            title: "Conclusion",
            body: "[[STEMI]].",
            folds: [
              {
                id: "conclusion_STEMI",
                title: "Anterior ST elevation",
                body: "E1: every path rule fired",
                open: false,
                folds: [
                  {
                    id: "conclusion_STEMI_trace",
                    title: "Source excerpt and rule trace",
                    body: "stemi_rule — ST_deviation_J_point_lead_V3 >= 1",
                    open: false,
                  },
                ],
              },
            ],
          },
          {
            id: "considered_excluded",
            title: "Considered and excluded",
            body: "1 ruled out",
            folds: [
              {
                id: "ruled_out_by_category",
                title: "Ruled-out diagnoses",
                body: "QRS\n- Right bundle branch block — qrs_duration >= 120",
                open: false,
              },
            ],
          },
        ]}
      />,
    );
    expect(screen.queryByTestId("reasoning-report-fold-body-ruled_out_by_category")).not.toBeInTheDocument();
    expect(screen.queryByTestId("reasoning-report-fold-body-conclusion_STEMI")).not.toBeInTheDocument();
    fireEvent.click(within(screen.getByTestId("reasoning-report-fold-conclusion_STEMI")).getByText("Anterior ST elevation"));
    expect(screen.getByTestId("reasoning-report-fold-body-conclusion_STEMI")).toBeVisible();
    expect(screen.queryByTestId("reasoning-report-fold-body-conclusion_STEMI_trace")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("Source excerpt and rule trace"));
    expect(screen.getByTestId("reasoning-report-fold-body-conclusion_STEMI_trace")).toBeVisible();
  });

  it("shows widget open actions only when wiki targets exist", () => {
    const onReportLink = vi.fn();
    render(
      <ReasoningReportView
        onReportLink={onReportLink}
        sections={[
          {
            id: "findings",
            title: "Findings",
            body: "{{gauge feature=qrs_duration lead=V1}} {{impression diagnosis=STEMI}}",
            widgets: [
              {
                raw: "{{gauge feature=qrs_duration lead=V1}}",
                not_measured: false,
                block: { type: "gauge", feature: "qrs_duration", group: "V1", value: 80, threshold: 120 },
                wiki_targets: [{ type: "feature", id: "qrs_duration" }],
              },
              {
                raw: "{{impression diagnosis=STEMI}}",
                not_measured: false,
                block: { type: "impression", diagnosis: "STEMI" },
              },
            ],
          },
        ]}
      />,
    );
    expect(screen.getByTestId("widget-open-page-findings-0")).toBeInTheDocument();
    expect(screen.getByTestId("widget-open-signal-findings-0")).toBeInTheDocument();
    expect(screen.queryByTestId("widget-open-page-findings-1")).not.toBeInTheDocument();
    expect(screen.queryByTestId("widget-open-signal-findings-1")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("widget-open-page-findings-0"));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({ scheme: "feature", id: "qrs_duration" }));

    fireEvent.click(screen.getByTestId("widget-open-signal-findings-0"));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({ scheme: "ecg", query: { lead: "V1" } }));
  });

  it("numbers widgets after an inline diagnosis as findings-0 and findings-1", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "findings",
            title: "Findings",
            body: "[[x]] {{gauge feature=qrs_duration lead=V1}} {{gauge feature=pr_interval lead=II}}",
            widgets: [
              {
                raw: "{{gauge feature=qrs_duration lead=V1}}",
                not_measured: false,
                block: { type: "gauge", feature: "qrs_duration", group: "V1", value: 80, threshold: 120 },
                wiki_targets: [{ type: "feature", id: "qrs_duration" }],
              },
              {
                raw: "{{gauge feature=pr_interval lead=II}}",
                not_measured: false,
                block: { type: "gauge", feature: "pr_interval", group: "II", value: 160, threshold: 200 },
                wiki_targets: [{ type: "feature", id: "pr_interval" }],
              },
            ],
          },
        ]}
      />,
    );
    expect(screen.getByTestId("reasoning-diagnosis-ref-x")).toBeInTheDocument();
    expect(screen.getByTestId("widget-open-page-findings-0")).toBeInTheDocument();
    expect(screen.getByTestId("widget-open-page-findings-1")).toBeInTheDocument();
    expect(screen.queryByTestId("widget-open-page-findings-2")).not.toBeInTheDocument();
  });

  it("lists implausible measurement items under Measurements with units", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "measurements",
            title: "Measurements",
            body: "| Measurement | Lead | Value | Unit | n |",
            items: [
              {
                id: "QTc",
                label: "QTc",
                status: "implausible",
                display: "21",
                unit: "ms",
                value: 21,
                n: 3,
              },
              { id: "QRS", label: "QRS", status: "normal", display: "80", unit: "ms", value: 80, n: 3 },
            ],
          },
        ]}
      />,
    );
    const row = screen.getByTestId("reasoning-measurement-problem-QTc");
    expect(row).toHaveTextContent("QTc 21 ms (implausible)");
    expect(screen.getByTestId("reasoning-measurements-table")).toBeVisible();
  });

  it("renders diagnosis refs as clickable node links with humanized labels", () => {
    const onReportLink = vi.fn();
    render(
      <ReasoningReportView
        onReportLink={onReportLink}
        sections={[
          {
            id: "conclusion",
            title: "Conclusion",
            body: "[[Right_Bundle_Branch_Block]]",
            folds: [
              {
                id: "conclusion_Right_Bundle_Branch_Block",
                title: "Right bundle branch block",
                body: "[E1: rule fired on all]",
                open: false,
              },
            ],
          },
        ]}
        codeChecks={{ by_evidence_id: { E1: { ref_resolved: true } } }}
      />,
    );
    fireEvent.click(screen.getByTestId("reasoning-diagnosis-ref-Right_Bundle_Branch_Block"));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({ scheme: "node", id: "Right_Bundle_Branch_Block" }));
  });

  it("renders markdown headings in findings without collapsing into one paragraph", () => {
    render(
      <ReasoningReportView
        sections={[
          {
            id: "findings",
            title: "Findings",
            body: "### Rhythm\n\n- sinus rhythm\n\nPlain text.",
          },
        ]}
      />,
    );
    expect(screen.getByText("Rhythm")).toBeVisible();
    expect(screen.getByText("sinus rhythm")).toBeVisible();
  });

  it("renders a value widget, an evidence chip and a diagnosis link inside one fold", () => {
    render(
      <ReasoningReportView
        sections={[{
          id: "findings",
          title: "Findings",
          body: "",
          folds: [{
            id: "detail",
            title: "Detail",
            open: true,
            body: [
              "| A | B |",
              "| --- | --- |",
              "| {{value feature=qrs lead=V1}} | plain |",
              "",
              "See [E1] and [[stemi_node]] here.",
            ].join("\n"),
          }],
        }]}
        codeChecks={{ by_evidence_id: { E1: { ref_resolved: true } } }}
      />,
    );
    const body = screen.getByTestId("reasoning-report-fold-body-detail");
    const value = within(body).getByTestId("reasoning-report-value");
    expect(value.closest("td")).not.toBeNull();
    expect(value).toHaveAttribute("data-feature", "qrs");
    expect(within(body).getByTestId("reasoning-evidence-ref-E1")).toHaveTextContent("E1");
    const diagnosis = within(body).getByTestId("reasoning-diagnosis-ref-stemi_node");
    expect(diagnosis).toHaveAttribute("href", "node:stemi_node");
    const aux = new MouseEvent("auxclick", { bubbles: true, cancelable: true, button: 1 });
    diagnosis.dispatchEvent(aux);
    expect(aux.defaultPrevented).toBe(true);
  });

  it("does not link a StepLink whose scheme is outside the grammar", () => {
    const { container } = render(<StepLink scheme="javascript" id="alert(1)" label="bad" />);
    expect(container.querySelector("a[href]")).toBeNull();
    expect(container).toHaveTextContent("bad");
  });
});
