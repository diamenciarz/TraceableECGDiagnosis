import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { WikiPage, scrollWikiBlockIntoPanel } from "../src/components/wiki/WikiPage";
import type { WikiChangeItem, WikiPagePayload } from "../src/services/api";

const page: WikiPagePayload = {
  type: "diagnosis",
  id: "STEMI",
  title: "STEMI",
  blocks: [
    {
      id: "STEMI",
      kind: "facts",
      items: [
        { key: "type", value: "Diagnosis" },
        { key: "formula", value: "st_elevation" },
      ],
    },
    {
      id: "STEMI",
      kind: "links",
      relation: "subtype_of",
      items: [
        { type: "diagnosis", id: "MI", label: "Myocardial infarction", direction: "parent" },
        { type: "diagnosis", id: "Anterior_STEMI", label: "Anterior STEMI", direction: "child" },
      ],
    },
    {
      id: "age",
      kind: "value",
      value: 72,
      unit: "years",
    },
    {
      id: "Wide_QRS_Rule",
      kind: "rule_result",
      status: "fired",
      scope: "beat",
      output_runs: "beats 0-2 true",
      formula: "qrs_duration >= 120",
    },
    {
      id: "referral_note",
      kind: "document_span",
      text: "Check QT interval.",
      highlights: [],
    },
    {
      id: "signal",
      kind: "widget",
      widget: "signal",
    },
    {
      id: "system_limits",
      kind: "text",
      text: "Code-built section.",
    },
  ],
};

describe("WikiPage", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders each block kind with data-block-id", () => {
    render(<WikiPage pageType="diagnosis" nodeId="STEMI" page={page} />);
    expect(screen.getByTestId("wiki-page")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-block-facts")).toHaveAttribute("data-block-id", "STEMI");
    expect(screen.getByText("type")).toBeInTheDocument();
    expect(screen.getByText("Diagnosis")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-block-links")).toHaveAttribute("data-block-id", "STEMI");
    expect(screen.getByTestId("subtype-links")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-block-value")).toHaveAttribute("data-block-id", "age");
    expect(screen.getByText("72")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-block-rule_result")).toHaveAttribute("data-block-id", "Wide_QRS_Rule");
    expect(screen.getByText("fired")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-block-document_span")).toHaveAttribute("data-block-id", "referral_note");
    expect(screen.getByTestId("wiki-block-widget")).toHaveAttribute("data-block-id", "signal");
    expect(screen.getByTestId("wiki-widget-signal")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-block-text")).toHaveAttribute("data-block-id", "system_limits");
    expect(screen.getByText("Code-built section.")).toBeInTheDocument();
  });

  it("formats feature lead stats instead of raw JSON", () => {
    render(
      <WikiPage
        pageType="feature"
        nodeId="qrs_duration_lead_V1"
        page={{
          type: "feature",
          id: "qrs_duration_lead_V1",
          title: "qrs duration V1",
          blocks: [
            {
              id: "qrs_duration_lead_V1",
              kind: "value",
              value: { min: 70, max: 90, mean: 75, median: 80, n: 4, unit: "ms", lead: "V1" },
              unit: "ms",
            },
          ],
        }}
      />,
    );
    expect(screen.getByText("median 80 ms (70–90 ms, n 4 beats)")).toBeInTheDocument();
  });

  it("renders table, trend, med timeline and quotes blocks", () => {
    const contextPage: WikiPagePayload = {
      type: "patient_context",
      id: "labs",
      title: "Potassium history",
      blocks: [
        {
          id: "potassium_table",
          kind: "table",
          metric: "potassium",
          columns: ["date", "value", "unit"],
          rows: [{ date: "2019-06-15", value: 3.8, unit: "mmol/L", record_id: "lab:0" }],
        },
        {
          id: "potassium_trend",
          kind: "trend",
          metric: "potassium",
          range: "2019-06-15 to 2020-01-02",
          points: [
            { ordinal: 0, value: 3.8, at: "2019-06-15" },
            { ordinal: 1, value: 4.1, at: "2020-01-02" },
          ],
        },
        {
          id: "meds",
          kind: "med_timeline",
          items: [
            {
              record_id: "med:0",
              drug: "demo-drug",
              dose: "5 mg",
              start: "2019-01-02",
              stop: "2019-02-20",
            },
          ],
        },
        {
          id: "quotes",
          kind: "quotes",
          items: [{ record_id: "lab:0", quote: "Serum potassium 3.8 mmol/L on 2019-06-15." }],
        },
      ],
    };
    render(<WikiPage pageType="patient_context" nodeId="labs" page={contextPage} />);
    expect(screen.getByTestId("wiki-block-table")).toBeInTheDocument();
    expect(within(screen.getByTestId("wiki-context-table")).getByText("2019-06-15")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-context-table")).toHaveTextContent("3.8");
    expect(screen.getByTestId("wiki-block-trend")).toBeInTheDocument();
    expect(screen.getByTestId("report-trend")).toBeInTheDocument();
    expect(within(screen.getByTestId("report-trend")).getByText(/2019-06-15 to 2020-01-02/)).toBeInTheDocument();
    expect(screen.getByTestId("wiki-block-med_timeline")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-med-timeline")).toHaveTextContent("demo-drug");
    expect(screen.getByTestId("wiki-block-quotes")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-context-quotes")).toHaveTextContent("Serum potassium 3.8 mmol/L on 2019-06-15.");
  });

  it("opens subtype targets from extracted DetailsPanel links", () => {
    const onOpenTarget = vi.fn();
    render(<WikiPage pageType="diagnosis" nodeId="STEMI" page={page} onOpenTarget={onOpenTarget} />);
    fireEvent.click(screen.getByRole("button", { name: "Myocardial infarction" }));
    expect(onOpenTarget).toHaveBeenCalledWith({
      type: "diagnosis",
      id: "MI",
      label: "Myocardial infarction",
    });
  });

  it("renders from_case diagnosis blocks without a reveal step", () => {
    const gated: WikiPagePayload = {
      type: "diagnosis",
      id: "STEMI",
      title: "STEMI",
      blocks: [
        {
          id: "STEMI",
          kind: "facts",
          items: [{ key: "type", value: "Diagnosis" }],
        },
        {
          id: "STEMI",
          kind: "facts",
          from_case: true,
          items: [{ key: "math_status", value: "present" }],
        },
      ],
    };
    render(<WikiPage pageType="diagnosis" nodeId="STEMI" page={gated} />);
    expect(screen.getByText("Diagnosis")).toBeInTheDocument();
    expect(screen.getByText("present")).toBeInTheDocument();
    expect(screen.queryByTestId("wiki-show-verdict-button")).not.toBeInTheDocument();
  });

  it("highlights cached patient-context metrics from the current candidates", () => {
    const cached: WikiPagePayload = {
      type: "patient_context",
      id: "labs",
      title: "Labs",
      blocks: [
        {
          id: "metric_a",
          kind: "table",
          metric: "metric_a",
          columns: ["date", "value"],
          rows: [{ date: "2020-01-01", value: 1, record_id: "lab:0" }],
        },
        {
          id: "metric_b",
          kind: "table",
          metric: "metric_b",
          columns: ["date", "value"],
          rows: [{ date: "2020-01-01", value: 2, record_id: "lab:1" }],
        },
      ],
    };
    expect(cached.blocks.every((block) => block.highlights == null)).toBe(true);
    const { rerender } = render(
      <WikiPage pageType="patient_context" nodeId="labs" page={cached} highlightMetrics={["metric_a"]} />,
    );
    const firstPass = screen.getAllByTestId("wiki-block-table");
    expect(firstPass[0]).toHaveAttribute("data-highlighted", "true");
    expect(firstPass[1]).not.toHaveAttribute("data-highlighted");
    rerender(
      <WikiPage pageType="patient_context" nodeId="labs" page={cached} highlightMetrics={["metric_b"]} />,
    );
    const secondPass = screen.getAllByTestId("wiki-block-table");
    expect(secondPass[0]).not.toHaveAttribute("data-highlighted");
    expect(secondPass[1]).toHaveAttribute("data-highlighted", "true");
  });

  it("underlines document_span highlights from the page target", () => {
    const highlighted: WikiPagePayload = {
      type: "document",
      id: "referral_note",
      title: "referral_note",
      blocks: [
        {
          id: "referral_note",
          kind: "document_span",
          text: "Check QT interval.",
          highlights: [],
        },
      ],
    };
    render(
      <WikiPage
        pageType="document"
        nodeId="referral_note"
        page={highlighted}
        wikiTarget={{ type: "document", id: "referral_note", highlights: [{ start: 6, end: 8 }] }}
      />,
    );
    const mark = screen.getByTestId("wiki-document-highlight");
    expect(mark.textContent).toBe("QT");
  });

  it("groups change rows by kind, filters them, and opens target and signal links", () => {
    const onOpenTarget = vi.fn();
    const items: WikiChangeItem[] = [
      {
        id: "e1",
        kind: "rule",
        target: "STEMI_rule",
        old: false,
        new: true,
        reason: "Rule output rechecked.",
        wiki: { type: "rule", id: "STEMI_rule" },
        affected: ["STEMI_rule"],
      },
      {
        id: "e2",
        kind: "fiducial",
        target: "R_offsets",
        old: 440,
        new: 470,
        reason: "J point is later.",
        wiki: { type: "feature", id: "qrs_duration_lead_V1" },
        signal: { type: "signal", id: "signal", lead: "V1", beat: 0 },
        affected: ["STEMI_rule"],
      },
    ];
    const changesPage: WikiPagePayload = {
      type: "section",
      id: "changes_during_review",
      title: "Changes made during review",
      blocks: [{ id: "changes_during_review", kind: "changes", items }],
    };
    render(
      <WikiPage
        pageType="section"
        nodeId="changes_during_review"
        page={changesPage}
        onOpenTarget={onOpenTarget}
      />,
    );
    expect(screen.getByTestId("wiki-changes-group-rule")).toBeInTheDocument();
    expect(screen.getByTestId("wiki-changes-group-fiducial")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("wiki-change-kind-filter-fiducial"));
    expect(screen.queryByTestId("wiki-changes-group-rule")).not.toBeInTheDocument();
    expect(screen.getByTestId("wiki-change-row-e2")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("wiki-change-kind-filter-all"));
    fireEvent.click(screen.getByTestId("wiki-change-target-e1"));
    expect(onOpenTarget).toHaveBeenCalledWith({ type: "rule", id: "STEMI_rule" });
    fireEvent.click(screen.getByTestId("wiki-change-signal-e2"));
    expect(onOpenTarget).toHaveBeenCalledWith({
      type: "signal",
      id: "signal",
      label: "Signal",
      lead: "V1",
      beat: 0,
    });
  });

  it("shows the empty message when there are no change rows", () => {
    render(
      <WikiPage
        pageType="section"
        nodeId="changes_during_review"
        page={{
          type: "section",
          id: "changes_during_review",
          title: "Changes made during review",
          blocks: [{ id: "changes_during_review", kind: "changes", items: [] }],
        }}
      />,
    );
    expect(screen.getByTestId("wiki-change-empty")).toHaveTextContent("Nothing has been changed yet.");
  });

  it("scrolls within the dock panel shell without using scrollIntoView", () => {
    const scrollIntoView = vi.fn();
    const panel = document.createElement("div");
    panel.className = "wiki-dock-panel-shell";
    Object.defineProperty(panel, "scrollTop", { writable: true, value: 0 });
    panel.getBoundingClientRect = () => ({
      x: 0,
      y: 0,
      top: 0,
      left: 0,
      right: 400,
      bottom: 400,
      width: 400,
      height: 400,
      toJSON: () => ({}),
    });
    const page = document.createElement("article");
    page.dataset.testid = "wiki-page";
    page.dataset.pageId = "STEMI";
    const block = document.createElement("section");
    block.dataset.blockId = "below";
    block.getBoundingClientRect = () => ({
      x: 0,
      y: 200,
      top: 200,
      left: 0,
      right: 400,
      bottom: 240,
      width: 400,
      height: 40,
      toJSON: () => ({}),
    });
    block.scrollIntoView = scrollIntoView;
    page.appendChild(block);
    panel.appendChild(page);
    document.body.appendChild(panel);

    scrollWikiBlockIntoPanel(block);
    expect(scrollIntoView).not.toHaveBeenCalled();
    expect(panel.scrollTop).toBe(200);
    panel.remove();
  });
});
