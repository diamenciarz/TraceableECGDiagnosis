import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("../src/services/api", () => ({
  fetchPatientAssignmentCache: vi.fn(),
  savePatientAssignmentCache: vi.fn(),
  evaluateSignal: vi.fn(),
  startReasoningRun: vi.fn(),
  runLiveSession: vi.fn(),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

import { ReportMarkdown } from "../src/components/ReportMarkdown";
import type { ReportBlock, RuleVisualization, SourcePayload } from "../src/types";
import type { QuoteSpan } from "../src/utils/quoteDisplay";

function conflictSpan(
  sectionId: string,
  text: string,
  sourceId: string,
  section: string,
): QuoteSpan & { section: string; source_version: string } {
  return {
    text,
    source_id: sourceId,
    source_version: "V1",
    section_id: sectionId,
    section,
    start: 0,
    end: text.length,
    span_kind: "verbatim",
  };
}

function sourcePayload(id: string, title: string): SourcePayload {
  return {
    id,
    title,
    heading_path: "",
    page_content: "",
    html: "",
    metadata: {},
  };
}

const IMPRESSION: ReportBlock[] = [
  {
    type: "text",
    markdown: `# Impression

Likely benign early repol., not [anterior STEMI](node:STEMI).
[V3 J-point](feature:ST_deviation_J_point_lead_V3?beats=2-8) is 1.8–2.2 mm in rca_occlusion.

See {STEMI} as a brace.
`,
  },
  {
    type: "fold",
    title: "Why anterior STEMI is off",
    id: "dx:STEMI",
    blocks: [
      { type: "figure", lead: "V3", beats: [2, 3, 4, 5, 6, 7, 8], overlays: "ST_deviation_J_point" },
      {
        type: "table",
        features: ["ST_deviation_J_point_lead_V2", "ST_deviation_J_point_lead_V3"],
        beats: [0, 1, 2, 3, 4, 5, 6, 7, 8],
      },
    ],
  },
];

const NESTED: ReportBlock[] = [
  {
    type: "fold",
    title: "outer",
    id: "dx:STEMI",
    blocks: [
      { type: "text", markdown: "intro" },
      {
        type: "fold",
        title: "inner",
        id: "dx:inner",
        blocks: [{ type: "text", markdown: "inner body" }],
      },
      { type: "text", markdown: "outer tail" },
    ],
  },
];

afterEach(() => {
  cleanup();
});

describe("ReportMarkdown", () => {
  it("renders impression labels instead of raw hrefs", () => {
    render(<ReportMarkdown blocks={IMPRESSION} />);
    expect(screen.getByRole("link", { name: "anterior STEMI" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "V3 J-point" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "anterior STEMI" })).toHaveAttribute("href", "node:STEMI");
    expect(screen.getByRole("link", { name: "V3 J-point" })).toHaveAttribute(
      "data-scheme",
      "feature",
    );
    expect(screen.queryByText("node:STEMI")).not.toBeInTheDocument();
    expect(screen.queryByText(/feature:ST_deviation_J_point_lead_V3/)).not.toBeInTheDocument();
  });

  it("does not italicize snake_case or underscore tokens", () => {
    const { container } = render(
      <ReportMarkdown blocks={[{ type: "text", markdown: "Keep rca_occlusion and _not_italic_ roman. **bold** is fine." }]} />,
    );
    expect(container.querySelector("em")).toBeNull();
    expect(container.querySelector("strong")).toHaveTextContent("bold");
    expect(screen.getByText(/rca_occlusion/)).toBeInTheDocument();
  });

  it("renders brace shorthand as a link", () => {
    render(<ReportMarkdown blocks={[{ type: "text", markdown: "See {STEMI} here." }]} />);
    const link = screen.getByRole("link", { name: "STEMI" });
    expect(link).toHaveAttribute("href", "node:STEMI");
    expect(link).toHaveAttribute("data-scheme", "node");
  });

  it("toggles nested folds", () => {
    render(<ReportMarkdown blocks={NESTED} />);
    expect(screen.queryByText("intro")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "outer" }));
    expect(screen.getByText("intro")).toBeInTheDocument();
    expect(screen.queryByText("inner body")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "inner" }));
    expect(screen.getByText("inner body")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "inner" }));
    expect(screen.queryByText("inner body")).not.toBeInTheDocument();
  });

  it("shift-clicks a fold to unfold descendants and Fold all / Unfold all work", () => {
    render(<ReportMarkdown blocks={NESTED} />);
    fireEvent.click(screen.getByTestId("report-markdown-unfold-all"));
    expect(screen.getByText("intro")).toBeInTheDocument();
    expect(screen.getByText("inner body")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Collapse outer" }), { shiftKey: true });
    expect(screen.queryByText("intro")).not.toBeInTheDocument();
    expect(screen.queryByText("inner body")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Expand outer" }), { shiftKey: true });
    expect(screen.getByText("intro")).toBeInTheDocument();
    expect(screen.getByText("inner body")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("report-markdown-fold-all"));
    expect(screen.queryByText("intro")).not.toBeInTheDocument();
    const report = screen.getByTestId("report-markdown");
    expect(report.firstElementChild?.querySelector("[data-testid='report-markdown-fold-all']")
      || report.firstElementChild).toBeTruthy();
    expect(report.firstElementChild?.getAttribute("class")).toContain("builder-fold-actions");
  });

  it("shows a beat-plot figure and a table stub", () => {
    render(<ReportMarkdown blocks={IMPRESSION} />);
    fireEvent.click(screen.getByRole("button", { name: "Why anterior STEMI is off" }));
    expect(screen.getByTestId("report-figure")).toHaveTextContent("lead V3");
    expect(screen.getByTestId("report-figure")).toHaveTextContent("beats 2-8");
    expect(screen.getByTestId("report-beat-plot-empty")).toBeInTheDocument();
    expect(screen.getByTestId("report-table")).toHaveTextContent("ST_deviation_J_point_lead_V3");
    expect(screen.getByTestId("report-table")).toHaveTextContent("beats 0-8");
  });

  it("stitches selected beats into an interactive figure when signal data is present", () => {
    const values = Array.from({ length: 12 }, (_, index) => index);
    render(
      <ReportMarkdown
        blocks={[{ type: "figure", lead: "II", beats: [0, 2] }]}
        signal={{
          signal_id: "signal-1",
          source_kind: "builtin",
          label: "Fixture",
          sampling_rate: 100,
          lead_order: ["II"],
          data: { II: values },
        }}
        heartbeatIntervals={[
          [0, 3],
          [3, 6],
          [6, 9],
          [9, 12],
        ]}
      />,
    );
    expect(screen.getByTestId("report-beat-plot")).toHaveAttribute("data-lead", "II");
    expect(screen.getByTestId("report-beat-plot-svg-II")).toBeInTheDocument();
    expect(screen.getByTestId("report-beat-wave-II")).toBeInTheDocument();
  });

  it("renders a quote excerpt card and opens Source Viewer", () => {
    const onOpenSource = vi.fn();
    render(
      <ReportMarkdown
        blocks={[{ type: "quote", source: "Book/V2/8", node: "STEMI" }]}
        graph={{
          meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
          nodes: [
            {
              id: "STEMI",
              label: "STEMI",
              type: "Diagnosis",
              sources: ["Book/V2/8"],
              attrs: {},
            },
          ],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
          node_history: [
            {
              event_id: "e1",
              op: "created",
              node: "STEMI",
              tool: "define_diagnosis_node",
              at: "",
              agent: "",
              thoughts: "",
              quotes: [{
                text: "Age-adjusted STE cutoffs rise after 40.",
                source_id: "Book",
                section_id: "Book/V2/8",
                start: 0,
                end: 42,
                span_kind: "verbatim",
              }],
              sources: ["Book/V2/8"],
              details: {},
            },
          ],
        }}
        onOpenSource={onOpenSource}
      />,
    );
    expect(screen.getByTestId("report-quote")).toHaveTextContent("Book/V2/8");
    expect(screen.getByText('"Age-adjusted STE cutoffs rise after 40."')).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Open in Source" }));
    expect(onOpenSource).toHaveBeenCalledWith("Book/V2/8");
  });

  it("shows Qualifier text on hover of a node link", () => {
    render(
      <ReportMarkdown
        blocks={[{ type: "text", markdown: "See [age cutoff](node:age_cutoff)." }]}
        graph={{
          meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
          nodes: [
            {
              id: "age_cutoff",
              label: "age_cutoff",
              type: "Qualifier",
              sources: [],
              attrs: { text: "STE cutoffs rise after age 40.", description: "not used" },
            },
          ],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
        }}
      />,
    );
    fireEvent.mouseEnter(screen.getByRole("link", { name: "age cutoff" }));
    expect(screen.getByTestId("report-link-tooltip-node-age_cutoff")).toHaveTextContent(
      "STE cutoffs rise after age 40.",
    );
  });

  it("fills table stubs from engine traces when provided", () => {
    const ruleViews: RuleVisualization[] = [
      {
        rule_name: "STEMI_rule",
        resulting_diagnoses: ["STEMI"],
        aggregated: [],
        per_hit: [],
        triggered_symptoms: [
          {
            node_name: "ST_deviation_J_point_lead_V3",
            source: "metric",
            formula: null,
            lead: "V3",
            metric_name: "ST_deviation_J_point",
            value: [0.3, 0.4, 1.8],
            indexes: { kind: "points", points: [10, 20, 30], ranges: [] },
            components: [],
          },
        ],
      },
    ];
    render(
      <ReportMarkdown
        blocks={[{ type: "table", features: ["ST_deviation_J_point_lead_V3"], beats: [0, 1, 2] }]}
        ruleViews={ruleViews}
      />,
    );
    expect(screen.getByTestId("report-table")).toHaveTextContent("1.80");
  });

  it("calls onReportLink and does not throw", () => {
    const onReportLink = vi.fn();
    render(<ReportMarkdown blocks={IMPRESSION} onReportLink={onReportLink} />);
    expect(() => fireEvent.click(screen.getByRole("link", { name: "anterior STEMI" }))).not.toThrow();
    expect(onReportLink).toHaveBeenCalledWith(
      expect.objectContaining({
        scheme: "node",
        id: "STEMI",
        href: "node:STEMI",
        label: "anterior STEMI",
      }),
    );
    fireEvent.click(screen.getByRole("link", { name: "V3 J-point" }));
    expect(onReportLink).toHaveBeenCalledWith(
      expect.objectContaining({
        scheme: "feature",
        id: "ST_deviation_J_point_lead_V3",
        query: { beats: "2-8" },
        label: "V3 J-point",
      }),
    );
  });

  it("renders an evidence card with clickable steps, a stored quote, and a sources-disagree note", () => {
    const onReportLink = vi.fn();
    const block: ReportBlock = {
      type: "evidence",
      diagnosis: "STEMI",
      rule: "stemi_rule",
      beats: [2],
      features: ["ST_deviation_J_point_lead_V3"],
      patient: ["age"],
    };
    expect(JSON.stringify(block)).not.toContain("sources disagree");
    expect(JSON.stringify(block)).not.toContain("no source quote");
    render(
      <ReportMarkdown
        blocks={[block]}
        onReportLink={onReportLink}
        signal={{
          signal_id: "signal-1",
          source_kind: "builtin",
          label: "Fixture",
          sampling_rate: 100,
          lead_order: ["V3"],
          data: { V3: [0, 1, 2] },
          labels: {
            diagnoses: [],
            regions: [],
            events: [],
            territories: [],
          },
        }}
        ruleViews={[
          {
            rule_name: "stemi_rule",
            formula: "ST_V3 >= 1",
            resulting_diagnoses: ["STEMI"],
            value: [false, false, true],
            beat_ids: [0, 1, 2],
            aggregated: [],
            per_hit: [],
            triggered_symptoms: [
              {
                node_name: "ST_deviation_J_point_lead_V3",
                source: "metric",
                formula: null,
                lead: "V3",
                metric_name: "ST_deviation_J_point",
                value: [0.2, 0.4, 1.8],
                beat_ids: [0, 1, 2],
                indexes: { kind: "points", points: [1, 2, 3], ranges: [] },
                components: [],
              },
            ],
          },
        ]}
        sources={{
          "Guideline/V1/1": sourcePayload("Guideline/V1/1", "ST elevation thresholds"),
        }}
        graph={{
          meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
          nodes: [
            {
              id: "STEMI",
              label: "STEMI",
              type: "Diagnosis",
              sources: ["Synthetic/V1/1"],
              attrs: {
                quote: {
                  text: "The stored cutoff sentence.",
                  section_id: "Synthetic/V1/1",
                  span_kind: "verbatim",
                },
              },
            },
          ],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
          node_history: [
            {
              event_id: "conflict-1",
              op: "source_conflict_resolved",
              node: "STEMI",
              tool: "",
              at: "",
              agent: "",
              thoughts: "The age-specific cutoff is the one stored on the node.",
              quotes: [
                conflictSpan(
                  "Guideline/V1/1",
                  "Men under 40 need 2.5 mm in V2 and V3.",
                  "Guideline",
                  "Thresholds",
                ),
                conflictSpan(
                  "Companion/V1/4",
                  "A single 1 mm cutoff fits every lead.",
                  "Companion",
                  "Notes",
                ),
              ],
              sources: ["Guideline/V1/1", "Companion/V1/4"],
              details: {
                outcome: {
                  kind: "one_kept",
                  criterion: "V2-V3 >= 2.5 mm for men under 40",
                  quote_index: 0,
                },
              },
            },
          ],
        }}
      />,
    );
    expect(screen.getByTestId("report-evidence")).toHaveTextContent("ST_V3 >= 1");
    expect(screen.getByTestId("report-evidence")).toHaveTextContent("1.80");
    expect(screen.getByTestId("report-evidence")).not.toHaveTextContent("43");
    expect(screen.getByText('"The stored cutoff sentence."')).toBeInTheDocument();
    const decision = screen.getByTestId("report-sources-disagree");
    expect(decision).toHaveTextContent("Sources disagreed");
    expect(screen.getByTestId("report-conflict-kept")).toHaveTextContent("Men under 40 need 2.5 mm in V2 and V3.");
    expect(screen.getByTestId("report-conflict-kept")).toHaveTextContent("ST elevation thresholds · Guideline");
    expect(screen.getByTestId("report-conflict-kept")).toHaveTextContent("Criterion: V2-V3 >= 2.5 mm for men under 40");
    expect(screen.getByTestId("report-conflict-not-kept")).toHaveTextContent("A single 1 mm cutoff fits every lead.");
    expect(screen.getByTestId("report-conflict-not-kept")).toHaveTextContent("Notes · Companion");
    expect(screen.getByTestId("report-conflict-reason")).toHaveTextContent(
      "The age-specific cutoff is the one stored on the node.",
    );
    fireEvent.click(screen.getByRole("link", { name: "STEMI" }));
    fireEvent.click(screen.getByRole("link", { name: "stemi rule" }));
    fireEvent.click(screen.getByRole("link", { name: "Beat 2" }));
    fireEvent.click(screen.getByRole("link", { name: "ST deviation J point lead V3" }));
    fireEvent.click(screen.getByRole("link", { name: "age" }));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({ scheme: "node", id: "STEMI" }));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({ scheme: "rule", id: "stemi_rule" }));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({ scheme: "beat", id: "2" }));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({ scheme: "feature", id: "ST_deviation_J_point_lead_V3" }));
    expect(onReportLink).toHaveBeenCalledWith(expect.objectContaining({ scheme: "patient", id: "age" }));
  });

  it("shows each kept quote's condition when several quotes were kept", () => {
    render(
      <ReportMarkdown
        blocks={[{ type: "evidence", diagnosis: "STEMI" }]}
        graph={{
          meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
          nodes: [],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
          node_history: [
            {
              event_id: "conflict-2",
              op: "source_conflict_resolved",
              node: "STEMI",
              tool: "",
              at: "",
              agent: "",
              thoughts: "Both cutoffs apply, to different groups.",
              quotes: [
                conflictSpan("Guide/V1/1", "Men under 40 need 2.5 mm.", "Guideline", "Thresholds"),
                conflictSpan("Guide/V1/2", "Women need 1.5 mm.", "Guideline", "Thresholds"),
                conflictSpan("Old/V1/3", "Use 1 mm in every lead.", "OldBook", "Notes"),
              ],
              sources: [],
              details: {
                outcome: {
                  kind: "several_kept",
                  kept: [
                    { criterion: "ST_V2 >= 1.5", conditions: "women", quote_index: 1 },
                    { criterion: "ST_V2 >= 1.5", conditions: "men under 40", quote_index: 0 },
                  ],
                },
              },
            },
          ],
        }}
      />,
    );
    const kept = screen.getAllByTestId("report-conflict-kept");
    expect(kept[0]).toHaveTextContent("Women need 1.5 mm.");
    expect(kept[0]).toHaveTextContent("ST_V2 >= 1.5 when women");
    expect(kept[1]).toHaveTextContent("Men under 40 need 2.5 mm.");
    expect(kept[1]).toHaveTextContent("ST_V2 >= 1.5 when men under 40");
    expect(screen.getByTestId("report-conflict-not-kept")).toHaveTextContent("Use 1 mm in every lead.");
    expect(screen.getByTestId("report-conflict-not-kept")).toHaveTextContent("Notes · OldBook");
    expect(screen.getByTestId("report-conflict-reason")).toHaveTextContent("Both cutoffs apply, to different groups.");
  });

  it("shows the builder reason and does not label quotes when the outcome is absent", () => {
    render(
      <ReportMarkdown
        blocks={[{ type: "evidence", diagnosis: "STEMI" }]}
        graph={{
          meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
          nodes: [],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
          node_history: [
            {
              event_id: "conflict-3",
              op: "source_conflict_resolved",
              node: "STEMI",
              tool: "",
              at: "",
              agent: "",
              thoughts: "Kept the first criterion.",
              quotes: [conflictSpan("Pkg/V1/1", "Alpha threshold is 1 mm.", "Guideline", "Thresholds")],
              sources: [],
              details: { entry_id: "h1" },
            },
          ],
        }}
      />,
    );
    expect(screen.getByTestId("report-sources-disagree")).toHaveTextContent("Sources disagreed");
    expect(screen.getByTestId("report-conflict-reason")).toHaveTextContent("Kept the first criterion.");
    expect(screen.getByTestId("report-conflict-recorded")).toHaveTextContent("Alpha threshold is 1 mm.");
    expect(screen.getByTestId("report-conflict-recorded")).toHaveTextContent("Thresholds · Guideline");
    expect(screen.queryByText("Kept")).not.toBeInTheDocument();
    expect(screen.queryByText("Not kept")).not.toBeInTheDocument();
  });

  it("renders an evidence card without a no-quote marker", () => {
    render(<ReportMarkdown blocks={[{ type: "evidence", diagnosis: "STEMI" }]} />);
    expect(screen.getByTestId("report-evidence")).toBeInTheDocument();
    expect(screen.queryByTestId("report-no-quote")).not.toBeInTheDocument();
    expect(screen.queryByText("no source quote in KB")).not.toBeInTheDocument();
    expect(screen.queryByTestId("report-sources-disagree")).not.toBeInTheDocument();
  });

  it("renders feature-trend events and changed-since-last-run from the report payload", () => {
    render(
      <ReportMarkdown
        ruleViews={[
          {
            rule_name: "stemi_rule",
            formula: "ST_deviation_J_point_lead_V2 >= 0.2",
            resulting_diagnoses: ["STEMI"],
            aggregated: [],
            per_hit: [],
            triggered_symptoms: [
              {
                node_name: "ST_deviation_J_point_lead_V2",
                source: "metric",
                formula: null,
                lead: "V2",
                metric_name: "ST_deviation_J_point",
                value: [0.1, 0.4, 0.15],
                beat_ids: [0, 1, 2],
                indexes: { kind: "points", points: [], ranges: [] },
                components: [],
              },
            ],
          },
        ]}
        blocks={[
          {
            type: "trend",
            feature: "ST_deviation_J_point_lead_V2",
            range: "0-2",
            events: [{ at: "1", label: "prior-run" }],
          },
          {
            type: "changed",
            items: [
              { scheme: "node", id: "STEMI", change: "enabled" },
              { scheme: "patient", id: "age", change: "43->44" },
            ],
          },
        ]}
      />,
    );
    const trend = screen.getByTestId("report-trend");
    expect(trend).toHaveAttribute("data-series-source", "window");
    expect(trend).toHaveTextContent("0.40");
    expect(screen.getByTestId("report-trend-event")).toHaveTextContent("prior-run");
    const changed = screen.getByTestId("report-changed");
    expect(changed).toHaveTextContent("STEMI");
    expect(changed).toHaveTextContent("enabled");
    expect(changed).toHaveTextContent("43->44");
  });

  it("renders the remaining report widgets from typed blocks", () => {
    const onOpenSource = vi.fn();
    render(
      <ReportMarkdown
        blocks={[
          { type: "impression", diagnosis: "STEMI", text: "Anterior injury pattern." },
          { type: "strip", lead: "V2", beats: [0], markers: ["j"] },
          {
            type: "leads",
            groups: [
              { name: "anterior", leads: ["V1", "V2", "V3"] },
              { name: "inferior", leads: ["II", "III", "aVF"] },
            ],
            met: ["anterior"],
          },
          {
            type: "gauge",
            feature: "ST_deviation_J_point_lead_V2",
            rule: "stemi_rule",
            unit: "mm",
          },
          { type: "confidence", node: "STEMI", source: null },
        ]}
        onOpenSource={onOpenSource}
        ruleViews={[
          {
            rule_name: "stemi_rule",
            formula: "ST_deviation_J_point_lead_V2 >= 0.2",
            resulting_diagnoses: ["STEMI"],
            aggregated: [],
            per_hit: [],
            triggered_symptoms: [
              {
                node_name: "ST_deviation_J_point_lead_V2",
                source: "metric",
                formula: null,
                lead: "V2",
                metric_name: "ST_deviation_J_point",
                value: [0.1, 0.18],
                beat_ids: [0, 1],
                indexes: { kind: "points", points: [], ranges: [] },
                components: [],
              },
            ],
          },
        ]}
        graph={{
          meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
          nodes: [
            {
              id: "STEMI",
              label: "STEMI",
              type: "Diagnosis",
              sources: ["Synthetic/V1/1"],
              attrs: {
                quote: {
                  text: "This pattern is highly probable.",
                  section_id: "Synthetic/V1/1",
                  span_kind: "verbatim",
                },
              },
            },
          ],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
        }}
      />,
    );
    expect(screen.getByTestId("report-impression")).toHaveTextContent("Anterior injury pattern.");
    expect(screen.getByTestId("report-strip")).toHaveTextContent("J-point markers");
    expect(screen.getByTestId("report-leads").querySelector('[data-met="true"]')).toHaveTextContent("anterior");
    expect(screen.getByTestId("report-leads").querySelector('[data-met="false"]')).toHaveTextContent("inferior");
    const gauge = screen.getByTestId("report-gauge");
    expect(gauge.querySelector("input")).toBeNull();
    expect(gauge).toHaveTextContent("0.18");
    expect(gauge).toHaveTextContent("0.20");
    expect(gauge).toHaveTextContent("cut-point");
    expect(screen.getByTestId("report-confidence")).toHaveTextContent("Source certainty");
    expect(screen.queryByRole("button", { name: "Open in Source" })).toBeNull();
  });

  it("renders confidence with a citation only when source is set", () => {
    const onOpenSource = vi.fn();
    render(
      <ReportMarkdown
        blocks={[
          {
            type: "confidence",
            node: "STEMI",
            source: "Synthetic/V1/1",
          },
        ]}
        onOpenSource={onOpenSource}
        graph={{
          meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
          nodes: [
            {
              id: "STEMI",
              label: "STEMI",
              type: "Diagnosis",
              sources: ["Synthetic/V1/1"],
              attrs: {
                quote: {
                  text: "Synthetic certainty excerpt for tests.",
                  section_id: "Synthetic/V1/1",
                  span_kind: "verbatim",
                },
              },
            },
          ],
          edges: [],
          source_to_nodes: {},
          source_to_edges: {},
        }}
      />,
    );
    const widget = screen.getByTestId("report-confidence");
    expect(widget).toHaveTextContent("Synthetic certainty excerpt for tests.");
    fireEvent.click(within(widget).getByRole("button", { name: "Open in Source" }));
    expect(onOpenSource).toHaveBeenCalledWith("Synthetic/V1/1");
  });

  it("renders a missing block with one input per field and Apply and re-run", () => {
    render(
      <ReportMarkdown
        blocks={[{
          type: "missing",
          entries: [
            {
              fields: [
                { id: "chest_pain", label: "Chest pain", datatype: "bool", subject_key: "chest_pain" },
                { id: "troponin", label: "Troponin", datatype: "number", unit: "ng/mL", subject_key: "troponin" },
              ],
            },
          ],
        }]}
        graphPath="g.graphml"
        patientId="ward"
        signalId="uploaded:ward/ecg1"
      />,
    );
    const widget = screen.getByTestId("missing-patient-info");
    expect(widget).toHaveTextContent("Missing patient information");
    expect(widget).toHaveTextContent("Together");
    expect(screen.getAllByTestId("missing-patient-entry")).toHaveLength(1);
    expect(screen.getByLabelText("Chest pain").tagName).toBe("SELECT");
    expect(screen.getByLabelText("Troponin")).toHaveAttribute("type", "number");
    expect(screen.getByText("ng/mL")).toBeInTheDocument();
    const apply = screen.getByRole("button", { name: "Apply and re-run" });
    expect(apply).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Troponin"), { target: { value: "0.2" } });
    expect(apply).toBeEnabled();
  });

  it("drops unsafe hrefs, keeps one parenthesis level, and blocks a middle-click on a grammar link", () => {
    const { container } = render(
      <ReportMarkdown
        blocks={[{
          type: "text",
          markdown: [
            "{rule:x}",
            "[x](javascript:alert(1))",
            "[x](JaVaScRiPt%3Aalert(1))",
            "{javascript:alert(1)}",
            "[x](data:text/html,hello)",
            "[x](//evil.example)",
            "[ok](https://example.com)",
            "[age](rule:a(b))",
          ].join("\n\n"),
        }]}
      />,
    );
    expect([...container.querySelectorAll("a[href]")].map((node) => node.getAttribute("href"))).toEqual([
      "rule:x",
      "https://example.com",
      "rule:a(b)",
    ]);
    const rule = screen.getByRole("link", { name: "rule:x" });
    const aux = new MouseEvent("auxclick", { bubbles: true, cancelable: true, button: 1 });
    rule.dispatchEvent(aux);
    expect(aux.defaultPrevented).toBe(true);
    const https = screen.getByRole("link", { name: "ok" });
    const httpsAux = new MouseEvent("auxclick", { bubbles: true, cancelable: true, button: 1 });
    https.dispatchEvent(httpsAux);
    expect(httpsAux.defaultPrevented).toBe(false);
  });

  it("blocks a middle-click when the grammar scheme is not lowercase", () => {
    render(<ReportMarkdown blocks={[{ type: "text", markdown: "[x](Rule:a)" }]} />);
    const link = screen.getByRole("link", { name: "x" });
    expect(link).toHaveAttribute("href", "Rule:a");
    const aux = new MouseEvent("auxclick", { bubbles: true, cancelable: true, button: 1 });
    link.dispatchEvent(aux);
    expect(aux.defaultPrevented).toBe(true);
  });
});
