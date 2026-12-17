import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { OrderedDiagnosisPanel } from "../src/components/signal/OrderedDiagnosisPanel";
import type { RuleVisualization } from "../src/types";

const ruleViews: RuleVisualization[] = [
  {
    rule_name: "STEMI_rule",
    formula: "ST_deviation_J_point_lead_V2_above_0",
    resulting_diagnoses: ["STEMI"],
    aggregated: [],
    per_hit: [],
    triggered_symptoms: [
      {
        node_name: "ST_deviation_J_point_lead_V2_above_0",
        source: "formula",
        formula: "(STE_J_lead_V2 + ST_deviation_J_point_lead_V3 + 1) > 0",
        lead: "derived",
        metric_name: null,
        value: [true, true, true],
        indexes: {
          kind: "ranges",
          points: [],
          ranges: [[10, 20], [30, 40], [50, 60]],
        },
        components: [
          {
            node_name: "ST_deviation_J_point_lead_V2",
            source: "metric",
            formula: null,
            lead: "V2",
            metric_name: "ST_deviation_J_point",
            value: [-0.01, 0.02, 0.03],
            indexes: {
              kind: "points",
              points: [10, 30, 50],
              ranges: [],
            },
            components: [],
          },
        ],
      },
    ],
  },
];

function unfoldAll() {
  fireEvent.click(screen.getByTestId("signal-diagnosis-unfold-all"));
}

function renderPanel(
  overrides: Partial<Parameters<typeof OrderedDiagnosisPanel>[0]> = {},
) {
  const props = {
    ruleViews,
    selectedRuleName: "STEMI_rule",
    onSelectedRuleNameChange: vi.fn(),
    pinnedCardSelection: null,
    onTraceNodeHover: vi.fn(),
    onTraceNodeHoverEnd: vi.fn(),
    onTraceIndexesHover: vi.fn(),
    onTraceIndexesHoverEnd: vi.fn(),
    onTraceNodePin: vi.fn(),
    onRuleNameClick: vi.fn(),
    onChildrenSearch: vi.fn(),
    onClearPinnedTrace: vi.fn(),
    ...overrides,
  };

  return { ...render(<OrderedDiagnosisPanel {...props} />), props };
}

describe("OrderedDiagnosisPanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("shows a loading bar instead of the empty diagnosis message", () => {
    renderPanel({ ruleViews: [], selectedRuleName: "", loading: true });

    expect(screen.getByTestId("rule-nodes-loading")).toBeInTheDocument();
    expect(screen.getByText("Loading rule nodes")).toBeInTheDocument();
    expect(screen.queryByText("No diagnoses with rules for this signal.")).not.toBeInTheDocument();
  });

  it("hides graph diagnosis names that have no rules", () => {
    renderPanel({ ruleViews: [], selectedRuleName: "" });
    expect(screen.queryByText("RCA_occlusion")).not.toBeInTheDocument();
    expect(screen.getByText("No diagnoses with rules for this signal.")).toBeInTheDocument();
  });

  it("starts with diagnosis cards folded", () => {
    renderPanel();

    expect(screen.getByText("STEMI")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Expand diagnosis" })).toHaveAttribute("aria-expanded", "false");
  });

  it("shows graph Name on diagnosis and rule cards instead of the snake_case label", () => {
    renderPanel({
      graph: {
        meta: { path: "g.graphml", node_count: 2, edge_count: 1 },
        nodes: [
          { id: "STEMI", label: "Anterior STEMI", type: "Diagnosis", sources: [], attrs: {} },
          {
            id: "STEMI_rule",
            label: "Rule V2-V3 ST-Elevation Ischemia",
            type: "Rule",
            sources: [],
            attrs: {},
          },
        ],
        edges: [{ id: "e1", from: "STEMI_rule", to: "STEMI", sources: [], attrs: {} }],
        source_to_nodes: {},
        source_to_edges: {},
      },
    });

    const diagnosis = screen.getByTestId("signal-diagnosis-card-STEMI");
    expect(within(diagnosis).getByRole("button", { name: "Anterior STEMI" })).toBeInTheDocument();
    expect(within(diagnosis).queryByText("STEMI")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("signal-diagnosis-unfold-all"));
    const ruleCard = screen.getByTestId("signal-rule-card-STEMI_rule");
    expect(ruleCard).toHaveTextContent("Rule V2-V3 ST-Elevation Ischemia");
    expect(within(ruleCard).queryByText("STEMI_rule")).not.toBeInTheDocument();
  });

  it("does not unfold a diagnosis or rule when the card is clicked", () => {
    const { rerender, props } = renderPanel();

    fireEvent.click(within(screen.getByTestId("signal-diagnosis-card-STEMI")).getByRole("button", { name: "STEMI" }));
    expect(props.onRuleNameClick).toHaveBeenCalledWith("STEMI");
    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();

    rerender(
      <OrderedDiagnosisPanel
        {...props}
        pinnedCardSelection={{ kind: "diagnosis", diagnosisName: "STEMI" }}
      />,
    );
    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Expand diagnosis" }));
    expect(screen.getByTestId("signal-rule-card-STEMI_rule")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("signal-rule-card-STEMI_rule"));
    expect(props.onRuleNameClick).toHaveBeenCalledWith("STEMI_rule", "STEMI");
    expect(screen.queryByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).not.toBeInTheDocument();

    rerender(
      <OrderedDiagnosisPanel
        {...props}
        pinnedCardSelection={{ kind: "rule", ruleName: "STEMI_rule", diagnosisName: "STEMI" }}
      />,
    );
    expect(screen.queryByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Expand STEMI_rule" }));
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).toBeInTheDocument();
  });

  it("renders diagnosis traces and drives hover/pin/clear callbacks", () => {
    const { props } = renderPanel();
    unfoldAll();

    expect(screen.getByRole("heading", { name: "Ordered Diagnosis" })).toBeInTheDocument();
    expect(screen.getByText("STEMI")).toBeInTheDocument();
    expect(screen.getByText("STEMI_rule")).toBeInTheDocument();
    expect(screen.getByTestId("signal-rule-card-STEMI_rule")).toHaveTextContent("formula: ST_deviation_J_point_lead_V2_above_0");
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).toHaveTextContent("lead: V2");
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).toHaveTextContent("indexes: [10, 30, 50]");
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2")).toHaveTextContent("indexes: [10, 30, 50]");

    const valueLists = screen.getAllByLabelText("Trace value list");
    expect(valueLists[0]).toHaveTextContent("[True, True, True]");
    expect(valueLists[1]).toHaveTextContent("[-0.010, 0.020, 0.030]");
    const formulaValues = screen.getByTestId("signal-trace-values-ST_deviation_J_point_lead_V2_above_0");
    expect(formulaValues.querySelector(".signal-trace-chip-boolean-summary")).toHaveTextContent("3/3 True");
    expect(formulaValues.querySelector(".signal-trace-chip-value-list")).toHaveTextContent("value: [True, True, True]");

    const traceNodeButton = screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0");
    fireEvent.mouseEnter(traceNodeButton);
    expect(props.onTraceNodeHover).toHaveBeenCalledTimes(1);
    expect(vi.mocked(props.onTraceNodeHover).mock.calls[0]?.[0].node.node_name).toBe("ST_deviation_J_point_lead_V2_above_0");

    fireEvent.click(traceNodeButton);
    expect(props.onTraceNodePin).toHaveBeenCalledTimes(1);
    expect(props.onSelectedRuleNameChange).toHaveBeenCalledWith("STEMI_rule");
  });

  it("hovers and clicks diagnosis names", () => {
    const onDiagnosisHover = vi.fn();
    const onDiagnosisNameClick = vi.fn();
    renderPanel({ onDiagnosisHover, onDiagnosisNameClick });

    const card = screen.getByTestId("signal-diagnosis-card-STEMI");
    const title = within(card).getByRole("button", { name: "STEMI" });
    fireEvent.mouseEnter(title);
    expect(onDiagnosisHover).toHaveBeenCalledWith("STEMI");

    fireEvent.click(title);
    expect(onDiagnosisNameClick).toHaveBeenCalledWith("STEMI");
  });

  it("does not treat leaving a child card to the left as hovering the parent", () => {
    const onDiagnosisHover = vi.fn();
    const onRuleHover = vi.fn();
    const onTraceNodeHoverEnd = vi.fn();
    renderPanel({ onDiagnosisHover, onRuleHover, onTraceNodeHoverEnd });
    unfoldAll();

    const card = screen.getByTestId("signal-diagnosis-card-STEMI");
    const trace = screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0");

    fireEvent.mouseLeave(trace, { relatedTarget: card });
    expect(onTraceNodeHoverEnd).toHaveBeenCalledTimes(1);
    expect(onDiagnosisHover).not.toHaveBeenCalled();
    expect(onRuleHover).not.toHaveBeenCalled();
  });

  it("searches children on middle-click, not double-click", () => {
    const onChildrenSearch = vi.fn();
    renderPanel({ onChildrenSearch });
    unfoldAll();

    const diagnosis = within(screen.getByTestId("signal-diagnosis-card-STEMI")).getByRole("button", { name: "STEMI" });
    const rule = screen.getByTestId("signal-rule-card-STEMI_rule");
    const trace = screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0");

    fireEvent.doubleClick(diagnosis);
    fireEvent.doubleClick(rule);
    fireEvent.doubleClick(trace);
    expect(onChildrenSearch).not.toHaveBeenCalled();

    fireEvent.mouseDown(diagnosis, { button: 1 });
    fireEvent.mouseDown(rule, { button: 1 });
    fireEvent.mouseDown(trace, { button: 1 });
    expect(onChildrenSearch.mock.calls.map((call) => call[0])).toEqual([
      "STEMI",
      "STEMI_rule",
      "ST_deviation_J_point_lead_V2_above_0",
    ]);
  });

  it("keeps inactive rules visible, last among siblings, and labelled", () => {
    const inactiveRule: RuleVisualization = {
      rule_name: "Quiet_rule",
      satisfied: false,
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "r_amp_ii",
          source: "metric",
          formula: null,
          lead: "II",
          metric_name: "r_amplitude",
          value: [0.12],
          indexes: { kind: "points", points: [8], ranges: [] },
          components: [],
        },
      ],
    };

    renderPanel({
      ruleViews: [inactiveRule, ...ruleViews],
      selectedRuleName: "STEMI_rule",
    });
    unfoldAll();

    const cards = screen.getAllByTestId(/signal-rule-card-/);
    expect(cards.map((card) => card.getAttribute("data-testid"))).toEqual([
      "signal-rule-card-STEMI_rule",
      "signal-rule-card-Quiet_rule",
    ]);
    expect(screen.getByTestId("signal-rule-card-Quiet_rule")).toHaveAttribute("data-rule-active", "false");
    expect(screen.getByTestId("signal-rule-card-Quiet_rule")).toHaveTextContent("(inactive)");
    expect(screen.getByTestId("signal-rule-card-STEMI_rule")).toHaveAttribute("data-rule-active", "true");
    expect(screen.getByTestId("signal-rule-card-STEMI_rule")).not.toHaveTextContent("(inactive)");
    expect(screen.getByTestId("signal-trace-node-r_amp_ii")).toHaveTextContent("0.120");
  });

  it("greys out diagnoses that have no active rules and lists them last", () => {
    const inactiveOnly: RuleVisualization = {
      rule_name: "Quiet_rule",
      satisfied: false,
      resulting_diagnoses: ["NSTEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [],
    };

    renderPanel({
      ruleViews: [inactiveOnly, ...ruleViews],
      selectedRuleName: "STEMI_rule",
    });

    const cards = screen.getAllByTestId(/signal-diagnosis-card-/);
    expect(cards.map((card) => card.getAttribute("data-testid"))).toEqual([
      "signal-diagnosis-card-STEMI",
      "signal-diagnosis-card-NSTEMI",
    ]);
    expect(screen.getByTestId("signal-diagnosis-card-NSTEMI")).toHaveAttribute("data-diagnosis-active", "false");
    expect(screen.getByTestId("signal-diagnosis-card-NSTEMI")).toHaveTextContent("(inactive)");
    expect(screen.getByTestId("signal-diagnosis-card-STEMI")).toHaveAttribute("data-diagnosis-active", "true");
    expect(screen.getByTestId("signal-diagnosis-card-STEMI")).not.toHaveTextContent("(inactive)");
  });

  it("folds and unfolds the full diagnosis tree", () => {
    renderPanel();

    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();
    expect(screen.getByText("STEMI")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("signal-diagnosis-unfold-all"));
    expect(screen.getByTestId("signal-rule-card-STEMI_rule")).toBeInTheDocument();
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("signal-diagnosis-fold-all"));
    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();
    expect(screen.getByText("STEMI")).toBeInTheDocument();
  });

  it("keeps the diagnosis scroller at the top when folding or unfolding all", () => {
    const scrollIntoView = vi.fn();
    const originalScrollIntoView = HTMLElement.prototype.scrollIntoView;
    HTMLElement.prototype.scrollIntoView = scrollIntoView;

    render(
      <div className="left-panel-body" data-testid="diagnosis-scroller">
        <OrderedDiagnosisPanel
          ruleViews={ruleViews}
          selectedRuleName="STEMI_rule"
          onSelectedRuleNameChange={vi.fn()}
          pinnedCardSelection={{ kind: "diagnosis", diagnosisName: "STEMI" }}
          onTraceNodeHover={vi.fn()}
          onTraceNodeHoverEnd={vi.fn()}
          onTraceIndexesHover={vi.fn()}
          onTraceIndexesHoverEnd={vi.fn()}
          onTraceNodePin={vi.fn()}
          onRuleNameClick={vi.fn()}
          onClearPinnedTrace={vi.fn()}
        />
      </div>,
    );

    const scroller = screen.getByTestId("diagnosis-scroller");
    scroller.scrollTop = 180;
    scrollIntoView.mockClear();

    fireEvent.click(screen.getByTestId("signal-diagnosis-unfold-all"));
    expect(scrollIntoView).not.toHaveBeenCalled();
    expect(scroller.scrollTop).toBe(0);

    scroller.scrollTop = 180;
    scrollIntoView.mockClear();
    fireEvent.click(screen.getByTestId("signal-diagnosis-fold-all"));
    expect(scrollIntoView).not.toHaveBeenCalled();
    expect(scroller.scrollTop).toBe(0);

    HTMLElement.prototype.scrollIntoView = originalScrollIntoView;
  });

  it("shift-clicking a fold toggle also folds and unfolds nested children", () => {
    renderPanel();
    unfoldAll();

    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Collapse ST_deviation_J_point_lead_V2_above_0" }), { shiftKey: true });
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-trace-node-ST_deviation_J_point_lead_V2")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Expand ST_deviation_J_point_lead_V2_above_0" }), { shiftKey: true });
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Collapse STEMI_rule" }), { shiftKey: true });
    expect(screen.getByTestId("signal-rule-card-STEMI_rule")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Expand STEMI_rule" }), { shiftKey: true });
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Collapse diagnosis" }), { shiftKey: true });
    expect(screen.getByText("STEMI")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-rule-card-STEMI_rule")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Expand diagnosis" }), { shiftKey: true });
    expect(screen.getByTestId("signal-rule-card-STEMI_rule")).toBeInTheDocument();
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2")).toBeInTheDocument();
  });

  it("pins the matching diagnosis copy of a shared trace name", () => {
    const shared: RuleVisualization = {
      rule_name: "Quiet_rule",
      resulting_diagnoses: ["NSTEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "ST_deviation_J_point_lead_V2_above_0",
          source: "formula",
          formula: null,
          lead: "derived",
          metric_name: null,
          value: [false],
          indexes: { kind: "points", points: [1], ranges: [] },
          components: [],
        },
      ],
    };
    const nested = shared.triggered_symptoms[0];
    const { rerender, props } = renderPanel({
      ruleViews: [...ruleViews, shared],
      selectedRuleName: "STEMI_rule",
    });
    unfoldAll();

    rerender(
      <OrderedDiagnosisPanel
        {...props}
        pinnedCardSelection={{
          kind: "trace",
          ruleName: "Quiet_rule",
          traceNodeId: "Quiet_rule:0",
          node: nested,
          diagnosisName: "NSTEMI",
        }}
      />,
    );

    const rows = screen.getAllByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0");
    const nstemi = rows.find((row) => row.getAttribute("data-diagnosis-name") === "NSTEMI");
    const stemi = rows.find((row) => row.getAttribute("data-diagnosis-name") === "STEMI");
    expect(nstemi).toHaveClass("is-pinned");
    expect(nstemi).toHaveAttribute("data-trace-node-id", "Quiet_rule:0");
    expect(stemi).not.toHaveClass("is-pinned");
  });

  it("shows heartbeats instead of indexes for boolean multi-lead formulas", () => {
    const multiLead: RuleVisualization = {
      rule_name: "Both_leads",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "STE_I_and_II",
          source: "formula",
          formula: "STE_I and STE_II",
          lead: "derived",
          metric_name: null,
          value: [true, false],
          beat_ids: [0, 1],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "STE_I",
              source: "metric",
              formula: null,
              lead: "I",
              metric_name: "ST_deviation_J_point",
              value: [0.1, 0.0],
              indexes: { kind: "points", points: [10, 40], ranges: [] },
              components: [],
            },
            {
              node_name: "STE_II",
              source: "metric",
              formula: null,
              lead: "II",
              metric_name: "ST_deviation_J_point",
              value: [0.1, -0.1],
              indexes: { kind: "points", points: [12, 42], ranges: [] },
              components: [],
            },
          ],
        },
      ],
    };

    const { props } = renderPanel({ ruleViews: [multiLead], selectedRuleName: "Both_leads" });
    unfoldAll();
    const parent = screen.getByTestId("signal-trace-node-STE_I_and_II");
    expect(parent).not.toHaveTextContent("lead:");
    expect(parent).not.toHaveTextContent("indexes:");
    const areas = screen.getByTestId("signal-trace-areas-STE_I_and_II");
    const heartbeats = screen.getByTestId("signal-trace-heartbeats-STE_I_and_II");
    const values = screen.getByTestId("signal-trace-values-STE_I_and_II");
    expect(heartbeats).toHaveTextContent("heartbeats: [0, 1]");
    expect(areas).toHaveClass("signal-trace-chip-hover-target");
    expect(areas).toContainElement(values);
    expect(areas).toContainElement(heartbeats);
    expect(values).not.toHaveClass("signal-trace-chip-hover-target");
    expect(heartbeats).not.toHaveClass("signal-trace-chip-hover-target");
    fireEvent.mouseEnter(areas);
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(expect.objectContaining({ node_name: "STE_I_and_II" }), "areas");

    vi.mocked(props.onTraceIndexesHover).mockClear();
    vi.mocked(props.onTraceNodeHover).mockClear();
    vi.mocked(props.onTraceIndexesHoverEnd).mockClear();
    fireEvent.mouseEnter(parent);
    expect(props.onTraceNodeHover).toHaveBeenCalled();
    expect(props.onTraceIndexesHover).not.toHaveBeenCalled();
    fireEvent.mouseLeave(areas, { relatedTarget: parent });
    expect(props.onTraceIndexesHoverEnd).toHaveBeenCalled();
  });

  it("shows a patient-only rule as one value and no heartbeat strip", () => {
    const patientRule: RuleVisualization = {
      rule_name: "rule_acute_myocardial_injury",
      formula: "acute_mi_biomarkers",
      satisfied: true,
      value: true,
      beat_ids: [],
      resulting_diagnoses: ["acute_myocardial_injury"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "acute_mi_biomarkers",
          source: "patient",
          formula: "troponin_rise and troponin_above",
          lead: null,
          metric_name: null,
          value: true,
          beat_ids: [],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [],
        },
      ],
    };
    const { props } = renderPanel({
      ruleViews: [patientRule],
      selectedRuleName: "rule_acute_myocardial_injury",
      expectedBeatCount: 8,
      heartbeatIntervals: Array.from({ length: 8 }, (_, index) => [index * 100, (index + 1) * 100] as [number, number]),
      graph: {
        meta: { path: "g.graphml", node_count: 2, edge_count: 1 },
        nodes: [
          { id: "acute_myocardial_injury", label: "Acute Myocardial Injury", type: "Diagnosis", sources: [], attrs: {} },
          {
            id: "rule_acute_myocardial_injury",
            label: "Rule Acute Myocardial Injury",
            type: "Rule",
            sources: [],
            attrs: {},
          },
        ],
        edges: [],
        source_to_nodes: {},
        source_to_edges: {},
      },
    });
    unfoldAll();
    const card = screen.getByTestId("signal-rule-card-rule_acute_myocardial_injury");
    expect(card).toHaveTextContent("value:");
    expect(card).toHaveTextContent("True");
    expect(screen.queryByTestId("signal-trace-heartbeats-rule_acute_myocardial_injury")).not.toBeInTheDocument();
    fireEvent.mouseEnter(card);
    expect(props.onTraceIndexesHover).not.toHaveBeenCalled();
  });

  it("shows patient description and assignment quote under the value line", () => {
    const patientRule: RuleVisualization = {
      rule_name: "rule_dynamic_troponin",
      formula: "troponin_rise",
      satisfied: true,
      value: true,
      beat_ids: [],
      resulting_diagnoses: ["acute_injury"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "troponin_rise",
          source: "patient",
          formula: null,
          lead: null,
          metric_name: null,
          value: true,
          value_quote: "Serial marker values show a clear rise pattern.",
          beat_ids: [],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [],
        },
      ],
    };
    renderPanel({
      ruleViews: [patientRule],
      selectedRuleName: "rule_dynamic_troponin",
      graph: {
        meta: { path: "g.graphml", node_count: 2, edge_count: 1 },
        nodes: [
          {
            id: "troponin_rise",
            label: "Dynamic Troponin Rise",
            type: "Patient",
            sources: [],
            attrs: {
              description: "Whether serial marker values demonstrate a rise and/or fall.",
            },
          },
          {
            id: "rule_dynamic_troponin",
            label: "Rule Dynamic Troponin",
            type: "Rule",
            sources: [],
            attrs: {},
          },
        ],
        edges: [],
        source_to_nodes: {},
        source_to_edges: {},
      },
    });
    unfoldAll();
    const patient = screen.getByTestId("signal-trace-node-troponin_rise");
    expect(patient).toHaveTextContent(
      "desc: Whether serial marker values demonstrate a rise and/or fall.",
    );
    expect(patient).toHaveTextContent(
      "quote: Serial marker values show a clear rise pattern.",
    );
  });

  it("shows quote none stored on patient cards without an assignment quote", () => {
    const patientRule: RuleVisualization = {
      rule_name: "rule_age",
      formula: "age",
      satisfied: true,
      value: 55,
      beat_ids: [],
      resulting_diagnoses: [],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "age",
          source: "patient",
          formula: null,
          lead: null,
          metric_name: null,
          value: 55,
          beat_ids: [],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [],
        },
      ],
    };
    renderPanel({
      ruleViews: [patientRule],
      selectedRuleName: "rule_age",
    });
    unfoldAll();
    expect(screen.getByTestId("signal-trace-quote-age")).toHaveTextContent("quote: none stored");
  });

  it("shows heartbeat areas when hovering anywhere on a parent or rule card", () => {
    const { props } = renderPanel();
    unfoldAll();

    fireEvent.mouseEnter(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0"));
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(
      expect.objectContaining({ node_name: "ST_deviation_J_point_lead_V2_above_0" }),
      "areas",
    );

    vi.mocked(props.onTraceIndexesHover).mockClear();
    fireEvent.mouseEnter(screen.getByTestId("signal-rule-card-STEMI_rule"));
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(
      expect.objectContaining({ node_name: "STEMI_rule" }),
      "areas",
    );

    vi.mocked(props.onTraceIndexesHover).mockClear();
    fireEvent.mouseEnter(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2"));
    expect(props.onTraceIndexesHover).not.toHaveBeenCalled();
  });

  it("shows value and index lists on a single-lead card, with separate hover modes", () => {
    const { props } = renderPanel({
      expectedBeatCount: 5,
    });
    unfoldAll();

    const metric = screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2");
    expect(metric).toHaveTextContent("value:");
    const metricValues = screen.getByTestId("signal-trace-values-ST_deviation_J_point_lead_V2");
    const metricIndexes = screen.getByTestId("signal-trace-indexes-ST_deviation_J_point_lead_V2");
    expect(metricValues).toHaveTextContent("[-0.010, 0.020, 0.030, -, -]");
    expect(metricIndexes).toHaveTextContent("indexes: [10, 30, 50, -, -]");
    expect(metricValues.tagName).toBe("DIV");
    expect(metricValues).toHaveClass("signal-trace-chip-hover-target");
    expect(metricIndexes).toHaveClass("signal-trace-chip-hover-target");
    const parentValues = screen.getByTestId("signal-trace-values-ST_deviation_J_point_lead_V2_above_0");
    expect(parentValues).toHaveClass("signal-trace-chip-hover-target");
    expect(screen.getByTestId("signal-trace-indexes-ST_deviation_J_point_lead_V2_above_0")).toHaveClass("signal-trace-chip-hover-target");

    fireEvent.mouseEnter(screen.getByTestId("signal-trace-values-ST_deviation_J_point_lead_V2"));
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(
      expect.objectContaining({ node_name: "ST_deviation_J_point_lead_V2" }),
      "areas",
    );

    fireEvent.mouseEnter(screen.getByTestId("signal-trace-indexes-ST_deviation_J_point_lead_V2"));
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(
      expect.objectContaining({ node_name: "ST_deviation_J_point_lead_V2" }),
      "indexes",
      expect.any(Array),
    );
  });

  it("aligns missing heartbeats as dashes and keeps used/unused colors", () => {
    const multiLead: RuleVisualization = {
      rule_name: "Both_leads",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "STE_I_and_II",
          source: "formula",
          formula: "STE_I and STE_II",
          lead: "derived",
          metric_name: null,
          value: [true, false, true],
          beat_ids: [0, 1, 4],
          indexes: { kind: "points", points: [664, 1106, 2446], ranges: [] },
          components: [
            {
              node_name: "STE_I",
              source: "metric",
              formula: null,
              lead: "I",
              metric_name: "ST_deviation_J_point",
              value: [0.1, 0.0, 0.2],
              beat_ids: [0, 1, 4],
              indexes: { kind: "points", points: [664, 1106, 2446], ranges: [] },
              components: [],
            },
            {
              node_name: "STE_II",
              source: "metric",
              formula: null,
              lead: "II",
              metric_name: "ST_deviation_J_point",
              value: [0.1, -0.1, 0.2],
              beat_ids: [0, 1, 4],
              indexes: { kind: "points", points: [666, 1108, 2448], ranges: [] },
              components: [],
            },
          ],
        },
      ],
    };

    renderPanel({
      ruleViews: [multiLead],
      selectedRuleName: "Both_leads",
      expectedBeatCount: 7,
    });
    unfoldAll();

    const heartbeats = screen.getByTestId("signal-trace-heartbeats-STE_I_and_II");
    expect(heartbeats).toHaveTextContent("heartbeats: [664, 1106, -, -, 2446, -, -]");
    expect(heartbeats.querySelector('[data-beat-status="used"]')).toHaveTextContent("664");
    expect(heartbeats.querySelector('[data-beat-status="unused"]')).toHaveTextContent("1106");
    expect(heartbeats.querySelectorAll('[data-beat-status="missing"]')).toHaveLength(4);
  });

  it("shows rule values and heartbeats with the same hover as trace cards", () => {
    const rule: RuleVisualization = {
      rule_name: "STEMI_rule",
      formula: "STE_I and STE_II",
      satisfied: true,
      value: [true, false],
      beat_ids: [0, 1],
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "STE_I",
          source: "metric",
          formula: null,
          lead: "I",
          metric_name: "ST_deviation_J_point",
          value: [0.1, 0.0],
          beat_ids: [0, 1],
          indexes: { kind: "points", points: [10, 40], ranges: [] },
          components: [],
        },
        {
          node_name: "STE_II",
          source: "metric",
          formula: null,
          lead: "II",
          metric_name: "ST_deviation_J_point",
          value: [0.1, -0.1],
          beat_ids: [0, 1],
          indexes: { kind: "points", points: [12, 42], ranges: [] },
          components: [],
        },
      ],
    };
    const { props } = renderPanel({ ruleViews: [rule], selectedRuleName: "STEMI_rule" });
    unfoldAll();

    const ruleCard = screen.getByTestId("signal-rule-card-STEMI_rule");
    expect(ruleCard).toHaveTextContent("value:");
    expect(ruleCard).toHaveTextContent("[True, False]");
    const areas = screen.getByTestId("signal-trace-areas-STEMI_rule");
    const heartbeats = screen.getByTestId("signal-trace-heartbeats-STEMI_rule");
    const values = screen.getByTestId("signal-trace-values-STEMI_rule");
    expect(areas).toHaveClass("signal-trace-chip-hover-target");
    expect(areas).toContainElement(values);
    expect(areas).toContainElement(heartbeats);
    expect(values).not.toHaveClass("signal-trace-chip-hover-target");
    expect(heartbeats).toHaveTextContent("heartbeats: [0, 1]");
    expect(heartbeats).not.toHaveClass("signal-trace-chip-hover-target");
    fireEvent.mouseEnter(ruleCard);
    expect(props.onTraceIndexesHover).not.toHaveBeenCalled();
    fireEvent.mouseEnter(areas);
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(
      expect.objectContaining({ node_name: "STEMI_rule" }),
      "areas",
    );
  });

  it("selects a clicked parent value on descendant value chips and not on indexes", () => {
    const multiLead: RuleVisualization = {
      rule_name: "Both_leads",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "STE_I_and_II",
          source: "formula",
          formula: "STE_I and STE_II",
          lead: "derived",
          metric_name: null,
          value: [true, false],
          beat_ids: [0, 1],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "STE_I",
              source: "metric",
              formula: null,
              lead: "I",
              metric_name: "ST_deviation_J_point",
              value: [0.1, 0.0],
              indexes: { kind: "points", points: [10, 40], ranges: [] },
              components: [],
            },
            {
              node_name: "STE_II",
              source: "metric",
              formula: null,
              lead: "II",
              metric_name: "ST_deviation_J_point",
              value: [0.1, -0.1],
              indexes: { kind: "points", points: [12, 42], ranges: [] },
              components: [],
            },
          ],
        },
      ],
    };
    const onToggleTraceGuide = vi.fn();
    const { props } = renderPanel({
      ruleViews: [multiLead],
      selectedRuleName: "Both_leads",
      onToggleTraceGuide,
    });
    unfoldAll();

    const parentAreas = screen.getByTestId("signal-trace-areas-STE_I_and_II");
    const parentValues = screen.getByTestId("signal-trace-values-STE_I_and_II");
    const parentBeats = screen.getByTestId("signal-trace-heartbeats-STE_I_and_II");
    expect(parentAreas).toContainElement(parentValues);
    expect(parentAreas).toContainElement(parentBeats);
    fireEvent.click(parentValues);
    fireEvent.click(parentBeats);
    expect(props.onTraceNodePin).not.toHaveBeenCalled();
    expect(onToggleTraceGuide).toHaveBeenCalledTimes(2);
    const first = onToggleTraceGuide.mock.calls[0][0];
    const second = onToggleTraceGuide.mock.calls[1][0];
    expect(first.kind).toBe("areas");
    expect(second.kind).toBe("areas");
    expect(first.id).toBe(second.id);
    expect(first.id).toBe("trace:STEMI:Both_leads:0:areas");

    cleanup();
    renderPanel({
      ruleViews: [multiLead],
      selectedRuleName: "Both_leads",
      selectedTraceGuideIds: [first.id],
    });
    unfoldAll();
    expect(screen.getByTestId("signal-trace-areas-STE_I_and_II")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-STE_I_and_II")).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-heartbeats-STE_I_and_II")).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-STE_I")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-STE_II")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-indexes-STE_I")).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-indexes-STE_II")).not.toHaveClass("is-guide-selected");

    cleanup();
    renderPanel({
      ruleViews: [multiLead],
      selectedRuleName: "Both_leads",
      selectedTraceGuideIds: ["trace:STEMI:Both_leads:0.0:indexes"],
    });
    unfoldAll();
    expect(screen.getByTestId("signal-trace-indexes-STE_I")).toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-STE_I")).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-areas-STE_I_and_II")).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-values-STE_I_and_II")).not.toHaveClass("is-guide-selected");
    expect(screen.getByTestId("signal-trace-heartbeats-STE_I_and_II")).not.toHaveClass("is-guide-selected");
  });

  it("clears the parent areas div when one selected child is clicked", () => {
    const multiLead: RuleVisualization = {
      rule_name: "Both_leads",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "STE_I_and_II",
          source: "formula",
          formula: "STE_I and STE_II",
          lead: "derived",
          metric_name: null,
          value: [true, false],
          beat_ids: [0, 1],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "STE_I",
              source: "metric",
              formula: null,
              lead: "I",
              metric_name: "ST_deviation_J_point",
              value: [0.1, 0.0],
              indexes: { kind: "points", points: [10, 40], ranges: [] },
              components: [],
            },
            {
              node_name: "STE_II",
              source: "metric",
              formula: null,
              lead: "II",
              metric_name: "ST_deviation_J_point",
              value: [0.1, -0.1],
              indexes: { kind: "points", points: [12, 42], ranges: [] },
              components: [],
            },
          ],
        },
      ],
    };
    const onToggleTraceGuide = vi.fn();
    renderPanel({
      ruleViews: [multiLead],
      selectedRuleName: "Both_leads",
      selectedTraceGuideIds: ["trace:STEMI:Both_leads:0:areas"],
      onToggleTraceGuide,
    });
    unfoldAll();

    fireEvent.click(screen.getByTestId("signal-trace-values-STE_I"));
    expect(onToggleTraceGuide).toHaveBeenCalledTimes(1);
    const [guide, release] = onToggleTraceGuide.mock.calls[0];
    expect(guide.id).toBe("trace:STEMI:Both_leads:0.0:areas");
    expect(release.map((item: { id: string }) => item.id)).toEqual([
      "trace:STEMI:Both_leads:0.1:areas",
    ]);
    expect(guide.ancestorAreaIds).toContain("trace:STEMI:Both_leads:0:areas");
  });

  it("shows sample numbers when backend indexes arrive as a raw list", () => {
    const rawList: RuleVisualization = {
      rule_name: "Raw_list",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "amp_ii",
          source: "metric",
          formula: null,
          lead: "II",
          metric_name: "r_amplitude",
          value: [0.12, 0.08, 0.15],
          beat_ids: [0, 1, 2],
          indexes: [10, 30, 50] as never,
          components: [],
        },
      ],
    };
    renderPanel({ ruleViews: [rawList], selectedRuleName: "Raw_list" });
    unfoldAll();
    expect(screen.getByTestId("signal-trace-indexes-amp_ii")).toHaveTextContent("indexes: [10, 30, 50]");
  });

  it("shows a bounding range when several same-lead children have point indexes", () => {
    const sameLead: RuleVisualization = {
      rule_name: "Same_lead",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "STE_I_pair",
          source: "formula",
          formula: "a and b",
          lead: "derived",
          metric_name: null,
          value: [true],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "a",
              source: "metric",
              formula: null,
              lead: "I",
              metric_name: "ST_deviation_J_point",
              value: [0.1],
              indexes: { kind: "points", points: [8], ranges: [] },
              components: [],
            },
            {
              node_name: "b",
              source: "metric",
              formula: null,
              lead: "I",
              metric_name: "ST_deviation_J_point",
              value: [0.2],
              indexes: { kind: "points", points: [22], ranges: [] },
              components: [],
            },
          ],
        },
      ],
    };

    renderPanel({ ruleViews: [sameLead], selectedRuleName: "Same_lead" });
    unfoldAll();
    const parent = screen.getByTestId("signal-trace-node-STE_I_pair");
    expect(parent).toHaveTextContent("lead: I");
    expect(parent).toHaveTextContent("indexes: [8]");
  });

  it("unfolds ancestor nodes when a nested trace is pinned", () => {
    const nested = ruleViews[0]?.triggered_symptoms[0]?.components[0];
    expect(nested).toBeDefined();
    const { rerender, props } = renderPanel();

    expect(screen.queryByTestId("signal-trace-node-ST_deviation_J_point_lead_V2")).not.toBeInTheDocument();

    rerender(
      <OrderedDiagnosisPanel
        {...props}
        pinnedCardSelection={{
          kind: "trace",
          ruleName: "STEMI_rule",
          traceNodeId: "STEMI_rule:0.0",
          node: nested!,
        }}
      />,
    );

    expect(screen.getByTestId("signal-rule-card-STEMI_rule")).toBeInTheDocument();
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2")).toBeInTheDocument();
  });

  it("shows a clear button for a pinned trace", () => {
    const { props } = renderPanel({
      pinnedCardSelection: { kind: "rule", ruleName: "STEMI_rule" },
    });

    fireEvent.click(screen.getByRole("button", { name: /Clear pinned trace highlight/i }));
    expect(props.onClearPinnedTrace).toHaveBeenCalledTimes(1);
  });

  it("clears the pin when a selected card is clicked again", () => {
    const onDiagnosisNameClick = vi.fn();
    const onSideNodeClick = vi.fn();
    const nested = ruleViews[0]?.triggered_symptoms[0];
    expect(nested).toBeDefined();
    const graph = {
      meta: { path: "g.graphml", node_count: 2, edge_count: 1 },
      nodes: [
        { id: "STEMI", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
        {
          id: "stemi_caveat",
          label: "stemi_caveat",
          type: "Qualifier",
          sources: [],
          attrs: { text: "caveat" },
        },
      ],
      edges: [
        {
          id: "q1",
          from: "stemi_caveat",
          to: "STEMI",
          relation: "qualifies",
          sources: [],
          attrs: {},
        },
      ],
      source_to_nodes: {},
      source_to_edges: {},
    };
    const { rerender, props } = renderPanel({
      graph,
      onDiagnosisNameClick,
      onSideNodeClick,
    });
    unfoldAll();

    rerender(
      <OrderedDiagnosisPanel
        {...props}
        pinnedCardSelection={{ kind: "diagnosis", diagnosisName: "STEMI" }}
      />,
    );
    fireEvent.click(within(screen.getByTestId("signal-diagnosis-card-STEMI")).getByRole("button", { name: "STEMI" }));
    expect(props.onClearPinnedTrace).toHaveBeenCalledTimes(1);
    expect(onDiagnosisNameClick).not.toHaveBeenCalled();

    vi.mocked(props.onClearPinnedTrace).mockClear();
    rerender(
      <OrderedDiagnosisPanel
        {...props}
        pinnedCardSelection={{ kind: "rule", ruleName: "STEMI_rule", diagnosisName: "STEMI" }}
      />,
    );
    fireEvent.click(screen.getByTestId("signal-rule-card-STEMI_rule"));
    expect(props.onClearPinnedTrace).toHaveBeenCalledTimes(1);
    expect(props.onRuleNameClick).not.toHaveBeenCalled();

    vi.mocked(props.onClearPinnedTrace).mockClear();
    rerender(
      <OrderedDiagnosisPanel
        {...props}
        pinnedCardSelection={{
          kind: "trace",
          ruleName: "STEMI_rule",
          traceNodeId: "STEMI_rule:0",
          node: nested!,
          diagnosisName: "STEMI",
        }}
      />,
    );
    fireEvent.click(screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0"));
    expect(props.onClearPinnedTrace).toHaveBeenCalledTimes(1);
    expect(props.onTraceNodePin).not.toHaveBeenCalled();

    vi.mocked(props.onClearPinnedTrace).mockClear();
    rerender(
      <OrderedDiagnosisPanel
        {...props}
        pinnedCardSelection={{ kind: "side", nodeId: "stemi_caveat", diagnosisName: "STEMI" }}
      />,
    );
    fireEvent.click(screen.getByTestId("signal-trace-node-stemi_caveat"));
    expect(props.onClearPinnedTrace).toHaveBeenCalledTimes(1);
    expect(onSideNodeClick).not.toHaveBeenCalled();
  });

  it("renders Patient rows without lead or indexes and Qualifiers as inactive when reasoning is off", () => {
    const mixed: RuleVisualization = {
      rule_name: "Age_rule",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "older",
          source: "formula",
          formula: "age > 65 and heart_rate > 50",
          lead: "derived",
          metric_name: null,
          value: true,
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "age",
              source: "patient",
              formula: null,
              lead: null,
              metric_name: null,
              value: 78,
              datatype: "number",
              available: true,
              indexes: { kind: "points", points: [], ranges: [] },
              components: [],
            },
            {
              node_name: "heart_rate",
              source: "metric",
              formula: null,
              lead: "II",
              metric_name: "heart_rate",
              value: 64,
              indexes: { kind: "points", points: [], ranges: [] },
              components: [],
            },
          ],
        },
      ],
    };
    const longText = `${"caveat ".repeat(30)}end`;
    const graph = {
      meta: { path: "g.graphml", node_count: 4, edge_count: 2 },
      nodes: [
        { id: "age", label: "age", type: "Patient", sources: [], attrs: { datatype: "number" } },
        { id: "heart_rate", label: "heart_rate", type: "ECG", sources: [], attrs: {} },
        {
          id: "stemi_caveat",
          label: "stemi_caveat",
          type: "Qualifier",
          sources: [],
          attrs: { text: longText, description: "STEMI caveat" },
        },
        { id: "diagnosis_stemi", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
      ],
      edges: [
        { id: "q1", from: "stemi_caveat", to: "diagnosis_stemi", relation: "qualifies", sources: [], attrs: {} },
      ],
      source_to_nodes: {},
      source_to_edges: {},
    };
    const onSideNodeClick = vi.fn();
    const scrollHeight = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "scrollHeight");
    Object.defineProperty(HTMLElement.prototype, "scrollHeight", {
      configurable: true,
      get() {
        const content = (this as HTMLElement).textContent ?? "";
        return content.includes("caveat caveat") ? 80 : 0;
      },
    });

    try {
    const { props } = renderPanel({
      ruleViews: [mixed],
      selectedRuleName: "Age_rule",
      graph,
      reasoningAgent: false,
      onSideNodeClick,
      diagnosisApplied: "reasoning",
      diagnosisRanking: [
        {
          name: "STEMI",
          active: true,
          rank: 1,
          modified: true,
          rationale: "Used {stemi_caveat} to down-rank mimics.",
          citations: [{ kind: "node", id: "stemi_caveat" }],
        },
      ],
    });
    unfoldAll();

    const patient = screen.getByTestId("signal-trace-node-age");
    expect(patient).toHaveAttribute("data-node-kind", "Patient");
    expect(patient).toHaveAttribute("data-node-inactive", "false");
    expect(patient).toHaveTextContent("datatype: number");
    expect(patient).toHaveTextContent("value: 78");
    expect(patient).not.toHaveTextContent("lead:");
    expect(patient).not.toHaveTextContent("indexes:");

    const heartRate = screen.getByTestId("signal-trace-node-heart_rate");
    expect(heartRate).toHaveAttribute("data-node-kind", "ECG");
    expect(heartRate).toHaveTextContent("lead: II");
    expect(heartRate).toHaveTextContent("value: 64");
    expect(heartRate).not.toHaveTextContent("indexes:");
    fireEvent.mouseEnter(heartRate);
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(
      expect.objectContaining({ node_name: "heart_rate", metric_name: "heart_rate" }),
      "areas",
    );

    const qualifier = screen.getByTestId("signal-trace-node-stemi_caveat");
    expect(qualifier).toHaveAttribute("data-node-kind", "Qualifier");
    expect(qualifier).toHaveAttribute("data-node-inactive", "true");
    expect(qualifier).toHaveTextContent("(inactive)");
    expect(qualifier).toHaveTextContent("text:");
    const body = within(qualifier).getAllByTestId("signal-qualifier-text").find((node) => node.textContent?.includes("end"));
    expect(body).toBeTruthy();
    expect(body).toHaveClass("is-clamped");
    expect(body).toHaveTextContent("end");
    fireEvent.click(within(qualifier).getByRole("button", { name: "Unfold" }));
    expect(body).not.toHaveClass("is-clamped");
    expect(qualifier).toHaveTextContent("end");
    expect(qualifier).toHaveTextContent("modified");
    expect(qualifier).toHaveTextContent("Used {stemi_caveat} to down-rank mimics.");

    fireEvent.click(qualifier);
    expect(onSideNodeClick).toHaveBeenCalledWith("stemi_caveat", "STEMI");
    } finally {
      if (scrollHeight) {
        Object.defineProperty(HTMLElement.prototype, "scrollHeight", scrollHeight);
      }
    }
  });

  it("keeps Qualifier rows active when the reasoning agent is on", () => {
    const graph = {
      meta: { path: "g.graphml", node_count: 2, edge_count: 1 },
      nodes: [
        {
          id: "stemi_caveat",
          label: "stemi_caveat",
          type: "Qualifier",
          sources: [],
          attrs: { text: "short" },
        },
        { id: "diagnosis_stemi", label: "STEMI", type: "Diagnosis", sources: [], attrs: {} },
      ],
      edges: [
        { id: "q1", from: "stemi_caveat", to: "diagnosis_stemi", relation: "qualifies", sources: [], attrs: {} },
      ],
      source_to_nodes: {},
      source_to_edges: {},
    };

    renderPanel({ graph, reasoningAgent: true });
    unfoldAll();

    const qualifier = screen.getByTestId("signal-trace-node-stemi_caveat");
    expect(qualifier).toHaveAttribute("data-node-inactive", "false");
    expect(qualifier).not.toHaveTextContent("(inactive)");
    expect(within(qualifier).queryByRole("button", { name: "Unfold" })).toBeNull();
  });

  it("marks unavailable Patient and all-False ECG cards inactive without forcing children inactive", () => {
    const mixed: RuleVisualization = {
      rule_name: "Gate_rule",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "all_false_gate",
          source: "formula",
          formula: "age_ok and ste_present",
          lead: "derived",
          metric_name: null,
          value: [false, false],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "missing_age",
              source: "patient",
              formula: null,
              lead: null,
              metric_name: null,
              value: null,
              available: false,
              indexes: { kind: "points", points: [], ranges: [] },
              components: [],
            },
            {
              node_name: "ste_present",
              source: "formula",
              formula: null,
              lead: "V2",
              metric_name: null,
              value: [true, true],
              indexes: { kind: "points", points: [10, 20], ranges: [] },
              components: [
                {
                  node_name: "ste_metric",
                  source: "metric",
                  formula: null,
                  lead: "V2",
                  metric_name: "ST_deviation_J_point",
                  value: [0.12, 0.08],
                  indexes: { kind: "points", points: [10, 20], ranges: [] },
                  components: [],
                },
              ],
            },
          ],
        },
      ],
    };

    renderPanel({ ruleViews: [mixed], selectedRuleName: "Gate_rule" });
    unfoldAll();

    const gate = screen.getByTestId("signal-trace-node-all_false_gate");
    expect(gate).toHaveAttribute("data-node-kind", "ECG");
    expect(gate).toHaveAttribute("data-node-inactive", "true");
    expect(gate).toHaveTextContent("(inactive)");
    expect(gate.querySelector(".signal-trace-node-name")).toHaveClass("is-inactive");

    const patient = screen.getByTestId("signal-trace-node-missing_age");
    expect(patient).toHaveAttribute("data-node-kind", "Patient");
    expect(patient).toHaveAttribute("data-node-inactive", "true");
    expect(patient).toHaveTextContent("value: unavailable");
    expect(patient).toHaveTextContent("(inactive)");
    expect(patient.querySelector(".signal-trace-node-name")).toHaveClass("is-inactive");

    const child = screen.getByTestId("signal-trace-node-ste_present");
    expect(child).toHaveAttribute("data-node-inactive", "false");
    expect(child).not.toHaveTextContent("(inactive)");
    expect(child.querySelector(".signal-trace-node-name")).toHaveClass("is-active");

    const metric = screen.getByTestId("signal-trace-node-ste_metric");
    expect(metric).toHaveAttribute("data-node-inactive", "false");
    expect(metric).not.toHaveTextContent("(inactive)");
    expect(metric.querySelector(".signal-trace-node-name")).toHaveClass("is-active");
  });

  it("keeps active child names black when the parent diagnosis is inactive", () => {
    renderPanel({
      diagnosisRanking: [{ name: "STEMI", active: false, rank: 1 }],
    });
    unfoldAll();

    const diagnosisCard = screen.getByTestId("signal-diagnosis-card-STEMI");
    expect(diagnosisCard).toHaveAttribute("data-diagnosis-active", "false");
    expect(diagnosisCard.querySelector(".signal-rule-card-title .signal-trace-node-name")).toHaveClass("is-inactive");

    const ruleCard = screen.getByTestId("signal-rule-card-STEMI_rule");
    expect(ruleCard).toHaveAttribute("data-rule-active", "true");
    expect(ruleCard.querySelector(".signal-trace-node-name")).toHaveClass("is-active");
    expect(ruleCard).toHaveTextContent("formula: ST_deviation_J_point_lead_V2_above_0");

    const child = screen.getByTestId("signal-trace-node-ST_deviation_J_point_lead_V2_above_0");
    expect(child).toHaveAttribute("data-node-inactive", "false");
    expect(child.querySelector(".signal-trace-node-name")).toHaveClass("is-active");
  });

  it("shows a rule formula from the graph when evaluate omits it", () => {
    const silentRule: RuleVisualization = {
      rule_name: "Age_rule",
      satisfied: true,
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [],
    };
    const graph = {
      meta: { path: "g.graphml", node_count: 1, edge_count: 0 },
      nodes: [
        {
          id: "Age_rule",
          label: "Age_rule",
          type: "Rule",
          sources: [],
          attrs: { formula: "age > 65 and heart_rate > 50" },
        },
      ],
      edges: [],
      source_to_nodes: {},
      source_to_edges: {},
    };

    renderPanel({
      ruleViews: [silentRule],
      selectedRuleName: "Age_rule",
      graph,
    });
    unfoldAll();

    expect(screen.getByTestId("signal-rule-card-Age_rule")).toHaveTextContent(
      "formula: age > 65 and heart_rate > 50",
    );
  });

  it("colors true formula clauses green and false clauses red", () => {
    const rca: RuleVisualization = {
      rule_name: "RCA_rule",
      formula: "ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II and ST_deviation_J_point_lead_I < 0",
      satisfied: false,
      resulting_diagnoses: ["RCA_occlusion"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "ST_deviation_J_point_lead_III",
          source: "metric",
          formula: null,
          lead: "III",
          metric_name: "ST_deviation_J_point",
          value: 0.2,
          indexes: { kind: "points", points: [10], ranges: [] },
          components: [],
        },
        {
          node_name: "ST_deviation_J_point_lead_II",
          source: "metric",
          formula: null,
          lead: "II",
          metric_name: "ST_deviation_J_point",
          value: 0.1,
          indexes: { kind: "points", points: [10], ranges: [] },
          components: [],
        },
        {
          node_name: "ST_deviation_J_point_lead_I",
          source: "metric",
          formula: null,
          lead: "I",
          metric_name: "ST_deviation_J_point",
          value: 0.05,
          indexes: { kind: "points", points: [10], ranges: [] },
          components: [],
        },
      ],
    };

    renderPanel({ ruleViews: [rca], selectedRuleName: "RCA_rule" });
    unfoldAll();

    const card = screen.getByTestId("signal-rule-card-RCA_rule");
    expect(card).toHaveTextContent("formula: ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II and ST_deviation_J_point_lead_I < 0");
    const trueSpan = within(card).getByText("ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II");
    expect(trueSpan).toHaveClass("signal-formula-true");
    expect(trueSpan).toHaveAttribute("data-formula-truth", "true");
    const gate = within(card).getByText("and");
    expect(gate).toHaveClass("signal-formula-false");
    expect(gate).toHaveAttribute("data-formula-kind", "and");
    const falseSpan = within(card).getByText("ST_deviation_J_point_lead_I < 0");
    expect(falseSpan).toHaveClass("signal-formula-false");
  });

  it("evaluates a formula from the overwritten child-card value", () => {
    const overwritten: RuleVisualization = {
      rule_name: "Both_leads",
      formula: "STE_I and STE_II",
      satisfied: false,
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "STE_I",
          source: "metric",
          formula: null,
          lead: "I",
          metric_name: "ST_deviation_J_point",
          value: false,
          indexes: { kind: "points", points: [], ranges: [] },
          components: [],
        },
        {
          node_name: "STE_II",
          source: "metric",
          formula: null,
          lead: "II",
          metric_name: "ST_deviation_J_point",
          value: true,
          indexes: { kind: "points", points: [], ranges: [] },
          components: [],
        },
      ],
    };

    renderPanel({ ruleViews: [overwritten], selectedRuleName: "Both_leads" });
    unfoldAll();

    const card = screen.getByTestId("signal-rule-card-Both_leads");
    expect(within(card).getByText("STE_I")).toHaveClass("signal-formula-false");
    expect(within(card).getByText("and")).toHaveClass("signal-formula-false");
    expect(within(card).getByText("STE_II")).toHaveClass("signal-formula-true");
    expect(screen.getByTestId("signal-trace-node-STE_I")).toHaveTextContent("value: False");
    expect(screen.getByTestId("signal-trace-values-STE_I")).toHaveClass("signal-trace-chip-hover-target");
    expect(screen.getByTestId("signal-trace-node-STE_II")).toHaveTextContent("value: True");
  });

  it("colors child ECG values from the parent formula and hovers those areas", () => {
    const multiLead: RuleVisualization = {
      rule_name: "Both_leads",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "STE_I_and_II",
          source: "formula",
          formula: "STE_I > 0 and STE_II > 0",
          lead: "derived",
          metric_name: null,
          value: [true, false, true],
          beat_ids: [0, 1, 2],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "inner",
              source: "formula",
              formula: "STE_I > 0",
              lead: "derived",
              metric_name: null,
              value: [true, true, true],
              beat_ids: [0, 1, 2],
              indexes: { kind: "points", points: [], ranges: [] },
              components: [
                {
                  node_name: "STE_I",
                  source: "metric",
                  formula: null,
                  lead: "I",
                  metric_name: "ST_deviation_J_point",
                  value: [0.1, 0.05, null],
                  beat_ids: [0, 1, 2],
                  indexes: { kind: "points", points: [10, 40, 70], ranges: [] },
                  components: [],
                },
              ],
            },
          ],
        },
      ],
    };
    const { props } = renderPanel({ ruleViews: [multiLead], selectedRuleName: "Both_leads" });
    unfoldAll();

    const values = screen.getByTestId("signal-trace-values-STE_I");
    expect(values).toHaveTextContent("0.100");
    expect(values).toHaveTextContent("0.050");
    expect([...values.querySelectorAll("[data-beat-status]")].map((node) => node.getAttribute("data-beat-status"))).toEqual([
      "used",
      "unused",
      "missing",
    ]);
    fireEvent.mouseEnter(values);
    expect(props.onTraceIndexesHover).toHaveBeenCalledTimes(1);
    expect(props.onTraceIndexesHover).toHaveBeenCalledWith(
      expect.objectContaining({ node_name: "STE_I" }),
      "areas",
      undefined,
      expect.arrayContaining([
        expect.objectContaining({ beatId: 0, status: "used" }),
        expect.objectContaining({ beatId: 1, status: "unused" }),
        expect.objectContaining({ beatId: 2, status: "missing" }),
      ]),
    );
  });

  it("colors Patient values from the parent clauses and skips plot hover for an unindexed list", () => {
    const mixed: RuleVisualization = {
      rule_name: "Age_rule",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "older",
          source: "formula",
          formula: "age > 65 and heart_rate > 50",
          lead: "derived",
          metric_name: null,
          value: false,
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "age",
              source: "patient_formula",
              formula: "years > 65",
              lead: null,
              metric_name: null,
              value: 78,
              datatype: "number",
              available: true,
              indexes: { kind: "points", points: [], ranges: [] },
              components: [
                {
                  node_name: "years",
                  source: "patient",
                  formula: null,
                  lead: null,
                  metric_name: null,
                  value: [80, 40],
                  available: true,
                  indexes: { kind: "points", points: [], ranges: [] },
                  components: [],
                },
              ],
            },
            {
              node_name: "heart_rate",
              source: "metric",
              formula: null,
              lead: "II",
              metric_name: "heart_rate",
              value: 40,
              indexes: { kind: "points", points: [], ranges: [] },
              components: [],
            },
            {
              node_name: "missing_age",
              source: "patient",
              formula: null,
              lead: null,
              metric_name: null,
              value: null,
              available: false,
              indexes: { kind: "points", points: [], ranges: [] },
              components: [],
            },
          ],
        },
      ],
    };
    const { props } = renderPanel({ ruleViews: [mixed], selectedRuleName: "Age_rule" });
    unfoldAll();

    const age = screen.getByTestId("signal-trace-node-age");
    expect(age).toHaveAttribute("data-node-kind", "Patient");
    expect(age).toHaveTextContent("formula:");
    expect(age).toHaveTextContent("years > 65");
    expect(screen.getByTestId("signal-trace-values-age")).not.toHaveClass("signal-trace-chip-hover-target");
    expect(screen.getByTestId("signal-trace-values-age").querySelector("[data-beat-status='used']")).toHaveTextContent("78");
    expect(screen.getByTestId("signal-trace-node-years")).toBeTruthy();
    const years = screen.getByTestId("signal-trace-values-years");
    expect([...years.querySelectorAll("[data-beat-status]")].map((node) => node.getAttribute("data-beat-status"))).toEqual([
      "used",
      "unused",
    ]);
    expect(screen.getByTestId("signal-trace-values-heart_rate")).toHaveClass("signal-trace-chip-hover-target");
    expect(screen.getByTestId("signal-trace-values-heart_rate").querySelector("[data-beat-status='unused']")).toHaveTextContent("40");
    const missing = screen.getByTestId("signal-trace-values-missing_age");
    expect(missing).toHaveTextContent("unavailable");
    expect(missing.querySelector("[data-beat-status='missing']")).toBeTruthy();

    fireEvent.mouseEnter(years);
    fireEvent.mouseEnter(screen.getByTestId("signal-trace-node-years"));
    fireEvent.mouseEnter(missing);
    fireEvent.mouseEnter(screen.getByTestId("signal-trace-node-missing_age"));
    expect(props.onTraceIndexesHover).not.toHaveBeenCalled();
  });

  it("places the corrections checkbox next to Fold all and disables it before reasoning finishes", () => {
    renderPanel();
    const foldAll = screen.getByTestId("signal-diagnosis-fold-all");
    const toggle = screen.getByRole("checkbox", { name: "Include agent corrections" });
    expect(foldAll.parentElement).toContainElement(toggle);
    expect(toggle).toBeDisabled();
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(toggle.closest(".signal-open-button-wrap")).toHaveAttribute(
      "title",
      "Available after the reasoning agent finishes",
    );
    expect(toggle.closest(".signal-open-button-wrap")).toHaveClass("is-disabled");
  });

  it("checks the corrections checkbox in reasoning mode and calls the toggle", () => {
    const onToggleDiagnosisApplied = vi.fn();
    const { rerender } = render(
      <OrderedDiagnosisPanel
        ruleViews={ruleViews}
        selectedRuleName="STEMI_rule"
        onSelectedRuleNameChange={vi.fn()}
        pinnedCardSelection={null}
        onTraceNodeHover={vi.fn()}
        onTraceNodeHoverEnd={vi.fn()}
        onTraceIndexesHover={vi.fn()}
        onTraceIndexesHoverEnd={vi.fn()}
        onTraceNodePin={vi.fn()}
        onRuleNameClick={vi.fn()}
        onClearPinnedTrace={vi.fn()}
        correctionsAvailable
        diagnosisApplied="math"
        onToggleDiagnosisApplied={onToggleDiagnosisApplied}
      />,
    );
    const toggle = screen.getByRole("checkbox", { name: "Include agent corrections" });
    expect(toggle).toBeEnabled();
    expect(toggle).toHaveAttribute("aria-checked", "false");
    fireEvent.click(toggle);
    expect(onToggleDiagnosisApplied).toHaveBeenCalledTimes(1);

    rerender(
      <OrderedDiagnosisPanel
        ruleViews={ruleViews}
        selectedRuleName="STEMI_rule"
        onSelectedRuleNameChange={vi.fn()}
        pinnedCardSelection={null}
        onTraceNodeHover={vi.fn()}
        onTraceNodeHoverEnd={vi.fn()}
        onTraceIndexesHover={vi.fn()}
        onTraceIndexesHoverEnd={vi.fn()}
        onTraceNodePin={vi.fn()}
        onRuleNameClick={vi.fn()}
        onClearPinnedTrace={vi.fn()}
        correctionsAvailable
        diagnosisApplied="reasoning"
        onToggleDiagnosisApplied={onToggleDiagnosisApplied}
      />,
    );
    expect(screen.getByRole("checkbox", { name: "Include agent corrections" })).toHaveAttribute("aria-checked", "true");
  });

  it("disables the checkbox with the server's stale reason", () => {
    renderPanel({
      correctionsAvailable: false,
      correctionsUnavailableReason: "Math changed after reasoning. Run reasoning again to see corrections",
      diagnosisApplied: "reasoning",
    });
    const toggle = screen.getByRole("checkbox", { name: "Include agent corrections" });
    expect(toggle).toBeDisabled();
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(toggle.closest(".signal-open-button-wrap")).toHaveAttribute(
      "title",
      "Math changed after reasoning. Run reasoning again to see corrections",
    );
  });

  it("shows the Changed by agent badge on a modified rule in both switch states", () => {
    const onOpenAgentChanges = vi.fn();
    const changed: RuleVisualization = {
      ...ruleViews[0],
      modified: true,
      correction_entry_ids: ["e1", "e2"],
    };
    const other: RuleVisualization = {
      rule_name: "other_rule",
      resulting_diagnoses: ["Other"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [],
      modified: false,
      correction_entry_ids: [],
    };
    const { rerender } = render(
      <OrderedDiagnosisPanel
        ruleViews={[changed, other]}
        selectedRuleName="STEMI_rule"
        onSelectedRuleNameChange={vi.fn()}
        pinnedCardSelection={null}
        onTraceNodeHover={vi.fn()}
        onTraceNodeHoverEnd={vi.fn()}
        onTraceIndexesHover={vi.fn()}
        onTraceIndexesHoverEnd={vi.fn()}
        onTraceNodePin={vi.fn()}
        onRuleNameClick={vi.fn()}
        onClearPinnedTrace={vi.fn()}
        correctionsAvailable
        diagnosisApplied="math"
        onOpenAgentChanges={onOpenAgentChanges}
      />,
    );
    unfoldAll();
    const stemi = screen.getByTestId("signal-rule-card-STEMI_rule");
    const badge = screen.getByTestId("signal-rule-changed-by-agent-STEMI_rule");
    expect(badge).toHaveAccessibleName("Changed by agent: STEMI_rule");
    expect(within(stemi.parentElement as HTMLElement).queryByText("modified")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-rule-changed-by-agent-other_rule")).not.toBeInTheDocument();

    rerender(
      <OrderedDiagnosisPanel
        ruleViews={[changed, other]}
        selectedRuleName="STEMI_rule"
        onSelectedRuleNameChange={vi.fn()}
        pinnedCardSelection={null}
        onTraceNodeHover={vi.fn()}
        onTraceNodeHoverEnd={vi.fn()}
        onTraceIndexesHover={vi.fn()}
        onTraceIndexesHoverEnd={vi.fn()}
        onTraceNodePin={vi.fn()}
        onRuleNameClick={vi.fn()}
        onClearPinnedTrace={vi.fn()}
        correctionsAvailable
        diagnosisApplied="reasoning"
        onOpenAgentChanges={onOpenAgentChanges}
      />,
    );
    unfoldAll();
    expect(screen.getByTestId("signal-rule-changed-by-agent-STEMI_rule")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-rule-changed-by-agent-other_rule")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-rule-changed-by-agent-STEMI_rule"));
    expect(onOpenAgentChanges).toHaveBeenCalledWith(["e1", "e2"]);
  });
});
