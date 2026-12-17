import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { SignalPlots } from "../src/components/signal/SignalPlots";
import { WikiRuleCardsPane } from "../src/components/wiki/WikiRuleCardsPane";
import { mergeCaseSessionSignalPayload } from "../src/hooks/useCaseSessionEvaluation";
import type { RuleVisualization, SignalDataPayload } from "../src/types";

afterEach(() => {
  cleanup();
});

describe("case session signal delineation", () => {
  it("renders one P-wave marker from a merged session evaluation payload", () => {
    const base: SignalDataPayload = {
      signal_id: "s1",
      source_kind: "uploaded",
      label: "x",
      sampling_rate: 100,
      lead_order: ["II"],
      data: { II: [0, 1, 2, 3, 4, 5] },
    };
    const payload = mergeCaseSessionSignalPayload(base, {
      seq: 2,
      signal: { ...base, delineation: { II: { P_peaks: [1] } } },
      rules: { visualization: [] },
      ranking: [],
    });
    render(<SignalPlots signal={payload} />);
    expect(screen.getByTestId("signal-delineation-II-P_peaks-1")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-delineation-II-R_peaks-4")).not.toBeInTheDocument();
  });
});

describe("WikiRuleCardsPane session mode", () => {
  const noop = () => undefined;
  const rule = (name: string): RuleVisualization => ({
    rule_name: name,
    triggered_symptoms: [],
    resulting_diagnoses: ["DxA"],
    satisfied: true,
    aggregated: [],
    per_hit: [],
  });

  it("renders two read-only rule boxes without the flat math verdict list", () => {
    render(
      <WikiRuleCardsPane
        ruleViews={[rule("rule_a"), rule("rule_b")]}
        selectedRuleName=""
        onSelectedRuleNameChange={noop}
        pinnedCardSelection={null}
        pinnedTraceOverlays={[]}
        hoverTraceOverlays={[]}
        hoveredGraphNodeIds={new Set()}
        onTraceNodeHover={noop}
        onTraceNodeHoverEnd={noop}
        onTraceIndexesHover={noop}
        onTraceIndexesHoverEnd={noop}
        onTraceNodePin={noop}
        onRuleNameClick={noop}
        onClearPinnedTrace={noop}
        readOnly
        sessionVerdicts={[
          { id: "DxA", math_status: "present", confidence_value: "Class IIa" },
        ]}
        onSessionEvidenceClick={noop}
      />,
    );
    fireEvent.click(screen.getByTestId("signal-diagnosis-unfold-all"));
    expect(screen.getByTestId("wiki-rule-cards")).toBeInTheDocument();
    expect(screen.getByTestId("signal-rule-card-rule_a")).toBeInTheDocument();
    expect(screen.getByTestId("signal-rule-card-rule_b")).toBeInTheDocument();
    expect(screen.queryByTestId("math-verdict-list")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-diagnosis-math-reasoning-toggle")).not.toBeInTheDocument();
    expect(screen.getByTestId("math-verdict-evidence-DxA")).toBeInTheDocument();
  });
});
