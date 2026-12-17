import { describe, expect, it } from "vitest";

import { fillHumanTask } from "../src/utils/reasoningPrompt";

describe("fillHumanTask", () => {
  const template = `Recording: {{recording_id}}
Graph: {{graph}}
Slot: {{slot_range}}
{{#operator_goal}}
Operator goal: {{operator_goal}}
{{/operator_goal}}`;

  it("fills placeholders and drops empty operator goal block", () => {
    expect(
      fillHumanTask(template, {
        recordingId: "builtin:ptb/1",
        graph: "run/Graph.graphml",
        slotRange: "100-200",
        operatorGoal: "",
      }),
    ).toBe(`Recording: builtin:ptb/1
Graph: run/Graph.graphml
Slot: 100-200`);
  });

  it("keeps operator goal when provided", () => {
    expect(
      fillHumanTask(template, {
        recordingId: "rec",
        graph: "g.graphml",
        slotRange: "0-1",
        operatorGoal: "Focus on QT",
      }),
    ).toContain("Operator goal: Focus on QT");
  });
});
