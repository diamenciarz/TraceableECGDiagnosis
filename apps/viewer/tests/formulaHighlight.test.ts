import { describe, expect, it } from "vitest";

import {
  collectFormulaEnv,
  formulaHighlightSpans,
  formulaSubjectStatuses,
  formulaValueIsTrue,
} from "../src/utils/formulaHighlight";

function spanMap(formula: string, env: Parameters<typeof formulaHighlightSpans>[1]) {
  const spans = formulaHighlightSpans(formula, env);
  expect(spans).not.toBeNull();
  return (spans ?? []).map((span) => ({
    text: formula.slice(span.start, span.end),
    truth: span.truth,
    kind: span.kind,
  }));
}

describe("formulaHighlight", () => {
  it("colors a true comparison green, a false comparison red, and an unsatisfied and red", () => {
    const formula = "ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II and ST_deviation_J_point_lead_I < 0";
    expect(spanMap(formula, {
      ST_deviation_J_point_lead_III: { value: 0.2 },
      ST_deviation_J_point_lead_II: { value: 0.1 },
      ST_deviation_J_point_lead_I: { value: 0.05 },
    })).toEqual([
      { text: "ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II", truth: true, kind: "compare" },
      { text: "and", truth: false, kind: "and" },
      { text: "ST_deviation_J_point_lead_I < 0", truth: false, kind: "compare" },
    ]);
  });

  it("colors boolean names and an and gate from child values", () => {
    const formula = "STE_I and STE_II";
    expect(spanMap(formula, {
      STE_I: { value: true },
      STE_II: { value: false },
    })).toEqual([
      { text: "STE_I", truth: true, kind: "name" },
      { text: "and", truth: false, kind: "and" },
      { text: "STE_II", truth: false, kind: "name" },
    ]);
  });

  it("colors not green when its operand is false", () => {
    const formula = "not STE_I";
    expect(spanMap(formula, { STE_I: { value: false } })).toEqual([
      { text: "not", truth: true, kind: "not" },
      { text: "STE_I", truth: false, kind: "name" },
    ]);
  });

  it("colors or green when either side is true", () => {
    const formula = "STE_I or STE_II";
    expect(spanMap(formula, {
      STE_I: { value: false },
      STE_II: { value: true },
    })).toEqual([
      { text: "STE_I", truth: false, kind: "name" },
      { text: "or", truth: true, kind: "or" },
      { text: "STE_II", truth: true, kind: "name" },
    ]);
  });

  it("uses any-true for array clauses and element-wise and for the gate", () => {
    const formula = "A > B and C < 0";
    expect(spanMap(formula, {
      A: { value: [0.2, 0.0], beatIds: [0, 1] },
      B: { value: [0.1, 0.1], beatIds: [0, 1] },
      C: { value: [0.1, -0.2], beatIds: [0, 1] },
    })).toEqual([
      { text: "A > B", truth: true, kind: "compare" },
      { text: "and", truth: false, kind: "and" },
      { text: "C < 0", truth: true, kind: "compare" },
    ]);
  });

  it("evaluates the overwritten child value instead of a stale parent snapshot", () => {
    const formula = "STE_I and STE_II";
    const env = collectFormulaEnv([
      { node_name: "STE_I", value: false, components: [] },
      { node_name: "STE_II", value: true, components: [] },
    ]);
    expect(spanMap(formula, env)).toEqual([
      { text: "STE_I", truth: false, kind: "name" },
      { text: "and", truth: false, kind: "and" },
      { text: "STE_II", truth: true, kind: "name" },
    ]);
  });

  it("prefers a direct child binding over a nested name of the same node", () => {
    const env = collectFormulaEnv([
      {
        node_name: "STE_I",
        value: true,
        components: [{ node_name: "STE_I", value: false, components: [] }],
      },
    ]);
    expect(spanMap("STE_I", env)).toEqual([
      { text: "STE_I", truth: true, kind: "name" },
    ]);
  });

  it("returns null for an unparseable formula", () => {
    expect(formulaHighlightSpans("STE_I and", {})).toBeNull();
    expect(formulaHighlightSpans("??", {})).toBeNull();
  });

  it("treats array any-true like the detector", () => {
    expect(formulaValueIsTrue([false, true, false])).toBe(true);
    expect(formulaValueIsTrue([false, false])).toBe(false);
    expect(formulaValueIsTrue([])).toBe(false);
    expect(formulaValueIsTrue(0.2)).toBe(true);
  });

  it("colors a named subject from its own clauses", () => {
    const env = {
      age: { value: 78 },
      heart_rate: { value: 40 },
    };
    expect(formulaSubjectStatuses("age > 65 and heart_rate > 50", env, "age")).toEqual(["used"]);
    expect(formulaSubjectStatuses("age > 65 and heart_rate > 50", env, "heart_rate")).toEqual(["unused"]);
    expect(formulaSubjectStatuses("age > 65 and heart_rate > 50", { ...env, age: { value: 40 } }, "age")).toEqual(["unused"]);
    expect(formulaSubjectStatuses("age > 65 or age < 10", { age: { value: 8 } }, "age")).toEqual(["used"]);
    expect(formulaSubjectStatuses("age > 65 or age < 10", { age: { value: 40 } }, "age")).toEqual(["unused"]);
    expect(formulaSubjectStatuses("age > 65", { age: { value: [80, 40, null] } }, "age")).toEqual(["used", "unused", "missing"]);
    expect(formulaSubjectStatuses("heart_rate > 50", env, "age")).toBeNull();
    expect(formulaSubjectStatuses('sex == "male"', { sex: { value: "male" } }, "sex")).toBeNull();
  });
});
