import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

import { featureValues, ruleOutputs } from "../src/components/report/widgetData";
import { resolveTracePresentation } from "../src/utils/signalTrace";

// Real case B rules stage (STA-480): rule_six_lead_st_depression has ids [5, 6, 8, 9, 10].
// The fixture is a private KB run output and is not shipped in the public release.
const stagePath = resolve(__dirname, "../../../tests/fixtures/caseB/real/caseB_rules_stage.json");
const hasStage = existsSync(stagePath);
const stage = (hasStage ? JSON.parse(readFileSync(stagePath, "utf-8")) : { visualization: [] }) as {
  visualization: any[];
};

function rule(name: string): any {
  return structuredClone(stage.visualization.find((row) => row.rule_name === name));
}

describe.skipIf(!hasStage)("STA-480 beat attribution by id (viewer)", () => {
  it("ruleOutputs keys by beat id when ids are a same-length list", () => {
    const row = rule("rule_six_lead_st_depression");
    expect([...ruleOutputs(row).keys()]).toEqual([5, 6, 8, 9, 10]);
  });

  it("ruleOutputs does not invent 0..n-1 without ids or with partial ids", () => {
    const row = rule("rule_six_lead_st_depression");
    delete row.beat_ids;
    expect(ruleOutputs(row).size).toBe(0);
    row.beat_ids = [5, 6];
    expect(ruleOutputs(row).size).toBe(0);
    row.beat_ids = [5, 6, "x", 9, 10];
    expect(ruleOutputs(row).size).toBe(0);
  });

  it("featureValues (valuesByBeat) keys by id and leaves partial ids unattributed", () => {
    const row = rule("rule_six_lead_st_depression");
    const withIds = featureValues([row], "six_lead_st_depression");
    expect([...withIds.keys()]).toEqual([5, 6, 8, 9, 10]);
    const trace = row.triggered_symptoms[0];
    trace.beat_ids = [5, 6];
    expect(featureValues([row], "six_lead_st_depression").size).toBe(0);
    delete trace.beat_ids;
    expect(featureValues([row], "six_lead_st_depression").size).toBe(0);
  });

  it("resolveTracePresentation derives beat ids only from a same-length id list", () => {
    const row = rule("rule_six_lead_st_depression");
    const trace = row.triggered_symptoms[0];
    expect(resolveTracePresentation(trace).beatIds).toEqual([5, 6, 8, 9, 10]);
    trace.beat_ids = [5, 6];
    expect(resolveTracePresentation(trace).beatIds).toEqual([]);
    delete trace.beat_ids;
    expect(resolveTracePresentation(trace).beatIds).toEqual([]);
  });
});
