import { describe, expect, it } from "vitest";

import {
  DIAGNOSIS_BOOLEAN_TRUE,
  DIAGNOSIS_FRACTION_GREEN,
  DIAGNOSIS_FRACTION_ORANGE,
  DIAGNOSIS_FRACTION_RED,
  DIAGNOSIS_UNKNOWN,
  absoluteToWindowLocal,
  complementRanges,
  diagnosisCellFill,
  snapDiagnosisTimelineHeight,
  windowLocalToAbsolute,
} from "../src/utils/diagnosisTimeline";

describe("diagnosisCellFill", () => {
  it("uses red for boolean true and no fill for false", () => {
    expect(diagnosisCellFill(true, "boolean")).toBe(DIAGNOSIS_BOOLEAN_TRUE);
    expect(diagnosisCellFill(false, "boolean")).toBeNull();
  });

  it("uses gray for unknown", () => {
    expect(diagnosisCellFill(null, "boolean")).toBe(DIAGNOSIS_UNKNOWN);
    expect(diagnosisCellFill(undefined, "fractional")).toBe(DIAGNOSIS_UNKNOWN);
  });

  it("interpolates green-orange-red for fractional values", () => {
    expect(diagnosisCellFill(0, "fractional")).toBe(DIAGNOSIS_FRACTION_GREEN);
    expect(diagnosisCellFill(0.5, "fractional")).toBe(DIAGNOSIS_FRACTION_ORANGE);
    expect(diagnosisCellFill(1, "fractional")).toBe(DIAGNOSIS_FRACTION_RED);
  });
});

describe("snapDiagnosisTimelineHeight", () => {
  it("collapses to 0 or the max near the edges", () => {
    expect(snapDiagnosisTimelineHeight(10, 400)).toBe(0);
    expect(snapDiagnosisTimelineHeight(32, 400)).toBe(0);
    expect(snapDiagnosisTimelineHeight(390, 400)).toBe(400);
    expect(snapDiagnosisTimelineHeight(160, 400)).toBe(160);
    expect(snapDiagnosisTimelineHeight(Number.NaN, 400)).toBe(0);
  });
});

describe("domain mapping", () => {
  it("maps window-local zoom onto absolute recording samples", () => {
    expect(windowLocalToAbsolute([10, 40], 1000)).toEqual([1010, 1040]);
    expect(absoluteToWindowLocal([1010, 1040], 1000, 100)).toEqual([10, 40]);
  });
});

describe("complementRanges", () => {
  it("returns uncached gaps across the recording", () => {
    expect(complementRanges(100, [{ start_sample: 10, end_sample: 40 }, { start_sample: 70, end_sample: 90 }])).toEqual([
      [0, 10],
      [40, 70],
      [90, 100],
    ]);
  });
});
