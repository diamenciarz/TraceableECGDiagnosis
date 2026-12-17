import { describe, expect, it } from "vitest";

import {
  decimalPlacesForUnit,
  formatFeatureLeadStats,
  formatMeasurementValue,
  formatNumericByUnit,
  formatPatientEvidenceDisplayValue,
  humanizeId,
  humanizeRuleStatus,
  prettifyUnit,
  shouldShowPatientEvidencePolarity,
} from "../src/utils/displayFormat";

describe("humanizeId", () => {
  it("replaces underscores with spaces", () => {
    expect(humanizeId("Right_Bundle_Branch_Block")).toBe("Right Bundle Branch Block");
  });
});

describe("formatNumericByUnit", () => {
  it("rounds milliseconds to integers", () => {
    expect(formatNumericByUnit(61.1413, "ms")).toBe("61");
  });

  it("keeps one decimal for millimetres", () => {
    expect(formatNumericByUnit(1.26, "mm")).toBe("1.3");
  });

  it("keeps two decimals for millivolts", () => {
    expect(formatNumericByUnit(0.126, "mV")).toBe("0.13");
  });

  it("derives precision from unit strings", () => {
    expect(decimalPlacesForUnit("ms")).toBe(0);
    expect(decimalPlacesForUnit("mm")).toBe(1);
    expect(decimalPlacesForUnit("mV")).toBe(2);
  });
});

describe("formatMeasurementValue", () => {
  it("joins rounded value and prettified unit", () => {
    expect(formatMeasurementValue(61.1413, "ms")).toBe("61 ms");
  });
});

describe("formatFeatureLeadStats", () => {
  it("prefers median over mean in the summary", () => {
    expect(formatFeatureLeadStats({ median: 80, mean: 75, min: 70, max: 90, n: 4, unit: "ms" })).toBe(
      "median 80 ms (70–90 ms, n 4 beats)",
    );
  });
});

describe("prettifyUnit", () => {
  it("formats scientific litre units", () => {
    expect(prettifyUnit("x10^9/L")).toBe("×10⁹/L");
  });
});

describe("patient evidence display", () => {
  it("formats booleans consistently", () => {
    expect(formatPatientEvidenceDisplayValue(true)).toBe("yes");
    expect(formatPatientEvidenceDisplayValue(false)).toBe("no");
  });

  it("hides default asserted polarity", () => {
    expect(shouldShowPatientEvidencePolarity("asserted")).toBe(false);
    expect(shouldShowPatientEvidencePolarity("explicitly_negative")).toBe(true);
  });
});

describe("humanizeRuleStatus", () => {
  it("maps raw rule statuses for wiki display", () => {
    expect(humanizeRuleStatus("not_fired")).toBe("not fired");
  });
});
