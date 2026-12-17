import { describe, expect, it } from "vitest";

import { measurementProblemLabel, measurementStatusClass } from "../src/components/reasoning/reasoningMeasurementStatus";

describe("reasoningMeasurementStatus", () => {
  it("maps implausible status to a CSS class", () => {
    expect(measurementStatusClass("implausible")).toBe("reasoning-measurement-status-implausible");
  });

  it("maps not_assessed and needs_source", () => {
    expect(measurementStatusClass("not_assessed")).toBe("reasoning-measurement-status-not-assessed");
    expect(measurementStatusClass("needs_source")).toBe("reasoning-measurement-status-needs-source");
  });

  it("formats implausible measurement problem labels", () => {
    expect(
      measurementProblemLabel({
        label: "QTc",
        display: "21",
        unit: "ms",
        status: "implausible",
      }),
    ).toBe("QTc 21 ms (implausible)");
  });
});
