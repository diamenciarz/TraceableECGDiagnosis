import { describe, expect, it } from "vitest";

import { canCompareStrategies, defaultCompareStrategy } from "../src/utils/delineationCompare";

const strategies = ["GroundTruthLudb", "NeurokitDwt", "NeurokitProminence"];

describe("delineationCompare", () => {
  it("rejects identical or empty strategies", () => {
    expect(canCompareStrategies("NeurokitDwt", "NeurokitDwt")).toBe(false);
    expect(canCompareStrategies("", "NeurokitProminence")).toBe(false);
    expect(canCompareStrategies("NeurokitDwt", "NeurokitProminence")).toBe(true);
    expect(canCompareStrategies("GroundTruthLudb", "NeurokitDwt")).toBe(true);
  });

  it("picks the first remaining strategy that is not the primary", () => {
    expect(defaultCompareStrategy(strategies, "NeurokitDwt")).toBe("GroundTruthLudb");
    expect(defaultCompareStrategy(strategies, "GroundTruthLudb")).toBe("NeurokitDwt");
    expect(defaultCompareStrategy(strategies, "NeurokitProminence")).toBe("GroundTruthLudb");
    expect(defaultCompareStrategy(["NeurokitDwt"], "NeurokitDwt")).toBe("NeurokitDwt");
    expect(defaultCompareStrategy([], "NeurokitDwt")).toBe("");
  });
});
