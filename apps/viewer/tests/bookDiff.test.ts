import { describe, expect, it } from "vitest";

import {
  buildSectionDiff,
  canCompare,
  countContentDiff,
  countDiffChars,
  defaultComparePair,
  defaultCompareTarget,
  splitDiffSides,
} from "../src/utils/bookDiff";

describe("bookDiff", () => {
  it("marks inserted and deleted words", () => {
    const { left, right } = splitDiffSides("the old claim", "the new claim");
    expect(left.some((chunk) => chunk.removed && chunk.value.includes("old"))).toBe(true);
    expect(right.some((chunk) => chunk.added && chunk.value.includes("new"))).toBe(true);
    expect(left.some((chunk) => !chunk.removed && chunk.value.includes("claim"))).toBe(true);
  });

  it("counts added and removed characters", () => {
    expect(countDiffChars("the old claim", "the new claim")).toEqual({ added: 3, removed: 3 });
    expect(countContentDiff(null, "added text")).toEqual({ added: 10, removed: 0 });
    expect(countContentDiff("removed text", null)).toEqual({ added: 0, removed: 12 });
    expect(countContentDiff("same", "same")).toEqual({ added: 0, removed: 0 });
  });

  it("counts only a section's own text", () => {
    const parent = buildSectionDiff("abc", "abcde");
    const child = buildSectionDiff("xxxxxxxxxx", "yyyyyyyyyy");
    expect(parent).toMatchObject({ added: 5, removed: 3 });
    expect(child).toMatchObject({ added: 10, removed: 10 });
  });

  it("rejects comparing a version to itself", () => {
    expect(canCompare("V1", "V1")).toBe(false);
    expect(canCompare("V1", "V2")).toBe(true);
    expect(defaultComparePair(["V1", "V2", "V3"])).toEqual({ left: "V2", right: "V3" });
    expect(defaultCompareTarget("V3", ["V1", "V2", "V3"])).toBe("V2");
    expect(defaultCompareTarget("V1", ["V1", "V2", "V3"])).toBe("V3");
    expect(defaultCompareTarget("V2", ["V1", "V2"])).toBe("V1");
  });
});
