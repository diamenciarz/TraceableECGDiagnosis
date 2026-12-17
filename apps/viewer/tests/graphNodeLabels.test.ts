import { describe, expect, it } from "vitest";

import {
  clampNodeFontSize,
  NODE_FONT_SIZE_DEFAULT,
  NODE_FONT_SIZE_MAX,
  NODE_FONT_SIZE_MIN,
  nodeLabelDrawThreshold,
  nodeSizeScale,
} from "../src/utils/graphNodeLabels";

describe("graphNodeLabels", () => {
  it("clamps font size to the slider range", () => {
    expect(clampNodeFontSize(NODE_FONT_SIZE_DEFAULT)).toBe(NODE_FONT_SIZE_MIN);
    expect(clampNodeFontSize(NODE_FONT_SIZE_MIN)).toBe(18);
    expect(clampNodeFontSize(28)).toBe(28);
    expect(clampNodeFontSize(NODE_FONT_SIZE_MAX)).toBe(38);
    expect(clampNodeFontSize(3)).toBe(18);
    expect(clampNodeFontSize(80)).toBe(38);
    expect(clampNodeFontSize("22")).toBe(22);
    expect(clampNodeFontSize("nope")).toBe(18);
  });

  it("scales node size with the label slider", () => {
    expect(nodeSizeScale(NODE_FONT_SIZE_MIN)).toBe(1);
    expect(nodeSizeScale(NODE_FONT_SIZE_MAX)).toBeCloseTo(NODE_FONT_SIZE_MAX / NODE_FONT_SIZE_MIN);
  });

  it("keeps larger labels visible at smaller zoom scales", () => {
    const smallHideScale = (nodeLabelDrawThreshold(NODE_FONT_SIZE_MIN) - 1) / NODE_FONT_SIZE_MIN;
    const mediumHideScale = (nodeLabelDrawThreshold(28) - 1) / 28;
    const largeHideScale = (nodeLabelDrawThreshold(NODE_FONT_SIZE_MAX) - 1) / NODE_FONT_SIZE_MAX;
    expect(smallHideScale).toBeGreaterThan(mediumHideScale);
    expect(mediumHideScale).toBeGreaterThan(largeHideScale);
  });
});
