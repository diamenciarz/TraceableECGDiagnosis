import { describe, expect, it } from "vitest";

import {
  ACTIVE_NODE_BRIGHTNESS_REDUCTION,
  dimNodeTypeColor,
  INACTIVE_NODE_BRIGHTNESS_REDUCTION,
  INACTIVE_QUALIFIER_BRIGHTNESS_REDUCTION,
  mostPopularNodeType,
  NODE_TYPE_COLORS,
  nodeTypeColor,
  nodeTypeWash,
} from "../src/constants";

describe("node type colors", () => {
  it("dims active fills 20% from the palette and inactive fills 20% from active", () => {
    expect(ACTIVE_NODE_BRIGHTNESS_REDUCTION).toBe(0.2);
    expect(INACTIVE_NODE_BRIGHTNESS_REDUCTION).toBe(0.2);
    expect(nodeTypeColor("ECG")).toBe(dimNodeTypeColor(NODE_TYPE_COLORS.ECG, 0.2));
    expect(nodeTypeColor("ECG")).not.toBe(NODE_TYPE_COLORS.ECG);
    expect(nodeTypeWash("ECG")).toBe(nodeTypeColor("ECG"));
    expect(nodeTypeWash("ECG", true)).toBe(dimNodeTypeColor(nodeTypeColor("ECG"), 0.2));
    expect(nodeTypeWash("Diagnosis", true)).toBe(dimNodeTypeColor(nodeTypeColor("Diagnosis")));
    expect(INACTIVE_QUALIFIER_BRIGHTNESS_REDUCTION).toBe(0.3);
    expect(nodeTypeWash("Qualifier", true)).toBe(
      dimNodeTypeColor(nodeTypeColor("Qualifier"), 0.3),
    );
  });

  it("picks the most common node type, ties keep legend order", () => {
    expect(mostPopularNodeType([])).toBe("unknown");
    expect(mostPopularNodeType(["Diagnosis", "Rule", "Rule"])).toBe("Rule");
    expect(mostPopularNodeType(["Diagnosis", "Rule"])).toBe("Rule");
    expect(mostPopularNodeType(["ECG", "ECG", "Rule"])).toBe("ECG");
  });
});
