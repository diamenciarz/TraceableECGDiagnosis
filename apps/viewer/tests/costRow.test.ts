import { describe, expect, it } from "vitest";

import { rowCostUsd } from "../src/utils/costRow";

describe("rowCostUsd", () => {
  it("reads cost_usd before legacy usd", () => {
    expect(rowCostUsd({ cost_usd: 0.05, usd: 0.01 })).toBe(0.05);
    expect(rowCostUsd({ cost_usd: 0.05 })).toBe(0.05);
    expect(rowCostUsd({ usd: 0.03 })).toBe(0.03);
    expect(rowCostUsd({})).toBeNull();
  });
});
