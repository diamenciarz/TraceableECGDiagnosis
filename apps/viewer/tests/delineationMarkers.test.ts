import { describe, expect, it } from "vitest";

import {
  DELINEATION_COLOR_P,
  DELINEATION_COLOR_R,
  DELINEATION_COLOR_T,
  delineationGroupColor,
  delineationGroupName,
} from "../src/utils/delineationMarkers";

describe("delineation group colors", () => {
  it("maps P, QRS, and T waves to the main-plot outline colors", () => {
    expect(delineationGroupName("P")).toBe("P");
    expect(delineationGroupName("Q")).toBe("QRS");
    expect(delineationGroupName("R")).toBe("QRS");
    expect(delineationGroupName("S")).toBe("QRS");
    expect(delineationGroupName("T")).toBe("T");
    expect(delineationGroupColor("P")).toBe(DELINEATION_COLOR_P);
    expect(delineationGroupColor("R")).toBe(DELINEATION_COLOR_R);
    expect(delineationGroupColor("T")).toBe(DELINEATION_COLOR_T);
  });
});
