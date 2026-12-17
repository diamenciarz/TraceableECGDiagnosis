import { describe, expect, it } from "vitest";

import {
  cycleWikiLandmarkIndex,
  dockGroupLandmarkIndex,
  isHeaderSearchLandmark,
  nextTabInDockGroup,
  wikiLandmarkCount,
} from "../src/components/wiki/wikiFocusCycle";

describe("wikiFocusCycle", () => {
  it("cycles header search and dock groups", () => {
    expect(wikiLandmarkCount(2)).toBe(3);
    expect(isHeaderSearchLandmark(0)).toBe(true);
    expect(dockGroupLandmarkIndex(0)).toBe(1);
    expect(cycleWikiLandmarkIndex(0, 3, 1)).toBe(1);
    expect(cycleWikiLandmarkIndex(2, 3, 1)).toBe(0);
    expect(cycleWikiLandmarkIndex(0, 3, -1)).toBe(2);
  });

  it("wraps Ctrl+PageDown within a dock group", () => {
    expect(nextTabInDockGroup(["graph", "signal", "report"], "graph", 1)).toBe("signal");
    expect(nextTabInDockGroup(["graph", "signal", "report"], "report", 1)).toBe("graph");
    expect(nextTabInDockGroup(["graph", "signal", "report"], "graph", -1)).toBe("report");
  });
});
