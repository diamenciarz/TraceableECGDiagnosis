import { describe, expect, it } from "vitest";

import { formatRuntime, isEndedRunStatus } from "../src/components/kb/agentRunDisplay";
import {
  buildEcgPaperGrid,
  gridStepIndicesCapped,
  gridStepIndicesEveryStep,
  leadFeatureMap,
} from "../src/components/signal/signalLeadPlotShared";
import type { GraphEdge } from "../src/types";
import { formatUsd } from "../src/utils/formatUsd";
import { filterSourceMap } from "../src/utils/filterSourceMap";
import { edgeRelation } from "../src/utils/graphEdgeRelation";
import { orderedPatients } from "../src/utils/orderedPatients";
import { stageLabel } from "../src/utils/wikiStageLabel";
import type { PatientRecord } from "../src/types";

describe("gridStepIndicesEveryStep", () => {
  it("returns empty when max is not greater than min", () => {
    expect(gridStepIndicesEveryStep(1, 1, 0.1)).toEqual([]);
  });

  it("includes every step index", () => {
    expect(gridStepIndicesEveryStep(0, 0.12, 0.04).map((value) => value + 0)).toEqual([0, 1, 2, 3]);
  });
});

describe("gridStepIndicesCapped", () => {
  it("allows max equal to min", () => {
    expect(gridStepIndicesCapped(1, 1, 0.5)).toEqual([2]);
  });

  it("strides when the range exceeds the cap", () => {
    const dense = gridStepIndicesEveryStep(0, 10, 1);
    const capped = gridStepIndicesCapped(0, 10, 1, 5);
    expect(capped.length).toBeLessThanOrEqual(5);
    expect(capped.length).toBeLessThan(dense.length);
  });
});

describe("leadFeatureMap", () => {
  it("matches lead keys case-insensitively", () => {
    const map = leadFeatureMap({ ii: { R: [10] } }, "II");
    expect(map?.R).toEqual([10]);
  });
});

describe("buildEcgPaperGrid", () => {
  it("builds vertical and horizontal grid segments", () => {
    const xScale = (sample: number) => sample;
    const yScale = (value: number) => 100 - value * 10;
    const grid = buildEcgPaperGrid({
      xDomain: [0, 400],
      yDomain: [-0.2, 0.4],
      xScale,
      yScale,
      samplingRate: 100,
      windowStartSample: 0,
      plotLeft: 40,
      plotRight: 440,
      plotTop: 6,
      plotBottom: 90,
    });
    expect(grid.majorPath.length).toBeGreaterThan(0);
    expect(grid.timeSeconds.length).toBeGreaterThan(0);
  });
});

describe("isEndedRunStatus", () => {
  it("treats terminal builder statuses as ended", () => {
    expect(isEndedRunStatus("completed")).toBe(true);
    expect(isEndedRunStatus("running")).toBe(false);
  });
});

describe("formatRuntime", () => {
  it("formats seconds as H:MM:SS", () => {
    expect(formatRuntime(3661)).toBe("1:01:01");
  });
});

describe("formatUsd", () => {
  it("returns null for missing values", () => {
    expect(formatUsd(null)).toBeNull();
  });

  it("formats finite amounts", () => {
    expect(formatUsd(1.2)).toBe("$1.2000");
  });
});

describe("filterSourceMap", () => {
  it("drops empty source lists and filters ids", () => {
    const allowed = new Set(["a"]);
    expect(
      filterSourceMap(
        { s1: ["a", "b"], s2: ["c"] },
        allowed,
      ),
    ).toEqual({ s1: ["a"] });
  });
});

describe("edgeRelation", () => {
  it("falls back to attrs when relation is blank", () => {
    const edge: GraphEdge = {
      id: "e1",
      from: "a",
      to: "b",
      relation: "",
      sources: [],
      attrs: { relation: "Subtype_Of" },
    };
    expect(edgeRelation(edge)).toBe("subtype_of");
  });
});

describe("stageLabel", () => {
  it("humanizes unknown stages", () => {
    expect(stageLabel("awaiting_review")).toBe("awaiting review");
  });
});

describe("orderedPatients", () => {
  it("lists custom patients before builtin ones", () => {
    const patients: PatientRecord[] = [
      { id: "b", kind: "builtin", name: "B", signal_ids: [], documents: [], datasets: [] },
      { id: "u", kind: "user", name: "U", signal_ids: [], documents: [], datasets: [] },
    ];
    expect(orderedPatients(patients).map((patient) => patient.id)).toEqual(["u", "b"]);
  });
});
