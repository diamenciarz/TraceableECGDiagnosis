import { describe, expect, it } from "vitest";

import {
  assignMissingLabelColors,
  regionAppliesToLead,
  regionBoundaryCaptions,
  shiftLabelsForWindow,
  territoryCaption,
} from "../src/utils/signalLabels";
import type { SignalLabelsPayload } from "../src/types";

function labels(partial: Partial<SignalLabelsPayload>): SignalLabelsPayload {
  return {
    diagnoses: [],
    regions: [],
    events: [],
    territories: [],
    ...partial,
  };
}

describe("signalLabels", () => {
  it("assigns unused colors when JSON omitted them", () => {
    const payload = labels({
      regions: [
        { id: "a", label: "a", start_sample: 0, end_sample: 10 },
        { id: "b", label: "b", start_sample: 10, end_sample: 20, color: "#111111" },
      ],
      events: [{ id: "e", label: "e", sample: 4 }],
    });
    assignMissingLabelColors(payload);
    expect(payload.regions[0]?.color).toBeTruthy();
    expect(payload.regions[0]?.color).not.toBe("#111111");
    expect(payload.regions[1]?.color).toBe("#111111");
    expect(payload.events[0]?.color).toBeTruthy();
  });

  it("treats null leads as all leads and a list as only those leads", () => {
    expect(regionAppliesToLead({
      id: "all",
      label: "all",
      start_sample: 0,
      end_sample: 10,
      leads: null,
    }, "II")).toBe(true);
    expect(regionAppliesToLead({
      id: "some",
      label: "some",
      start_sample: 0,
      end_sample: 10,
      leads: ["I", "III"],
    }, "II")).toBe(false);
  });

  it("copies document links into a window", () => {
    const shifted = shiftLabelsForWindow(labels({
      documents: [{ name: "note", link: "documents/note.txt" }],
    }), 0, 10);
    expect(shifted.documents).toEqual([{ name: "note", link: "documents/note.txt" }]);
    expect("subject" in shifted).toBe(false);
  });

  it("shifts label samples into a window", () => {
    const shifted = shiftLabelsForWindow(labels({
      regions: [{ id: "r", label: "r", start_sample: 8, end_sample: 22, color: "#c0392b" }],
      events: [{ id: "e", label: "e", sample: 12, color: "#2980b9" }],
      delineation: { II: { R_peaks: [5, 15, 25] } },
    }), 10, 20);
    expect(shifted.regions[0]).toMatchObject({ start_sample: 0, end_sample: 10 });
    expect(shifted.events[0]?.sample).toBe(2);
    expect(shifted.delineation?.II?.R_peaks).toEqual([5]);
  });

  it("finds abutting region names when their boundary is in view", () => {
    const captions = regionBoundaryCaptions([
      { id: "inflation", label: "balloon inflation", start_sample: 2, end_sample: 8, color: "#c0392b" },
      { id: "recovery", label: "balloon recovery", start_sample: 8, end_sample: 16, color: "#2980b9" },
      { id: "other-lead", label: "hidden", start_sample: 8, end_sample: 16, leads: ["I"] },
      { id: "gap", label: "later", start_sample: 20, end_sample: 28 },
    ], "II", [0, 19]);

    expect(captions).toHaveLength(1);
    expect(captions[0]).toMatchObject({
      sample: 8,
      left: { id: "inflation", label: "balloon inflation" },
      right: { id: "recovery", label: "balloon recovery" },
    });
  });

  it("formats territory chips with artery, site, and mapped leads", () => {
    expect(territoryCaption({
      id: "t-bi1",
      artery: "LAD",
      leads: [],
      label: "mid LAD",
    })).toBe("LAD \u00b7 mid LAD \u2192 V1, V2, V3, V4, I, aVL");
    expect(territoryCaption({
      id: "t-rca",
      artery: "RCA",
      leads: ["II", "III", "aVF"],
    })).toBe("RCA \u2192 II, III, aVF");
  });

  it("omits region pairs whose boundary is off-screen or gapped", () => {
    expect(regionBoundaryCaptions([
      { id: "inflation", label: "balloon inflation", start_sample: 2, end_sample: 8 },
      { id: "recovery", label: "balloon recovery", start_sample: 8, end_sample: 16 },
    ], "II", [0, 7])).toEqual([]);
    expect(regionBoundaryCaptions([
      { id: "a", label: "a", start_sample: 0, end_sample: 4 },
      { id: "b", label: "b", start_sample: 8, end_sample: 12 },
    ], "II", [0, 20])).toEqual([]);
  });
});
