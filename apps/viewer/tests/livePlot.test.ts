import { describe, expect, it } from "vitest";

import {
  applyLiveBase,
  applyLiveSampleDelta,
  applyTimelineDelta,
  layoutLiveSweep,
  liveEventRefetchesSignal,
  liveSessionIdFromSignal,
  liveWindowAtEdge,
  mergeEventMarkers,
  nextLiveRanking,
  sweepGapSamples,
} from "../src/utils/livePlot";

describe("live plot helpers", () => {
  it("reads a live session id only from that session's signal", () => {
    expect(liveSessionIdFromSignal("uploaded:live/abc")).toBe("abc");
    expect(liveSessionIdFromSignal("uploaded:staff/096c")).toBeNull();
    expect(liveSessionIdFromSignal("")).toBeNull();
  });

  it("splits a sweep trace around the cursor gap", () => {
    const points = Array.from({ length: 100 }, (_, index) => [index, index] as [number, number]);
    const segments = layoutLiveSweep(points, 0, 100, 40, 10);
    const flat = segments.flat();
    expect(flat.some(([sample]) => sample >= 40 && sample < 50)).toBe(false);
    expect(segments.length).toBeGreaterThan(1);
    expect(liveWindowAtEdge(100, 100)).toBe(true);
    expect(liveWindowAtEdge(80, 100)).toBe(false);
    expect(sweepGapSamples(1000)).toBe(250);
  });

  it("merges event markers by id and splices a timeline", () => {
    const markers = mergeEventMarkers(
      [{ id: "balloon", label: "old", sample: 10 }],
      [{ id: "balloon", label: "balloon inflated", sample: 12 }, { id: "deflate", label: "deflated", sample: 20 }],
    );
    expect(markers.map((event) => event.label)).toEqual(["balloon inflated", "deflated"]);
    const previous = {
      n_samples: 10,
      diagnoses: [{ name: "STEMI", kind: "boolean" as const }],
      heartbeats: [{ start_sample: 0, end_sample: 10, r_peak: 5 }],
      values: { STEMI: [true] },
      cached_ranges: [],
    };
    const next = applyTimelineDelta(previous, {
      kind: "splice",
      n_samples: 20,
      keep: 1,
      heartbeats_added: [{ start_sample: 10, end_sample: 20, r_peak: 15 }],
      diagnoses: [{ name: "STEMI", kind: "boolean" }],
      values_added: { STEMI: [false] },
      cached_ranges: [],
    });
    expect(next?.heartbeats).toHaveLength(2);
    expect(next?.values.STEMI).toEqual([true, false]);
  });

  it("places delta samples by index and refetches only a result or an error", () => {
    expect(liveEventRefetchesSignal({ kind: "delta" })).toBe(false);
    expect(liveEventRefetchesSignal({ kind: "reasoning" })).toBe(false);
    expect(liveEventRefetchesSignal({ kind: "result" })).toBe(true);
    expect(liveEventRefetchesSignal({ kind: "error" })).toBe(true);
    const placed = applyLiveSampleDelta(
      { lead_order: ["II"], data: { II: [1, 1, 1, 1] }, n_samples: 4 },
      { start_sample: 1, end_sample: 3, samples: { II: [8, 9] } },
    );
    expect(placed?.data.II).toEqual([1, 8, 9, 1]);
    const replayed = applyLiveSampleDelta(placed, {
      start_sample: 1,
      end_sample: 3,
      samples: { II: [8, 9] },
    });
    expect(replayed?.data.II).toEqual([1, 8, 9, 1]);
    const merged = applyLiveBase(
      { lead_order: ["II"], data: { II: [1, 8, 9, 1, 4] }, n_samples: 5 },
      { lead_order: ["II"], data: { II: [1, 8, 9] }, n_samples: 3 },
      3,
    );
    expect(merged.data.II).toEqual([1, 8, 9, 1, 4]);
    expect(nextLiveRanking([{ name: "kept" }], { kind: "delta" })).toEqual([{ name: "kept" }]);
    expect(nextLiveRanking([{ name: "kept" }], { kind: "delta", ranking: [] })).toEqual([{ name: "kept" }]);
  });
});
