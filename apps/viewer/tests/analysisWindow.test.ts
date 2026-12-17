import { describe, expect, it } from "vitest";

import {
  ANALYSIS_WINDOW_SECONDS,
  clampAnalysisWindow,
  lockedXZoomFractions,
  recordingSampleCount,
  recordingTimeSeconds,
  remapDomainAcrossWindows,
  rollingAverageOverview,
  samplesForSeconds,
  sliceSignalForWindow,
  slotBoundarySamples,
  slotIndexForSample,
  slotsOverlapping,
} from "../src/analysisWindow";
import type { SignalDataPayload } from "../src/types";

describe("analysis window helpers", () => {
  it("defaults long recordings to the first window", () => {
    const fs = 500;
    const nSamples = samplesForSeconds(ANALYSIS_WINDOW_SECONDS, fs) * 4;
    const window = clampAnalysisWindow(null, null, nSamples, fs);
    expect(window.startSample).toBe(0);
    expect(window.endSample).toBe(samplesForSeconds(ANALYSIS_WINDOW_SECONDS, fs));
  });

  it("keeps short recordings unwindowed", () => {
    expect(clampAnalysisWindow(0, 4000, 4000, 500)).toEqual({ startSample: 0, endSample: 4000 });
  });

  it("clamps a requested window to the recording and max length", () => {
    const fs = 500;
    const cap = samplesForSeconds(ANALYSIS_WINDOW_SECONDS, fs);
    const window = clampAnalysisWindow(90_000, 200_000, 100_000, fs);
    expect(window.endSample - window.startSample).toBe(cap);
    expect(window.startSample).toBeGreaterThanOrEqual(0);
    expect(window.endSample).toBeLessThanOrEqual(100_000);
  });

  it("places a sample on a grid line in the later slot", () => {
    const fs = 500;
    const span = samplesForSeconds(ANALYSIS_WINDOW_SECONDS, fs);
    expect(slotIndexForSample(span - 1, fs)).toBe(0);
    expect(slotIndexForSample(span, fs)).toBe(1);
    const nSamples = span * 4;
    expect(slotsOverlapping(span, span * 2, nSamples, fs)).toEqual([1]);
    const mid = Math.floor(span / 2);
    expect(slotsOverlapping(mid, mid + span, nSamples, fs)).toEqual([0, 1]);
    expect(slotBoundarySamples(3, fs)).toEqual([]);
    expect(slotBoundarySamples(nSamples, fs)[0]).toBe(span);
    expect(slotBoundarySamples(nSamples, fs)).not.toContain(0);
    expect(slotBoundarySamples(nSamples, fs)).not.toContain(nSamples);
  });

  it("slices payload samples for live plot preview", () => {
    const signal: SignalDataPayload = {
      signal_id: "x",
      source_kind: "builtin",
      label: "x",
      sampling_rate: 100,
      lead_order: ["II"],
      data: { II: [0, 1, 2, 3, 4, 5] },
      delineation: { II: { R_peaks: [2] } },
      heartbeat_boundaries: [3],
      n_samples: 6,
    };
    const sliced = sliceSignalForWindow(signal, 2, 5);
    expect(sliced.data.II).toEqual([2, 3, 4]);
    expect(sliced.delineation).toBeUndefined();
    expect(recordingSampleCount(signal)).toBe(6);
  });

  it("converts window-local samples to recording time", () => {
    expect(recordingTimeSeconds(0, 0, 500)).toBe(0);
    expect(recordingTimeSeconds(0, 5000, 500)).toBe(10);
    expect(recordingTimeSeconds(250, 5000, 500)).toBe(10.5);
  });

  it("maps a locked-X domain onto fractions of the analysis window", () => {
    expect(lockedXZoomFractions([0, 99], [0, 99])).toEqual({
      startFraction: 0,
      endFraction: 1,
    });
    const zoomed = lockedXZoomFractions([25, 50], [0, 100]);
    expect(zoomed.startFraction).toBeCloseTo(0.25);
    expect(zoomed.endFraction).toBeCloseTo(0.5);
  });

  it("keeps zoom position when remapping a domain onto a new window of the same length", () => {
    const remapped = remapDomainAcrossWindows([25, 50], [0, 100], [0, 100]);
    expect(remapped[0]).toBeCloseTo(25);
    expect(remapped[1]).toBeCloseTo(50);
  });

  it("builds an overview with a rolling average instead of picking every Nth sample", () => {
    const values = [0, 2, 4, 6, 8, 10, 12, 14];
    const points = rollingAverageOverview(values, 4);
    expect(points).toHaveLength(4);
    expect(points[0][1]).toBeCloseTo(1);
    expect(points[1][1]).toBeCloseTo(5);
    expect(points[2][1]).toBeCloseTo(9);
    expect(points[3][1]).toBeCloseTo(13);
    expect(rollingAverageOverview(values, 800)).toHaveLength(values.length);
  });
});
