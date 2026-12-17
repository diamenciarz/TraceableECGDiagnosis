import { describe, expect, it } from "vitest";

import {
  remapDelineationToStitch,
  remapSamplesToStitch,
  stitchBeatWaveform,
} from "../src/utils/stitchBeats";

describe("stitchBeatWaveform", () => {
  it("concatenates selected heartbeat intervals in ordinal order", () => {
    const values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const intervals: Array<[number, number]> = [
      [0, 3],
      [3, 6],
      [6, 9],
      [9, 12],
    ];
    const stitched = stitchBeatWaveform("II", values, intervals, [2, 0]);
    expect(stitched).not.toBeNull();
    expect(stitched?.values).toEqual([0, 1, 2, 6, 7, 8]);
    expect(stitched?.segments.map((segment) => segment.ordinal)).toEqual([0, 2]);
    expect(stitched?.seamSamples).toEqual([3]);
    expect(stitched?.tickLabels.map((tick) => tick.label)).toEqual(["0", "2"]);
  });

  it("returns null when no intervals match", () => {
    expect(stitchBeatWaveform("II", [0, 1, 2], [[0, 3]], [8])).toBeNull();
  });
});

describe("remapSamplesToStitch", () => {
  it("maps source samples into concatenated coordinates", () => {
    const stitched = stitchBeatWaveform(
      "II",
      [0, 1, 2, 3, 4, 5, 6, 7, 8],
      [[0, 3], [3, 6], [6, 9]],
      [0, 2],
    );
    expect(stitched).not.toBeNull();
    expect(remapSamplesToStitch([1, 7], stitched!.segments, 9)).toEqual([1, 4]);
    const remapped = remapDelineationToStitch(
      { R_peaks: [1, 7] },
      stitched!.segments,
      9,
    );
    expect(remapped.R_peaks).toEqual([1, 4]);
  });
});
