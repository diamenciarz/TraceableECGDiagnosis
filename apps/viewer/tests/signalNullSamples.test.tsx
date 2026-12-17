import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { AnalysisWindowSlider } from "../src/components/signal/AnalysisWindowSlider";
import { ReportBeatPlot } from "../src/components/signal/ReportBeatPlot";
import { SignalPlots } from "../src/components/signal/SignalPlots";
import { DEFAULT_SIGNAL_PLOT_FOLLOW, type SignalDataPayload } from "../src/types";

class ResizeObserverMock {
  observe() {}
  disconnect() {}
  unobserve() {}
}

Object.defineProperty(globalThis, "ResizeObserver", {
  writable: true,
  configurable: true,
  value: ResizeObserverMock,
});

afterEach(() => {
  cleanup();
});

function signalWith(lead: string, samples: Array<number | null>): SignalDataPayload {
  return {
    signal_id: "dataset:tiny/nanwave",
    source_kind: "builtin",
    label: "nanwave",
    sampling_rate: 250,
    lead_order: [lead],
    data: { [lead]: samples },
    n_samples: samples.length,
  };
}

function wavePath(): string {
  return document.querySelector(".signal-wave")?.getAttribute("d") ?? "";
}

function yDomain(testId: string): [number, number] {
  const raw = screen.getByTestId(testId).getAttribute("data-y-domain") ?? "";
  const [low, high] = raw.split(",").map(Number);
  return [low, high];
}

describe("null signal samples", () => {
  it("lifts the pen in SignalPlots when a sample is null", () => {
    render(
      <SignalPlots
        signal={signalWith("III", [0.5, null, 1, Number.POSITIVE_INFINITY, -0.25])}
      />,
    );
    const path = wavePath();
    expect(path).not.toMatch(/NaN|Infinity/);
    expect(path.match(/M/g)?.length).toBe(3);
  });

  it("lifts the pen in SignalPlots when a downsampled stride contains NaN", () => {
    const samples = Array.from({ length: 16001 }, () => 0.2);
    samples[8000] = Number.NaN;
    render(<SignalPlots signal={signalWith("III", samples)} />);
    const path = wavePath();
    expect(path).not.toMatch(/NaN|Infinity/);
    expect(path.match(/M/g)?.length).toBe(2);
  });

  it("scales SignalPlots from finite samples when a lead contains null", () => {
    render(
      <SignalPlots
        signal={signalWith("III", [0.2, null, 1, Number.NEGATIVE_INFINITY])}
      />,
    );
    const [low, high] = yDomain("signal-lead-svg");
    expect(Number.isFinite(low)).toBe(true);
    expect(Number.isFinite(high)).toBe(true);
    expect(low).toBeCloseTo(0.12);
    expect(high).toBeCloseTo(1.08);
  });

  it("keeps a finite scale when a lead is all null", () => {
    render(<SignalPlots signal={signalWith("III", [null, null, null, null])} />);
    const [low, high] = yDomain("signal-lead-svg");
    expect(Number.isFinite(low)).toBe(true);
    expect(Number.isFinite(high)).toBe(true);
    expect(low).toBeCloseTo(-1.2);
    expect(high).toBeCloseTo(1.2);
    expect(wavePath()).not.toMatch(/NaN|Infinity/);
  });

  it("lifts the pen in ReportBeatPlot when a beat contains null", () => {
    render(
      <ReportBeatPlot
        lead="III"
        beats={[0]}
        signal={signalWith("III", [0.1, null, 0.4])}
        heartbeatIntervals={[[0, 3]]}
        follow={DEFAULT_SIGNAL_PLOT_FOLLOW}
      />,
    );
    const path = wavePath();
    expect(path).not.toMatch(/NaN|Infinity/);
    expect(path.match(/M/g)?.length).toBe(2);
  });

  it("does not scale a beat down to a null sample", () => {
    render(
      <ReportBeatPlot
        lead="III"
        beats={[0]}
        signal={signalWith("III", [0.1, null, 0.4])}
        heartbeatIntervals={[[0, 3]]}
        follow={DEFAULT_SIGNAL_PLOT_FOLLOW}
      />,
    );
    const [low, high] = yDomain("report-beat-plot-svg-III");
    expect(Number.isFinite(low)).toBe(true);
    expect(Number.isFinite(high)).toBe(true);
    expect(low).toBeGreaterThan(0);
    expect(high).toBeLessThan(0.5);
  });

  it("breaks the overview sparkline where a sample is null", () => {
    const view = render(
      <AnalysisWindowSlider
        overview={[0, 1, null, 1, 0]}
        nSamples={5}
        samplingRate={250}
        windowStart={0}
        windowEnd={5}
        onWindowCommit={() => {}}
      />,
    );
    const path = view.container.querySelector("path")?.getAttribute("d") ?? "";
    expect(path).not.toMatch(/NaN/);
    expect(path.match(/M/g)?.length).toBe(2);
  });

  it("breaks the overview where an averaged bucket is null", () => {
    const overview: Array<number | null> = Array.from({ length: 1600 }, () => 1);
    overview[1] = null;
    overview[800] = null;
    overview[801] = null;
    const view = render(
      <AnalysisWindowSlider
        overview={overview}
        nSamples={1600}
        samplingRate={250}
        windowStart={0}
        windowEnd={1600}
        onWindowCommit={() => {}}
      />,
    );
    const path = view.container.querySelector("path")?.getAttribute("d") ?? "";
    expect(path).not.toMatch(/NaN/);
    expect(path.match(/M/g)?.length).toBe(2);
    const heights = [...path.matchAll(/[ML] [\d.]+ ([\d.]+)/g)].map((match) => match[1]);
    expect(heights.length).toBeGreaterThan(2);
    expect(new Set(heights).size).toBe(1);
  });
});
