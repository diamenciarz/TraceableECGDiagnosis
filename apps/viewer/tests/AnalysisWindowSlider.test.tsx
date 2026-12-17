import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AnalysisWindowSlider } from "../src/components/signal/AnalysisWindowSlider";
import { samplesForSeconds } from "../src/analysisWindow";

describe("AnalysisWindowSlider", () => {
  afterEach(() => {
    cleanup();
  });

  it("stays visible when the recording fits in one analysis window but does not slide", () => {
    const onCommit = vi.fn();
    render(
      <AnalysisWindowSlider
        overview={[0, 1, 2]}
        nSamples={3}
        samplingRate={500}
        windowStart={0}
        windowEnd={3}
        lockedZoom={{ startFraction: 0.2, endFraction: 0.8 }}
        onWindowChange={vi.fn()}
        onWindowCommit={onCommit}
      />,
    );

    expect(screen.getByTestId("signal-analysis-window")).toBeInTheDocument();
    expect(screen.getByTestId("signal-analysis-window-track")).toHaveClass("is-fixed");
    expect(screen.queryByTestId("signal-analysis-window-slot-0")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-analysis-window-zoom")).toBeInTheDocument();

    fireEvent.pointerDown(screen.getByTestId("signal-analysis-window-track"), { clientX: 40, pointerId: 1 });
    fireEvent.pointerUp(screen.getByTestId("signal-analysis-window-track"), { clientX: 80, pointerId: 1 });
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("moves the brush and commits on pointer up", () => {
    const onChange = vi.fn();
    const onCommit = vi.fn();
    const fs = 500;
    const nSamples = samplesForSeconds(60, fs);
    const windowLen = samplesForSeconds(30, fs);

    render(
      <AnalysisWindowSlider
        overview={Array.from({ length: 200 }, (_, index) => index)}
        nSamples={nSamples}
        samplingRate={fs}
        windowStart={0}
        windowEnd={windowLen}
        onWindowChange={onChange}
        onWindowCommit={onCommit}
      />,
    );

    expect(screen.getByTestId("signal-analysis-window")).toHaveTextContent("0.0–30.0 s of 60.0 s");
    expect(screen.getByTestId(`signal-analysis-window-slot-${samplesForSeconds(10, fs)}`)).toBeInTheDocument();

    const rectSpy = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 200,
      bottom: 48,
      width: 200,
      height: 48,
      toJSON: () => ({}),
    });

    const track = screen.getByTestId("signal-analysis-window-track");
    fireEvent.pointerDown(track, { clientX: 150, pointerId: 1 });
    fireEvent.pointerMove(track, { clientX: 160, pointerId: 1 });
    expect(onChange).not.toHaveBeenCalled();
    expect(onCommit).not.toHaveBeenCalled();

    fireEvent.pointerUp(track, { clientX: 160, pointerId: 1 });

    expect(onChange).not.toHaveBeenCalled();
    expect(onCommit).toHaveBeenCalled();
    expect(screen.getByTestId("signal-analysis-window-brush")).toBeInTheDocument();
    rectSpy.mockRestore();
  });

  it("toggles Follow live and turns it off when the user moves the window", () => {
    const onFollow = vi.fn();
    const onCommit = vi.fn();
    const fs = 500;
    const nSamples = samplesForSeconds(60, fs);
    const windowLen = samplesForSeconds(30, fs);
    render(
      <AnalysisWindowSlider
        overview={Array.from({ length: 40 }, (_, index) => index)}
        nSamples={nSamples}
        samplingRate={fs}
        windowStart={0}
        windowEnd={windowLen}
        live
        followLive
        tokensUsed={12}
        onFollowLiveChange={onFollow}
        onWindowCommit={onCommit}
      />,
    );

    const follow = screen.getByTestId("signal-follow-live");
    expect(follow).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("signal-live-tokens")).toHaveTextContent("12 tokens");
    fireEvent.click(follow);
    expect(onFollow).toHaveBeenCalledWith(false);

    const rectSpy = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 200,
      bottom: 48,
      width: 200,
      height: 48,
      toJSON: () => ({}),
    });
    const track = screen.getByTestId("signal-analysis-window-track");
    fireEvent.pointerDown(track, { clientX: 150, pointerId: 1 });
    fireEvent.pointerUp(track, { clientX: 160, pointerId: 1 });
    expect(onFollow).toHaveBeenCalledWith(false);
    expect(onCommit).toHaveBeenCalled();
    rectSpy.mockRestore();
  });

  it("renders green cache underlines for cached sample ranges", () => {
    const fs = 500;
    const nSamples = samplesForSeconds(60, fs);
    const windowLen = samplesForSeconds(15, fs);

    render(
      <AnalysisWindowSlider
        overview={Array.from({ length: 200 }, (_, index) => index)}
        nSamples={nSamples}
        samplingRate={fs}
        windowStart={0}
        windowEnd={windowLen}
        cachedRanges={[
          { start_sample: 0, end_sample: windowLen },
          { start_sample: windowLen * 2, end_sample: windowLen * 3 },
        ]}
        onWindowCommit={vi.fn()}
      />,
    );

    expect(screen.getByTestId("signal-analysis-window-cache")).toBeInTheDocument();
    expect(screen.getByTestId(`signal-analysis-window-cache-seg-0-${windowLen}`)).toBeInTheDocument();
    expect(
      screen.getByTestId(`signal-analysis-window-cache-seg-${windowLen * 2}-${windowLen * 3}`),
    ).toBeInTheDocument();
  });

  it("draws a zoom zone inside the window brush from locked-X fractions", () => {
    const fs = 500;
    const nSamples = samplesForSeconds(60, fs);
    const windowLen = samplesForSeconds(15, fs);

    render(
      <AnalysisWindowSlider
        overview={Array.from({ length: 200 }, (_, index) => index)}
        nSamples={nSamples}
        samplingRate={fs}
        windowStart={0}
        windowEnd={windowLen}
        lockedZoom={{ startFraction: 0.25, endFraction: 0.5 }}
        onWindowCommit={vi.fn()}
      />,
    );

    const zone = screen.getByTestId("signal-analysis-window-zoom");
    expect(zone).toHaveStyle({ left: "25%", width: "25%" });
  });

  it("does not let the zoom strip drag when the plot is not zoomed in", () => {
    render(
      <AnalysisWindowSlider
        overview={[0, 1, 2]}
        nSamples={3}
        samplingRate={500}
        windowStart={0}
        windowEnd={3}
        lockedZoom={{ startFraction: 0, endFraction: 1 }}
        onZoomPan={vi.fn()}
        onWindowCommit={vi.fn()}
      />,
    );

    expect(screen.getByTestId("signal-analysis-window-zoom")).not.toHaveClass("is-draggable");
  });

  it("pans the plot camera while dragging the zoom strip", () => {
    const onZoomPan = vi.fn();
    const onCommit = vi.fn();
    const fs = 500;
    const nSamples = samplesForSeconds(60, fs);
    const windowLen = samplesForSeconds(15, fs);

    render(
      <AnalysisWindowSlider
        overview={Array.from({ length: 200 }, (_, index) => index)}
        nSamples={nSamples}
        samplingRate={fs}
        windowStart={0}
        windowEnd={windowLen}
        lockedZoom={{ startFraction: 0.25, endFraction: 0.5 }}
        onZoomPan={onZoomPan}
        onWindowCommit={onCommit}
      />,
    );

    const rectSpy = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 200,
      bottom: 48,
      width: 200,
      height: 48,
      toJSON: () => ({}),
    });

    const zone = screen.getByTestId("signal-analysis-window-zoom");
    expect(zone).toHaveClass("is-draggable");

    fireEvent.mouseDown(zone, { clientX: 50, button: 0, buttons: 1 });
    fireEvent.mouseMove(zone, { clientX: 70, buttons: 1 });
    expect(onCommit).not.toHaveBeenCalled();
    expect(onZoomPan).toHaveBeenCalled();
    const first = onZoomPan.mock.calls[0]?.[0] as { startFraction: number; endFraction: number };
    expect(first.endFraction - first.startFraction).toBeCloseTo(0.25, 5);
    expect(first.startFraction).toBeCloseTo(0.35, 5);

    fireEvent.mouseUp(zone, { clientX: 90, button: 0 });
    expect(onZoomPan.mock.calls.length).toBeGreaterThan(1);
    const last = onZoomPan.mock.calls.at(-1)?.[0] as { startFraction: number; endFraction: number };
    expect(last.startFraction).toBeCloseTo(0.45, 5);
    expect(onCommit).not.toHaveBeenCalled();
    rectSpy.mockRestore();
  });

  it("shows a tooltip with the region name on hover", () => {
    const fs = 500;
    const nSamples = samplesForSeconds(60, fs);
    const windowLen = samplesForSeconds(15, fs);

    render(
      <AnalysisWindowSlider
        overview={Array.from({ length: 200 }, (_, index) => index)}
        nSamples={nSamples}
        samplingRate={fs}
        windowStart={0}
        windowEnd={windowLen}
        regions={[
          {
            id: "inflation",
            label: "balloon inflation",
            start_sample: 0,
            end_sample: nSamples / 2,
            color: "#c0392b",
          },
        ]}
        onWindowCommit={vi.fn()}
      />,
    );

    const region = screen.getByTestId("signal-analysis-window-region-inflation");
    fireEvent.mouseEnter(region, { clientX: 40, clientY: 20 });
    expect(screen.getByTestId("signal-analysis-window-tooltip")).toHaveTextContent("balloon inflation");
    fireEvent.mouseLeave(region);
    expect(screen.queryByTestId("signal-analysis-window-tooltip")).not.toBeInTheDocument();
  });
});
