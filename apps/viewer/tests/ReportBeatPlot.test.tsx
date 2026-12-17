import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ReportBeatPlot } from "../src/components/signal/ReportBeatPlot";
import type { LeadViewportCommand } from "../src/components/signal/LeadPlot";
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

const signalFixture: SignalDataPayload = {
  signal_id: "signal-1",
  source_kind: "builtin",
  label: "Fixture",
  sampling_rate: 100,
  lead_order: ["II"],
  data: {
    II: Array.from({ length: 12 }, (_, index) => index),
  },
};

function mockSvgGeometry(svg: Element, width: number, height: number) {
  const element = svg as SVGSVGElement;
  Object.defineProperty(element, "viewBox", {
    configurable: true,
    value: { baseVal: { width, height } },
  });
  vi.spyOn(element, "getBoundingClientRect").mockReturnValue({
    x: 0,
    y: 0,
    left: 0,
    top: 0,
    right: width,
    bottom: height,
    width,
    height,
    toJSON: () => ({}),
  });
}

function movePointer(clientX: number, clientY: number) {
  act(() => {
    window.dispatchEvent(new PointerEvent("pointermove", {
      bubbles: true,
      clientX,
      clientY,
      pointerId: 1,
    }));
  });
}

function releasePointer(clientX: number, clientY: number) {
  act(() => {
    window.dispatchEvent(new PointerEvent("pointerup", {
      bubbles: true,
      clientX,
      clientY,
      pointerId: 1,
    }));
  });
}

function renderPlot(signal: SignalDataPayload = signalFixture) {
  return render(
    <ReportBeatPlot
      lead="II"
      beats={[0, 2]}
      signal={signal}
      heartbeatIntervals={[
        [0, 3],
        [3, 6],
        [6, 9],
        [9, 12],
      ]}
      follow={DEFAULT_SIGNAL_PLOT_FOLLOW}
    />,
  );
}

describe("ReportBeatPlot zoom overlay", () => {
  it("shades outside a horizontal zoom the same way as signal plots", () => {
    renderPlot();
    const svg = screen.getByTestId("report-beat-plot-svg-II");
    mockSvgGeometry(svg, 520, 243);

    fireEvent.pointerDown(svg, { button: 0, clientX: 80, clientY: 80, pointerId: 1 });
    movePointer(180, 82);

    const overlay = screen.getByTestId("signal-zoom-overlay");
    expect(overlay).toHaveAttribute("data-zoom-mode", "x");
    expect(overlay.querySelectorAll(".signal-zoom-mask")).toHaveLength(2);
    expect(overlay.querySelector(".signal-zoom-box")).toBeNull();
  });

  it("shades outside a vertical zoom", () => {
    renderPlot();
    const svg = screen.getByTestId("report-beat-plot-svg-II");
    mockSvgGeometry(svg, 520, 243);

    fireEvent.pointerDown(svg, { button: 0, clientX: 120, clientY: 40, pointerId: 1 });
    movePointer(122, 140);

    expect(screen.getByTestId("signal-zoom-overlay")).toHaveAttribute("data-zoom-mode", "y");
  });

  it("shades only outside a diagonal zoom and draws an unfilled frame", () => {
    renderPlot();
    const svg = screen.getByTestId("report-beat-plot-svg-II");
    mockSvgGeometry(svg, 520, 243);

    fireEvent.pointerDown(svg, { button: 0, clientX: 80, clientY: 40, pointerId: 1 });
    movePointer(180, 140);

    const overlay = screen.getByTestId("signal-zoom-overlay");
    expect(overlay).toHaveAttribute("data-zoom-mode", "xy");
    expect(overlay.querySelectorAll(".signal-zoom-mask")).toHaveLength(4);
    const frame = overlay.querySelector("rect.signal-zoom-guide");
    expect(frame).not.toBeNull();
    expect(frame).toHaveAttribute("fill", "none");
    expect(overlay.querySelector(".signal-zoom-box")).toBeNull();
  });
});

describe("ReportBeatPlot ground truth and pan", () => {
  it("colors ground-truth markers by delineation group like the main plots", () => {
    renderPlot({
      ...signalFixture,
      labels: {
        diagnoses: [],
        regions: [],
        events: [],
        territories: [],
        delineation: {
          II: {
            P_peaks: [1],
            R_peaks: [7],
            T_peaks: [8],
          },
        },
      },
    });

    expect(screen.getByTestId("report-gt-delineation-II-P_peaks-1")).toHaveAttribute("data-delineation-group", "P");
    expect(screen.getByTestId("report-gt-delineation-II-P_peaks-1")).toHaveStyle({ color: "#1874cd" });
    expect(screen.getByTestId("report-gt-delineation-II-R_peaks-4")).toHaveAttribute("data-delineation-group", "QRS");
    expect(screen.getByTestId("report-gt-delineation-II-R_peaks-4")).toHaveStyle({ color: "#dc2626" });
    expect(screen.getByTestId("report-gt-delineation-II-T_peaks-5")).toHaveAttribute("data-delineation-group", "T");
    expect(screen.getByTestId("report-gt-delineation-II-T_peaks-5")).toHaveStyle({ color: "#f97316" });
  });

  it("hides ground-truth markers when hideGroundTruth is set", () => {
    render(
      <ReportBeatPlot
        lead="II"
        beats={[0, 2]}
        signal={{
          ...signalFixture,
          labels: {
            diagnoses: [],
            regions: [],
            events: [],
            territories: [],
            delineation: {
              II: {
                P_peaks: [1],
                R_peaks: [7],
                T_peaks: [8],
              },
            },
          },
        }}
        heartbeatIntervals={[
          [0, 3],
          [3, 6],
          [6, 9],
          [9, 12],
        ]}
        follow={DEFAULT_SIGNAL_PLOT_FOLLOW}
        hideGroundTruth
      />,
    );

    expect(screen.queryByTestId("report-gt-delineation-II-P_peaks-1")).not.toBeInTheDocument();
    expect(screen.queryByTestId("report-gt-delineation-II-R_peaks-4")).not.toBeInTheDocument();
    expect(screen.queryByTestId("report-gt-delineation-II-T_peaks-5")).not.toBeInTheDocument();
  });

  it("pans the waveform while the pointer moves", () => {
    renderPlot();
    const svg = screen.getByTestId("report-beat-plot-svg-II");
    mockSvgGeometry(svg, 520, 243);
    const wave = screen.getByTestId("report-beat-wave-II");

    fireEvent.pointerDown(svg, { button: 0, clientX: 80, clientY: 80, pointerId: 1 });
    movePointer(220, 80);
    releasePointer(220, 80);
    const zoomed = wave.getAttribute("d");

    fireEvent.pointerDown(svg, { button: 0, clientX: 160, clientY: 80, pointerId: 1, shiftKey: true });
    movePointer(260, 80);

    expect(wave.getAttribute("d")).not.toEqual(zoomed);
    expect(screen.queryByTestId("signal-zoom-overlay")).toBeNull();
  });
});

describe("ReportBeatPlot shared lead plot", () => {
  it("zooms, translates, and resets from viewportCommand without axis-lock controls", () => {
    vi.useFakeTimers();
    const intervals: Array<[number, number]> = [[0, 3], [3, 6], [6, 9], [9, 12]];
    const props = {
      lead: "II",
      beats: [0, 2],
      signal: signalFixture,
      heartbeatIntervals: intervals,
      follow: DEFAULT_SIGNAL_PLOT_FOLLOW,
    };
    const { rerender } = render(<ReportBeatPlot {...props} viewportCommand={null} />);
    const svg = screen.getByTestId("report-beat-plot-svg-II");
    expect(svg).toHaveAttribute("data-x-domain", "0,5");
    expect(screen.queryByRole("button", { name: /Toggle X lock/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /Toggle Y lock/ })).toBeNull();

    mockSvgGeometry(svg, 520, 243);
    fireEvent.click(svg, { button: 0, clientX: 80, clientY: 80, detail: 1 });
    act(() => {
      vi.advanceTimersByTime(300);
    });
    const controls = screen.getByTestId("signal-plot-controls-tooltip");
    expect(controls).toHaveTextContent("Drag horizontally — zoom time");
    expect(controls).toHaveTextContent("Double-click — reset view");
    expect(controls).not.toHaveTextContent("X / Y buttons");

    const zoom: LeadViewportCommand = { token: 1, op: "zoom", xDomain: [1, 2] };
    rerender(<ReportBeatPlot {...props} viewportCommand={zoom} />);
    expect(screen.getByTestId("report-beat-plot-svg-II")).toHaveAttribute("data-x-domain", "1,2");

    const ignored: LeadViewportCommand = { token: 2, op: "zoom", lead: "V1", xDomain: [0, 1] };
    rerender(<ReportBeatPlot {...props} viewportCommand={ignored} />);
    expect(screen.getByTestId("report-beat-plot-svg-II")).toHaveAttribute("data-x-domain", "1,2");

    const translate: LeadViewportCommand = { token: 3, op: "translate", dx: 1 };
    rerender(<ReportBeatPlot {...props} viewportCommand={translate} />);
    expect(screen.getByTestId("report-beat-plot-svg-II")).toHaveAttribute("data-x-domain", "2,3");

    const reset: LeadViewportCommand = { token: 4, op: "reset" };
    rerender(<ReportBeatPlot {...props} viewportCommand={reset} />);
    expect(screen.getByTestId("report-beat-plot-svg-II")).toHaveAttribute("data-x-domain", "0,5");
  });

  it("remaps heartbeat overlays onto the stitched beats and sorts STE with delineation", () => {
    vi.useFakeTimers();
    const longSignal: SignalDataPayload = {
      ...signalFixture,
      data: { II: Array.from({ length: 400 }, (_, index) => index / 100) },
      delineation: { II: { P_peaks: [18], T_peaks: [22] } },
    };
    render(
      <ReportBeatPlot
        lead="II"
        beats={[0, 2]}
        signal={longSignal}
        heartbeatIntervals={[[0, 100], [100, 200], [200, 300], [300, 400]]}
        follow={DEFAULT_SIGNAL_PLOT_FOLLOW}
        heartbeatFills={[{ start: 200, end: 300, present: true, status: "used" }]}
        indexGuides={[{ sample: 150, status: "used" }, { sample: 20, status: "used" }]}
        steArrows={[{ sample: 20, value: 0.15 }]}
      />,
    );

    expect(screen.getByTestId("signal-heartbeat-fill-II-used-100")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-index-hover-guide-II-150")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-index-hover-guide-II-20")).toBeInTheDocument();

    const svg = screen.getByTestId("report-beat-plot-svg-II");
    mockSvgGeometry(svg, 520, 243);
    fireEvent.mouseMove(svg, { clientX: 87, clientY: 80 });
    act(() => {
      vi.advanceTimersByTime(1);
    });

    const rowOrder = [...screen.getByTestId("signal-hover-tooltip-markers-II").querySelectorAll(".signal-hover-tooltip-marker-row")]
      .map((element) => element.getAttribute("data-testid"));
    expect(rowOrder).toEqual([
      "signal-hover-tooltip-marker-II-P_peaks",
      "signal-hover-tooltip-ste-II-20",
      "signal-hover-tooltip-marker-II-T_peaks",
    ]);
  });

  it("draws the main plot STE bars and duration brackets, and hides them together", () => {
    const intervals: Array<[number, number]> = [[0, 3], [3, 6], [6, 9], [9, 12]];
    const hover = {
      lead: "II",
      points: [1],
      ranges: [[0, 2]] as [number, number][],
      delineation_features: ["R_offsets"],
      range_markers: [{ start: 0, end: 2, depth: 0 }],
      ste_arrows: [{ sample: 1, value: 0.2 }, { sample: 4, value: 0.1 }],
    };
    const props = {
      lead: "II",
      beats: [0, 2],
      signal: signalFixture,
      heartbeatIntervals: intervals,
      follow: DEFAULT_SIGNAL_PLOT_FOLLOW,
    };
    const { rerender } = render(
      <ReportBeatPlot
        {...props}
        interactionHoverOverlays={[hover]}
        interactionPinnedOverlays={[{
          lead: "II",
          points: [1],
          ranges: [[0, 2]],
          delineation_features: ["R_offsets"],
          range_markers: [{ start: 0, end: 2, depth: 0 }],
          ste_arrows: [{ sample: 1, value: 0.2 }],
        }]}
      />,
    );

    expect(screen.getByTestId("signal-ste-bar-II-1")).toHaveClass("signal-ste-bar--up");
    expect(screen.queryByTestId("signal-ste-bar-II-4")).not.toBeInTheDocument();
    const bracket = screen.getByTestId("signal-range-bracket-active-II-0");
    expect(bracket).toHaveClass("signal-range-trace-pinned");
    expect(bracket).toHaveAttribute("data-range-start", "0");
    expect(bracket).toHaveAttribute("data-range-end", "2");

    rerender(
      <ReportBeatPlot
        {...props}
        interactionHoverOverlays={[{
          ...hover,
          delineation_features: [],
        }]}
      />,
    );
    expect(screen.getByTestId("signal-ste-bar-II-1")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-range-bracket-active-II-0")).not.toBeInTheDocument();

    rerender(
      <ReportBeatPlot
        {...props}
        interactionHoverOverlays={[{
          lead: "V2",
          points: [1],
          ranges: [[0, 2]],
          delineation_features: ["R_offsets"],
          range_markers: [{ start: 0, end: 2, depth: 0 }],
          ste_arrows: [{ sample: 1, value: 0.2 }],
        }, {
          lead: "II",
          points: [],
          ranges: [[3, 5]],
          delineation_features: ["R_offsets"],
          range_markers: [{ start: 3, end: 5, depth: 0 }],
          ste_arrows: [],
        }]}
      />,
    );
    expect(screen.queryByTestId("signal-ste-bar-II-1")).not.toBeInTheDocument();
    expect(screen.queryByTestId(/signal-range-bracket-active-II/)).not.toBeInTheDocument();

    rerender(<ReportBeatPlot {...props} />);
    expect(screen.queryByTestId("signal-ste-bar-II-1")).not.toBeInTheDocument();
    expect(screen.queryByTestId(/signal-range-bracket-active-II/)).not.toBeInTheDocument();
  });

  it("draws heartbeat fills, index guides, and delineation focus from the same overlays as the main plot", () => {
    const intervals: Array<[number, number]> = [[0, 3], [3, 6], [6, 9], [9, 12]];
    const props = {
      lead: "II",
      beats: [0, 2],
      signal: {
        ...signalFixture,
        delineation: {
          II: {
            R_onsets: [1, 7],
            R_peaks: [2],
            R_offsets: [8],
          },
        },
      },
      heartbeatIntervals: intervals,
      follow: DEFAULT_SIGNAL_PLOT_FOLLOW,
    };
    const { rerender } = render(
      <ReportBeatPlot
        {...props}
        interactionHoverOverlays={[{
          lead: "II",
          points: [1],
          ranges: [[0, 2]],
          delineation_features: ["R_onsets"],
        }]}
        interactionPinnedOverlays={[{
          lead: "II",
          points: [7],
          ranges: [[6, 8]],
          delineation_features: ["R_onsets"],
        }]}
        indexGuideOverlays={[{
          lead: "II",
          points: [],
          ranges: [],
          index_guides: [
            { sample: 1, status: "used" },
            { sample: 4, status: "unused" },
            { sample: 7, status: "unused" },
          ],
          heartbeat_fills: [
            { start: 0, end: 3, present: true, status: "used" },
            { start: 3, end: 6, present: false, status: "unused" },
            { start: 6, end: 9, present: false, status: "missing" },
          ],
        }]}
      />,
    );

    expect(screen.getByTestId("signal-heartbeat-fill-II-used-0")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-heartbeat-fill-II-unused-3")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-fill-II-missing-3")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-missing-II-3")).toHaveTextContent("?");
    expect(screen.getByTestId("signal-index-hover-guide-II-1")).not.toHaveClass("is-unused");
    expect(screen.getByTestId("signal-index-hover-guide-II-4")).toHaveClass("is-unused");
    expect(screen.getByTestId("report-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-aligned", "true");
    expect(screen.getByTestId("report-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-tone", "hover");
    expect(screen.getByTestId("report-delineation-II-R_onsets-4")).toHaveAttribute("data-trace-aligned", "true");
    expect(screen.getByTestId("report-delineation-II-R_onsets-4")).toHaveAttribute("data-trace-tone", "pinned");
    expect(screen.getByTestId("report-delineation-II-R_peaks-2")).toHaveAttribute("data-trace-aligned", "false");

    rerender(<ReportBeatPlot {...props} />);
    expect(screen.queryByTestId("signal-heartbeat-fill-II-used-0")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-index-hover-guide-II-1")).not.toBeInTheDocument();
    expect(screen.getByTestId("report-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("report-delineation-II-R_onsets-4")).toHaveAttribute("data-trace-aligned", "false");
  });
});

