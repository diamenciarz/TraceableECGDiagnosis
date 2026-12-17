import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { scaleLinear } from "d3";

import {
  SignalPlots,
  DEFAULT_SIGNAL_CHART_HEIGHT,
  __ecgPaperGrid,
  __signalPlotViewTransform,
  __svgGlyphInverseScaleX,
  __signalPlotYDomainUtils,
  ECG_PAPER_MAJOR_MV,
  ECG_PAPER_MAJOR_SECONDS,
  ECG_PAPER_MINOR_MV,
  ECG_PAPER_MINOR_SECONDS,
  steArrowVoltages,
  steBarPath,
} from "../src/components/signal/SignalPlots";
import { DELINEATION_MARKER_SIZE } from "../src/components/signal/signalIconScale";
import { ReportBeatPlot } from "../src/components/signal/ReportBeatPlot";
import { DEFAULT_SIGNAL_PLOT_FOLLOW, type AnnotationsPayload, type SignalDataPayload } from "../src/types";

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
  vi.useRealTimers();
});

function mockPlotGeometry(svg: Element, width: number, height: number) {
  Object.defineProperty(svg, "viewBox", {
    configurable: true,
    value: { baseVal: { width, height } },
  });
  vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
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

const signalFixture: SignalDataPayload = {
  signal_id: "signal-1",
  source_kind: "builtin",
  label: "Fixture Signal",
  sampling_rate: 100,
  lead_order: ["II"],
  data: {
    II: [0, 1, 2, 3, 4, 5],
  },
};

describe("SignalPlots loading", () => {
  it("shows a loading bar when the plots are empty and loading", () => {
    render(
      <SignalPlots
        signal={null}
        loading
      />,
    );

    expect(screen.getByTestId("signal-plots-loading")).toBeInTheDocument();
    expect(screen.getByText("Loading signal plots")).toBeInTheDocument();
    expect(screen.queryByText("Select a signal to render strip plots.")).not.toBeInTheDocument();
  });

  it("keeps the empty prompt when not loading", () => {
    render(
      <SignalPlots
        signal={null}
      />,
    );

    expect(screen.getByText("Select a signal to render strip plots.")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-plots-loading")).not.toBeInTheDocument();
  });

  it("survives rerender when signal loads after starting without one", () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});

    const { rerender } = render(<SignalPlots signal={null} loading />);
    expect(screen.getByTestId("signal-plots-loading")).toBeInTheDocument();

    rerender(<SignalPlots signal={signalFixture} />);

    expect(screen.getByTestId("signal-plots-shell")).toBeInTheDocument();
    expect(screen.getByTestId("signal-lead-svg")).toBeInTheDocument();
    expect(consoleError.mock.calls.some((args) => (
      String(args[0]).includes("Rendered more hooks than during the previous render")
    ))).toBe(false);

    consoleError.mockRestore();
  });
});

describe("SignalPlots JSON labels", () => {
  const labeled: SignalDataPayload = {
    ...signalFixture,
    data: { II: Array.from({ length: 20 }, (_, index) => index) },
    labels: {
      dataset: "ludb",
      record_id: "1",
      diagnoses: [{ id: "brady", label: "Sinus bradycardia", group: "Rhythm" }],
      delineation: { II: { P_peaks: [1], R_peaks: [4], T_peaks: [8] } },
      regions: [
        { id: "all-leads", label: "balloon inflation", start_sample: 2, end_sample: 8, color: "#c0392b" },
        { id: "recovery", label: "balloon recovery", start_sample: 8, end_sample: 16, color: "#27ae60" },
        { id: "other-lead", label: "hidden", start_sample: 2, end_sample: 8, color: "#2980b9", leads: ["I"] },
      ],
      events: [{ id: "deflate", label: "balloon deflation", sample: 6, color: "#27ae60" }],
      territories: [{ id: "t1", artery: "RCA", leads: ["II", "III", "aVF"] }],
    },
  };

  it("renders diagnoses, regions, events, GT markers, and territory chips", () => {
    render(<SignalPlots signal={labeled} />);
    expect(screen.queryByTestId("signal-labels-identity")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-subject")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-labels-subject-id")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-labels-identity")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-labels-diagnosis-brady")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-show-diagnoses"));
    expect(screen.getByTestId("signal-labels-diagnosis-brady")).toHaveTextContent("Rhythm: Sinus bradycardia");
    expect(screen.getByTestId("signal-region-II-all-leads")).toBeInTheDocument();
    expect(screen.getByTestId("signal-region-II-recovery")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-region-II-other-lead")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-event-II-deflate")).toBeInTheDocument();
    const boundary = screen.getByTestId("signal-region-boundary-II-all-leads-recovery");
    expect(boundary).toHaveTextContent("balloon inflation");
    expect(boundary).toHaveTextContent("|");
    expect(boundary).toHaveTextContent("balloon recovery");
    expect(boundary.querySelector(".signal-region-boundary-label-left")).toHaveAttribute("fill", "#6f2119");
    expect(boundary.querySelector(".signal-region-boundary-label-right")).toHaveAttribute("fill", "#176538");
    expect(screen.getByTestId("signal-gt-delineation-II-P_peaks-1")).toHaveAttribute("data-delineation-group", "P");
    expect(screen.getByTestId("signal-gt-delineation-II-P_peaks-1")).toHaveStyle({ color: "#1874cd" });
    expect(screen.getByTestId("signal-gt-delineation-II-R_peaks-4")).toHaveAttribute("data-delineation-group", "QRS");
    expect(screen.getByTestId("signal-gt-delineation-II-R_peaks-4")).toHaveStyle({ color: "#dc2626" });
    expect(screen.getByTestId("signal-gt-delineation-II-T_peaks-8")).toHaveAttribute("data-delineation-group", "T");
    expect(screen.getByTestId("signal-gt-delineation-II-T_peaks-8")).toHaveStyle({ color: "#f97316" });
    expect(screen.getByTestId("signal-lead-territory-II-t1")).toHaveTextContent("RCA");
    expect(screen.getByTestId("signal-labels-territory-t1")).toHaveTextContent("RCA \u2192 II, III, aVF");
  });

  it("toggles each label category off", () => {
    render(<SignalPlots signal={labeled} />);
    fireEvent.click(screen.getByTestId("signal-show-regions"));
    expect(screen.queryByTestId("signal-region-II-all-leads")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-region-boundary-II-all-leads-recovery")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-show-events"));
    expect(screen.queryByTestId("signal-event-II-deflate")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-show-gt-delineation"));
    expect(screen.queryByTestId("signal-gt-delineation-II-R_peaks-4")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-labels-diagnosis-brady")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-show-diagnoses"));
    expect(screen.getByTestId("signal-labels-diagnosis-brady")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-show-diagnoses"));
    expect(screen.queryByTestId("signal-labels-diagnosis-brady")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-subject")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-show-territories"));
    expect(screen.queryByTestId("signal-lead-territory-II-t1")).not.toBeInTheDocument();
  });

  it("hides label-type buttons that are absent from the JSON", () => {
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          labels: {
            dataset: "ludb",
            record_id: "1",
            diagnoses: [{ id: "brady", label: "Sinus bradycardia" }],
            regions: [],
            events: [],
            territories: [],
          },
        }}
      />,
    );

    expect(screen.getByTestId("signal-show-diagnoses")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-subject")).not.toBeInTheDocument();
    expect(screen.queryByText("Patient")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-regions")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-events")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-territories")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-gt-delineation")).not.toBeInTheDocument();
  });

  it("hides the label strip, GT markers, and GT-only toggles when hideGroundTruth is set", () => {
    render(<SignalPlots signal={labeled} hideGroundTruth />);
    expect(screen.queryByTestId("signal-labels-strip")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-labels-diagnosis-brady")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-labels-territory-t1")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-gt-delineation-II-P_peaks-1")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-gt-delineation-II-R_peaks-4")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-region-II-all-leads")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-event-II-deflate")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-lead-territory-II-t1")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-gt-delineation")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-diagnoses")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-regions")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-events")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-territories")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-show-delineation")).toBeInTheDocument();
  });

  it("draws clinician annotation overlays even when hideGroundTruth is set", () => {
    const annotations: AnnotationsPayload = {
      schema: 1,
      diagnoses: [{ label: "chest pain on admission" }],
      events: [{ label: "blood test taken", sample: 4 }],
      ranges: [{ label: "patient laid down", start_sample: 2, end_sample: 8 }],
    };
    render(<SignalPlots signal={labeled} hideGroundTruth annotations={annotations} />);
    expect(screen.getByTestId("signal-region-II-ann-range-0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-event-II-ann-event-0")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-region-II-all-leads")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-event-II-deflate")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-regions")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-show-events")).not.toBeInTheDocument();
  });

  it("keeps clinician annotation overlays when GT region and event toggles are off", () => {
    const annotations: AnnotationsPayload = {
      schema: 1,
      diagnoses: [],
      events: [{ label: "blood test taken", sample: 4 }],
      ranges: [{ label: "patient laid down", start_sample: 2, end_sample: 8 }],
    };
    render(<SignalPlots signal={labeled} annotations={annotations} />);
    fireEvent.click(screen.getByTestId("signal-show-regions"));
    fireEvent.click(screen.getByTestId("signal-show-events"));
    expect(screen.queryByTestId("signal-region-II-all-leads")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-event-II-deflate")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-region-II-ann-range-0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-event-II-ann-event-0")).toBeInTheDocument();
  });

  it("shows the label strip, GT markers, and GT-only toggles when hideGroundTruth is off", () => {
    render(<SignalPlots signal={labeled} hideGroundTruth={false} />);
    expect(screen.getByTestId("signal-show-gt-delineation")).toBeInTheDocument();
    expect(screen.getByTestId("signal-gt-delineation-II-R_peaks-4")).toBeInTheDocument();
    expect(screen.getByTestId("signal-labels-territory-t1")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-show-diagnoses"));
    expect(screen.getByTestId("signal-labels-strip")).toBeInTheDocument();
    expect(screen.getByTestId("signal-labels-diagnosis-brady")).toBeInTheDocument();
  });

  it("lists nearby event lines in the plot hover tooltip", () => {
    vi.useFakeTimers();
    render(<SignalPlots signal={labeled} />);

    const svg = screen.getByLabelText("Lead II");
    const card = svg.closest(".signal-plot-card");
    expect(card).not.toBeNull();

    Object.defineProperty(svg, "viewBox", {
      configurable: true,
      value: { baseVal: { width: 980, height: 90 } },
    });

    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 100,
      y: 200,
      left: 100,
      top: 200,
      right: 1080,
      bottom: 290,
      width: 980,
      height: 90,
      toJSON: () => ({}),
    });

    vi.spyOn(card as HTMLDivElement, "getBoundingClientRect").mockReturnValue({
      x: 60,
      y: 180,
      left: 60,
      top: 180,
      right: 1092,
      bottom: 320,
      width: 1032,
      height: 140,
      toJSON: () => ({}),
    });

    fireEvent.mouseMove(svg, { clientX: 438, clientY: 245 });
    act(() => {
      vi.advanceTimersByTime(1000);
    });

    expect(screen.getByTestId("signal-hover-tooltip-event-II-deflate")).toHaveTextContent("balloon deflation");
    expect(screen.getByTestId("signal-hover-tooltip-event-II-deflate")).toHaveTextContent("0.060s");
    expect(screen.getByTestId("signal-hover-tooltip-event-II-deflate")).toHaveTextContent("[6]");
  });
});

describe("SignalPlots glyph scale", () => {
  it("does not compensate when the svg already maps 1 user unit to 1 CSS pixel", () => {
    expect(__svgGlyphInverseScaleX(980, 980)).toBe(1);
    expect(__svgGlyphInverseScaleX(500, 502)).toBe(1);
    expect(__svgGlyphInverseScaleX(0, 400)).toBe(1);
  });

  it("undoes horizontal stretch when the panel is narrower than the viewBox", () => {
    expect(__svgGlyphInverseScaleX(1000, 500)).toBeCloseTo(2);
    expect(__svgGlyphInverseScaleX(400, 800)).toBeCloseTo(0.5);
  });
});

describe("SignalPlots camera transform", () => {
  it("is omitted when the visible scale matches the full-window scale", () => {
    const x = (sample: number) => 40 + sample;
    const y = (value: number) => 100 - value;
    expect(__signalPlotViewTransform(x, x, y, y, 0, 0)).toBeUndefined();
  });

  it("zooms with scale rather than rebuilding sample coordinates", () => {
    const fullX = (sample: number) => sample;
    const visX = (sample: number) => (sample - 10) * 2;
    const y = (value: number) => value;
    const transform = __signalPlotViewTransform(fullX, visX, y, y, 10, 0);
    expect(transform).toContain("scale(2");
  });
});

describe("SignalPlots Y domain utils", () => {
  it("clamps pan beyond upper/lower bounds to the base domain", () => {
    const baseDomain: [number, number] = [-11, 11];
    const zoomedDomain: [number, number] = [-5.5, 5.5];

    const movedDown = __signalPlotYDomainUtils.panViewport({ centerRatio: 0.5, spanRatio: 0.5 }, 10_000, 100);
    const movedUp = __signalPlotYDomainUtils.panViewport({ centerRatio: 0.5, spanRatio: 0.5 }, -10_000, 100);

    const downDomain = __signalPlotYDomainUtils.viewportToDomain(movedDown, baseDomain);
    const upDomain = __signalPlotYDomainUtils.viewportToDomain(movedUp, baseDomain);

    expect(downDomain[1]).toBeCloseTo(baseDomain[1], 6);
    expect(upDomain[0]).toBeCloseTo(baseDomain[0], 6);
    expect(downDomain[1] - downDomain[0]).toBeCloseTo(zoomedDomain[1] - zoomedDomain[0], 6);
    expect(upDomain[1] - upDomain[0]).toBeCloseTo(zoomedDomain[1] - zoomedDomain[0], 6);
  });

  it("applies the same zoom percent across leads with different ranges", () => {
    const baseV1: [number, number] = [-6, 6];
    const baseV2: [number, number] = [-24, 24];

    const v1Zoomed = __signalPlotYDomainUtils.zoomYDomainByFractions(baseV1, baseV1, 0.25, 0.75);
    const viewport = __signalPlotYDomainUtils.domainToViewport(v1Zoomed, baseV1);
    const v2Zoomed = __signalPlotYDomainUtils.viewportToDomain(viewport, baseV2);

    const v1Span = v1Zoomed[1] - v1Zoomed[0];
    const v2Span = v2Zoomed[1] - v2Zoomed[0];
    const v1BaseSpan = baseV1[1] - baseV1[0];
    const v2BaseSpan = baseV2[1] - baseV2[0];

    expect(v1Span / v1BaseSpan).toBeCloseTo(0.5, 6);
    expect(v2Span / v2BaseSpan).toBeCloseTo(0.5, 6);
    expect(viewport.spanRatio).toBeCloseTo(0.5, 6);
  });

  it("keeps zoomed domains clamped to local bounds", () => {
    const baseDomain: [number, number] = [-3, 5];
    const shiftedDomain: [number, number] = [3.5, 5];

    const viewport = __signalPlotYDomainUtils.domainToViewport(shiftedDomain, baseDomain);
    const pannedFurther = __signalPlotYDomainUtils.panViewport(viewport, 5_000, 100);
    const clamped = __signalPlotYDomainUtils.viewportToDomain(pannedFurther, baseDomain);

    expect(clamped[0]).toBeGreaterThanOrEqual(baseDomain[0] - 1e-9);
    expect(clamped[1]).toBeLessThanOrEqual(baseDomain[1] + 1e-9);
  });

  it("shows a delayed hover tooltip and keeps it visible across plot leave", () => {
    vi.useFakeTimers();

    render(
      <SignalPlots
        signal={signalFixture}
      />,
    );

    const svg = screen.getByLabelText("Lead II");
    const card = svg.closest(".signal-plot-card");

    expect(card).not.toBeNull();

    Object.defineProperty(svg, "viewBox", {
      configurable: true,
      value: { baseVal: { width: 980, height: 90 } },
    });

    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 100,
      y: 200,
      left: 100,
      top: 200,
      right: 1080,
      bottom: 290,
      width: 980,
      height: 90,
      toJSON: () => ({}),
    });

    vi.spyOn(card as HTMLDivElement, "getBoundingClientRect").mockReturnValue({
      x: 60,
      y: 180,
      left: 60,
      top: 180,
      right: 1092,
      bottom: 320,
      width: 1032,
      height: 140,
      toJSON: () => ({}),
    });

    fireEvent.mouseMove(svg, { clientX: 550, clientY: 245 });

    expect(screen.queryByTestId("signal-hover-tooltip-II")).not.toBeInTheDocument();

    act(() => {
      vi.advanceTimersByTime(1000);
    });

    const tooltip = screen.getByTestId("signal-hover-tooltip-II");
    const dot = screen.getByTestId("signal-hover-dot-II");

    expect(tooltip).toHaveTextContent("0.020s");
    expect(tooltip).toHaveTextContent("[2]");
    expect(tooltip).toHaveTextContent("2.00mV");
    expect(tooltip).toHaveStyle({ left: "558px", top: "298px" });
    expect(Number(dot.getAttribute("cx"))).toBeCloseTo(416, 6);
    expect(Number(dot.getAttribute("cy"))).toBeCloseTo(40.416666666666664, 6);

    fireEvent.mouseLeave(svg);

    expect(screen.queryByTestId("signal-hover-tooltip-II")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-hover-dot-II")).not.toBeInTheDocument();
  });

  it("renders only active nested range brackets tied to highlighted trace overlays", () => {
    render(
      <SignalPlots
        signal={signalFixture}
        ruleTraceOverlays={[
          {
            lead: "II",
            points: [],
            ranges: [
              [1, 4],
              [2, 3],
            ],
            range_markers: [
              { start: 1, end: 4, depth: 0 },
              { start: 2, end: 3, depth: 1 },
            ],
          },
        ]}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [],
            ranges: [[2, 3]],
            delineation_features: ["R_onsets"],
            range_markers: [{ start: 2, end: 3, depth: 1 }],
          },
        ]}
      />,
    );

    expect(screen.queryByTestId("signal-range-bracket-II-0")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-range-bracket-hover-II-0")).not.toBeInTheDocument();

    const active = screen.getByTestId("signal-range-bracket-active-II-0");
    expect(active.getAttribute("data-range-depth")).toBe("1");

    const activePath = active.getAttribute("d") ?? "";

    // Bracket path: vertical tick down, horizontal span, vertical tick down.
    expect(activePath.startsWith("M ")).toBe(true);
    expect(activePath.split("L ").length).toBe(4);
    const activeY = Number(activePath.match(/L [\d.]+ ([\d.]+)/)?.[1]);
    expect(activeY).toBeGreaterThan(0);
    expect(active).toHaveClass("signal-range-trace-hover");
  });

  it("toggles delineation markers from the lock toolbar", () => {
    const signalWithDelineation: SignalDataPayload = {
      ...signalFixture,
      delineation: {
        II: {
          R_peaks: [2],
          R_onsets: [1],
          R_offsets: [3],
          P_peaks: [0],
          Q_peaks: [1],
          S_peaks: [3],
          T_peaks: [4],
        },
      },
    };

    render(
      <SignalPlots
        signal={signalWithDelineation}
      />,
    );

    const toggle = screen.getByTestId("signal-show-delineation");
    expect(toggle).toHaveTextContent("Delineation");
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toBeInTheDocument();

    fireEvent.click(toggle);

    expect(toggle).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByTestId("signal-delineation-II-R_peaks-2")).not.toBeInTheDocument();

    fireEvent.click(toggle);

    expect(toggle).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toHaveAttribute("data-delineation-kind", "peak");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveAttribute("data-delineation-kind", "onset");
    expect(screen.getByTestId("signal-delineation-II-R_offsets-3")).toHaveAttribute("data-delineation-kind", "offset");
    expect(screen.getByTestId("signal-delineation-II-P_peaks-0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-delineation-II-Q_peaks-1")).toBeInTheDocument();
    expect(screen.getByTestId("signal-delineation-II-S_peaks-3")).toBeInTheDocument();
    expect(screen.getByTestId("signal-delineation-II-T_peaks-4")).toBeInTheDocument();
  });

  it("shows delineation legend only while markers are visible", () => {
    const signalWithDelineation: SignalDataPayload = {
      ...signalFixture,
      delineation: {
        II: {
          R_peaks: [2],
          R_onsets: [1, 4],
          R_offsets: [3],
        },
      },
    };

    render(
      <SignalPlots
        signal={signalWithDelineation}
      />,
    );

    expect(screen.getByTestId("signal-delineation-legend")).toHaveTextContent("P");
    expect(screen.getByTestId("signal-delineation-legend")).toHaveTextContent("onset");
    fireEvent.click(screen.getByTestId("signal-show-delineation"));
    expect(screen.queryByTestId("signal-delineation-legend")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-show-delineation"));
    expect(screen.getByTestId("signal-delineation-legend")).toHaveTextContent("P");
    expect(screen.getByTestId("signal-delineation-legend")).toHaveTextContent("onset");
  });

  it("labels the x-axis with recording time, not window-local time", () => {
    render(
      <SignalPlots
        signal={signalFixture}
        analysisWindowStart={500}
        analysisSamplingRate={100}
      />,
    );

    expect(screen.getByTestId("signal-xaxis-II-0")).toHaveTextContent("5.00s");
  });

  it("sizes the lead svg from the plot column so axis labels and delineation markers are not stretched", () => {
    const withMarkers: SignalDataPayload = {
      ...signalFixture,
      delineation: {
        II: {
          R_peaks: [2],
          R_onsets: [1],
          R_offsets: [3],
        },
      },
    };

    render(
      <SignalPlots
        signal={withMarkers}
        plotHeight={DEFAULT_SIGNAL_CHART_HEIGHT}
      />,
    );

    const svg = screen.getByTestId("signal-lead-svg");
    expect(svg).toHaveAttribute("width", "100%");
    expect(svg).toHaveAttribute("height", String(DEFAULT_SIGNAL_CHART_HEIGHT));
    expect(svg).toHaveAttribute("preserveAspectRatio", "none");
    expect(svg).toHaveAttribute("viewBox", `0 0 980 ${DEFAULT_SIGNAL_CHART_HEIGHT}`);
    expect(svg).toHaveStyle({ width: "100%", height: `${DEFAULT_SIGNAL_CHART_HEIGHT}px` });
    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toBeInTheDocument();
    expect(screen.getByTestId("signal-xaxis-II-0")).toBeInTheDocument();
  });

  it("toggles heartbeat boundary lines from toolbar and places the toggle before the legend", () => {
    const signalWithDelineation: SignalDataPayload = {
      ...signalFixture,
      heartbeat_boundaries: [2, 4],
      delineation: {
        II: {
          R_peaks: [1, 3, 5],
        },
      },
    };

    render(
      <SignalPlots
        signal={signalWithDelineation}
      />,
    );

    const toggle = screen.getByTestId("signal-heartbeat-boundaries-toggle");
    const legend = screen.getByTestId("signal-delineation-legend");

    expect(toggle).toHaveTextContent("Heartbeats");
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    expect(
      (toggle.compareDocumentPosition(legend) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0,
    ).toBe(true);

    expect(screen.getByTestId("signal-heartbeat-boundary-II-2")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-boundary-II-4")).toBeInTheDocument();

    fireEvent.click(toggle);

    expect(toggle).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByTestId("signal-heartbeat-boundary-II-2")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-heartbeat-boundary-II-4")).not.toBeInTheDocument();

    fireEvent.click(toggle);

    expect(toggle).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("signal-heartbeat-boundary-II-2")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-boundary-II-4")).toBeInTheDocument();
  });

  it("includes nearby delineation markers in the hover tooltip within 2.5% x-window, ordered by sample index", () => {
    vi.useFakeTimers();

    const sampleCount = 41;
    const hoverSample = 20;
    const signalWithDelineation: SignalDataPayload = {
      ...signalFixture,
      data: {
        II: Array.from({ length: sampleCount }, (_, index) => index * 0.1),
      },
      delineation: {
        II: {
          R_peaks: [hoverSample],
          R_onsets: [hoverSample - 1],
          R_offsets: [hoverSample + 2],
          T_peaks: [hoverSample + 3],
        },
      },
    };

    render(
      <SignalPlots
        signal={signalWithDelineation}
      />,
    );

    const svg = screen.getByLabelText("Lead II");
    const card = svg.closest(".signal-plot-card");
    expect(card).not.toBeNull();

    Object.defineProperty(svg, "viewBox", {
      configurable: true,
      value: { baseVal: { width: 980, height: 90 } },
    });

    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 100,
      y: 200,
      left: 100,
      top: 200,
      right: 1080,
      bottom: 290,
      width: 980,
      height: 90,
      toJSON: () => ({}),
    });

    vi.spyOn(card as HTMLDivElement, "getBoundingClientRect").mockReturnValue({
      x: 60,
      y: 180,
      left: 60,
      top: 180,
      right: 1092,
      bottom: 320,
      width: 1032,
      height: 140,
      toJSON: () => ({}),
    });

    // Domain span is 40 samples => 2.5% window is 1 sample. Hover at sample 20.
    // Plot x range is [40, 980], so sample 20 maps to localX 510, clientX 610.
    fireEvent.mouseMove(svg, { clientX: 610, clientY: 245 });
    act(() => {
      vi.advanceTimersByTime(1000);
    });

    const tooltip = screen.getByTestId("signal-hover-tooltip-II");
    expect(tooltip).toHaveTextContent("0.200s");
    expect(tooltip).toHaveTextContent("[20]");
    expect(tooltip).toHaveTextContent("2.00mV");
    const markers = screen.getByTestId("signal-hover-tooltip-markers-II");
    expect(markers).toBeInTheDocument();
    expect(screen.getByTestId("signal-hover-tooltip-marker-II-R_onsets")).toHaveTextContent("R onset");
    expect(screen.getByTestId("signal-hover-tooltip-marker-II-R_peaks")).toHaveTextContent("R peak");
    expect(screen.queryByTestId("signal-hover-tooltip-marker-II-R_offsets")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-hover-tooltip-marker-II-T_peaks")).not.toBeInTheDocument();
    expect(
      [...markers.querySelectorAll("[data-testid^='signal-hover-tooltip-marker-II-']")].map(
        (element) => element.getAttribute("data-testid"),
      ),
    ).toEqual([
      "signal-hover-tooltip-marker-II-R_onsets",
      "signal-hover-tooltip-marker-II-R_peaks",
    ]);
  });

  it("includes nearby STE bar values in the hover tooltip with delineation features", () => {
    vi.useFakeTimers();

    const sampleCount = 41;
    const hoverSample = 20;
    const signalWithSte: SignalDataPayload = {
      ...signalFixture,
      data: {
        II: Array.from({ length: sampleCount }, (_, index) => index * 0.1),
      },
      delineation: {
        II: {
          P_onsets: [hoverSample - 1],
          R_peaks: [hoverSample],
          T_peaks: [hoverSample + 1],
        },
      },
    };

    render(
      <SignalPlots
        signal={signalWithSte}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [hoverSample],
            ranges: [],
            delineation_features: ["R_peaks"],
            ste_arrows: [{ sample: hoverSample, value: 0.2 }],
          },
        ]}
      />,
    );

    const svg = screen.getByLabelText("Lead II");
    const card = svg.closest(".signal-plot-card");
    expect(card).not.toBeNull();

    Object.defineProperty(svg, "viewBox", {
      configurable: true,
      value: { baseVal: { width: 980, height: 90 } },
    });
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 100,
      y: 200,
      left: 100,
      top: 200,
      right: 1080,
      bottom: 290,
      width: 980,
      height: 90,
      toJSON: () => ({}),
    });
    vi.spyOn(card as HTMLDivElement, "getBoundingClientRect").mockReturnValue({
      x: 60,
      y: 180,
      left: 60,
      top: 180,
      right: 1092,
      bottom: 320,
      width: 1032,
      height: 140,
      toJSON: () => ({}),
    });

    fireEvent.mouseMove(svg, { clientX: 610, clientY: 245 });
    act(() => {
      vi.advanceTimersByTime(1000);
    });

    expect(screen.getByTestId("signal-hover-tooltip-marker-II-R_peaks")).toHaveTextContent("R peak");
    const steRow = screen.getByTestId("signal-hover-tooltip-ste-II-20");
    expect(steRow).toHaveTextContent("STE");
    expect(steRow).toHaveTextContent("+0.200mV");
    expect(steRow).toHaveTextContent("[20]");
    const rowOrder = [...screen.getByTestId("signal-hover-tooltip-markers-II").querySelectorAll(".signal-hover-tooltip-marker-row")]
      .map((element) => element.getAttribute("data-testid"));
    expect(rowOrder).toEqual([
      "signal-hover-tooltip-marker-II-P_onsets",
      "signal-hover-tooltip-marker-II-R_peaks",
      "signal-hover-tooltip-ste-II-20",
      "signal-hover-tooltip-marker-II-T_peaks",
    ]);
  });

  it("lists heart-rate brackets in the tooltip without an index, sorted with STE bars", () => {
    vi.useFakeTimers();

    const sampleCount = 41;
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          sampling_rate: 100,
          data: { II: Array.from({ length: sampleCount }, (_, index) => index * 0.1) },
        }}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [20],
            ranges: [],
            ste_arrows: [{ sample: 20, value: 0.2 }],
          },
        ]}
        indexGuideOverlays={[
          {
            lead: "*",
            points: [],
            ranges: [],
            rr_brackets: [
              {
                start: 18,
                end: 40,
                mismatch: 0.05,
                delta: -0.05,
                bpm: 63.157,
                lane: 0,
                color: "#ff9800",
              },
            ],
          },
        ]}
      />,
    );

    const svg = screen.getByLabelText("Lead II");
    const card = svg.closest(".signal-plot-card");
    Object.defineProperty(svg, "viewBox", {
      configurable: true,
      value: { baseVal: { width: 980, height: 90 } },
    });
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 100,
      y: 200,
      left: 100,
      top: 200,
      right: 1080,
      bottom: 290,
      width: 980,
      height: 90,
      toJSON: () => ({}),
    });
    vi.spyOn(card as HTMLDivElement, "getBoundingClientRect").mockReturnValue({
      x: 60,
      y: 180,
      left: 60,
      top: 180,
      right: 1092,
      bottom: 320,
      width: 1032,
      height: 140,
      toJSON: () => ({}),
    });

    fireEvent.mouseMove(svg, { clientX: 610, clientY: 245 });
    act(() => {
      vi.advanceTimersByTime(1000);
    });

    const markers = screen.getByTestId("signal-hover-tooltip-markers-II");
    const rrRow = screen.getByTestId("signal-hover-tooltip-rr-II-18");
    const steRow = screen.getByTestId("signal-hover-tooltip-ste-II-20");
    expect(rrRow).toHaveTextContent("Heart Rate 63.2");
    expect(rrRow).toHaveTextContent("5% shorter");
    expect(rrRow).not.toHaveTextContent("[18]");
    expect(steRow).toHaveTextContent("STE");
    const rowOrder = [...markers.querySelectorAll(".signal-hover-tooltip-marker-row")]
      .map((element) => element.getAttribute("data-testid"));
    expect(rowOrder.indexOf("signal-hover-tooltip-rr-II-18")).toBeLessThan(
      rowOrder.indexOf("signal-hover-tooltip-ste-II-20"),
    );
  });

  it("draws green or red I-shaped STE bars with the value above or below", () => {
    const signalWithSte: SignalDataPayload = {
      ...signalFixture,
      data: { II: [0, 0.1, 0.2, 0.15, 0.05, 0] },
    };

    const { rerender } = render(
      <SignalPlots
        signal={signalWithSte}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [],
            delineation_features: ["R_offsets"],
            ste_arrows: [{ sample: 2, value: 0.2 }],
          },
        ]}
      />,
    );

    const upBar = screen.getByTestId("signal-ste-bar-II-2");
    expect(upBar).toHaveClass("signal-ste-bar--up");
    expect(upBar).toHaveAttribute("data-ste-baseline", "0");
    expect(upBar).toHaveAttribute("data-ste-tip", "0.2");
    expect(upBar.querySelector("path")?.getAttribute("d") ?? "").toMatch(/^M .+ L .+ M .+ L .+ M .+ L .+$/);
    expect(screen.getByTestId("signal-ste-bar-label-II-2")).toHaveTextContent("+0.200");

    rerender(
      <SignalPlots
        signal={signalWithSte}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [4],
            ranges: [],
            delineation_features: ["R_offsets"],
            ste_arrows: [{ sample: 4, value: -0.15 }],
          },
        ]}
      />,
    );

    const downBar = screen.getByTestId("signal-ste-bar-II-4");
    expect(downBar).toHaveClass("signal-ste-bar--down");
    expect(downBar).toHaveAttribute("data-ste-baseline", "0.2");
    expect(downBar).toHaveAttribute("data-ste-tip", "0.05");
    expect(screen.getByTestId("signal-ste-bar-label-II-4")).toHaveTextContent("-0.150");
    expect(screen.queryByTestId("signal-ste-bar-II-2")).not.toBeInTheDocument();
  });

  it("maps STE arrow voltages from isoelectric baseline to the J-point", () => {
    expect(steArrowVoltages(0.2, 0.2)).toEqual({ baseline: 0, tip: 0.2 });
    expect(steArrowVoltages(0.05, -0.15).baseline).toBeCloseTo(0.2, 6);
    expect(steArrowVoltages(0.05, -0.15).tip).toBe(0.05);
  });

  it("draws the STE bar from J voltage minus the value, whatever the fiducials", () => {
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          data: { II: [0, 0.1, 0.2, 0.15, 0.05, 0] },
          heartbeat_boundaries: [5],
          delineation: {
            II: {
              P_offsets: [0],
              R_onsets: [1],
              R_offsets: [2],
            },
          },
        }}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [],
            delineation_features: ["R_offsets"],
            ste_arrows: [{ sample: 2, value: 0.2 }],
          },
        ]}
      />,
    );

    const bar = screen.getByTestId("signal-ste-bar-II-2");
    expect(bar).toHaveClass("signal-ste-bar--up");
    // P offset 0 and R onset 1 would average to 0.05; the bar ignores them.
    expect(bar).toHaveAttribute("data-ste-baseline", "0");
    expect(bar).toHaveAttribute("data-ste-tip", "0.2");
  });

  it("draws STE bars as an I with caps at both ends", () => {
    expect(steBarPath(10, 40, 12, 5)).toBe("M 5 40 L 15 40 M 10 40 L 10 12 M 5 12 L 15 12");
  });

  it("draws equal-width heart-rate RR brackets near the top of the plot", () => {
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          sampling_rate: 100,
          data: { II: Array.from({ length: 250 }, () => 0) },
          delineation: { II: { R_peaks: [0, 100, 195] } },
        }}
        indexGuideOverlays={[
          {
            lead: "*",
            points: [],
            ranges: [],
            rr_brackets: [
              { start: 0, end: 100, mismatch: 0, delta: 0, bpm: 60, lane: 0, color: "#2ecc71" },
              { start: 100, end: 200, mismatch: 0.05, delta: -0.05, bpm: 63.157, lane: 1, color: "#ff9800" },
            ],
          },
        ]}
      />,
    );

    const first = screen.getByTestId("signal-rr-bracket-II-0");
    const second = screen.getByTestId("signal-rr-bracket-II-1");
    expect(first).toHaveAttribute("data-rr-start", "0");
    expect(first).toHaveAttribute("data-rr-end", "100");
    expect(first).toHaveAttribute("data-rr-lane", "0");
    expect(first).toHaveAttribute("data-rr-color", "#2ecc71");
    expect(second).toHaveAttribute("data-rr-lane", "1");
    expect(second).toHaveAttribute("data-rr-color", "#ff9800");
    expect(screen.getByTestId("signal-rr-bracket-label-II-0")).toHaveTextContent("60");
    expect(screen.getByTestId("signal-rr-bracket-label-II-1")).toHaveTextContent("63.2");
    expect(screen.queryByTestId("signal-heartbeat-fill-II-used-0")).not.toBeInTheDocument();
  });

  it("highlights delineation points only for hovered or pinned trace node overlays", () => {
    const signalWithDelineation: SignalDataPayload = {
      ...signalFixture,
      heartbeat_boundaries: [4],
      delineation: {
        II: {
          R_peaks: [2],
          R_onsets: [1, 4],
          R_offsets: [3],
        },
      },
    };

    const { container, rerender } = render(
      <SignalPlots
        signal={signalWithDelineation}
        ruleTraceOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [[1, 3]],
            range_markers: [{ start: 1, end: 3, depth: 0 }],
          },
        ]}
      />,
    );

    expect(container.querySelectorAll(".signal-point-agg")).toHaveLength(0);
    expect(container.querySelectorAll(".signal-point-hit")).toHaveLength(0);
    expect(container.querySelectorAll(".signal-point-trace-pinned")).toHaveLength(0);
    expect(container.querySelectorAll(".signal-point-trace-hover")).toHaveLength(0);

    // Baseline selected-rule overlays should not auto-highlight delineation markers.
    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-4")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("signal-delineation-II-R_offsets-3")).toHaveAttribute("data-trace-aligned", "false");

    // Hovered trace node overlays should highlight only explicitly listed delineation features.
    rerender(
      <SignalPlots
        signal={signalWithDelineation}
        ruleTraceOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [[1, 3]],
            range_markers: [{ start: 1, end: 3, depth: 0 }],
          },
        ]}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [[1, 3]],
            delineation_features: ["R_onsets"],
            range_markers: [{ start: 1, end: 3, depth: 0 }],
          },
        ]}
      />,
    );

    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-aligned", "true");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-tone", "hover");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveClass("signal-delineation-marker--hover");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-4")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("signal-delineation-II-R_offsets-3")).toHaveAttribute("data-trace-aligned", "false");

    // Pinned node overlays should keep highlight as well.
    rerender(
      <SignalPlots
        signal={signalWithDelineation}
        ruleTraceOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [[1, 3]],
            range_markers: [{ start: 1, end: 3, depth: 0 }],
          },
        ]}
        interactionPinnedOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [[1, 3]],
            delineation_features: ["R_onsets"],
            range_markers: [{ start: 1, end: 3, depth: 0 }],
          },
        ]}
      />,
    );

    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-aligned", "true");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-tone", "pinned");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveClass("signal-delineation-marker--pinned");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-4")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("signal-delineation-II-R_offsets-3")).toHaveAttribute("data-trace-aligned", "false");
  });

  it("does not highlight leftover delineation points on a cut-off first heartbeat", () => {
    const signalWithCutoffBeat: SignalDataPayload = {
      ...signalFixture,
      data: {
        II: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
      },
      heartbeat_boundaries: [3],
      delineation: {
        II: {
          R_onsets: [1, 4],
          R_peaks: [6],
          R_offsets: [8],
        },
      },
    };

    render(
      <SignalPlots
        signal={signalWithCutoffBeat}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [6],
            ranges: [[4, 8]],
            delineation_features: ["R_onsets", "R_peaks", "R_offsets"],
            range_markers: [{ start: 4, end: 8, depth: 0 }],
          },
        ]}
      />,
    );

    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-aligned", "false");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-4")).toHaveAttribute("data-trace-aligned", "true");
    expect(screen.getByTestId("signal-delineation-II-R_peaks-6")).toHaveAttribute("data-trace-aligned", "true");
    expect(screen.getByTestId("signal-delineation-II-R_offsets-8")).toHaveAttribute("data-trace-aligned", "true");
  });

  it("uses a yellow pinned border over the orange hover border when both apply", () => {
    const signalWithDelineation: SignalDataPayload = {
      ...signalFixture,
      heartbeat_boundaries: [4],
      delineation: {
        II: {
          R_peaks: [2],
          R_onsets: [1],
          R_offsets: [3],
        },
      },
    };

    render(
      <SignalPlots
        signal={signalWithDelineation}
        interactionHoverOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [[1, 3]],
            delineation_features: ["R_onsets", "R_offsets"],
            range_markers: [{ start: 1, end: 3, depth: 0 }],
          },
        ]}
        interactionPinnedOverlays={[
          {
            lead: "II",
            points: [2],
            ranges: [[1, 3]],
            delineation_features: ["R_onsets"],
            range_markers: [{ start: 1, end: 3, depth: 0 }],
          },
        ]}
      />,
    );

    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveAttribute("data-trace-tone", "pinned");
    expect(screen.getByTestId("signal-delineation-II-R_onsets-1")).toHaveClass("signal-delineation-marker--pinned");
    expect(screen.getByTestId("signal-delineation-II-R_offsets-3")).toHaveAttribute("data-trace-tone", "hover");
    expect(screen.getByTestId("signal-delineation-II-R_offsets-3")).toHaveClass("signal-delineation-marker--hover");
    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toHaveAttribute("data-trace-tone", "");
  });

  it("renders temporary index hover guide lines for hovered index overlays", () => {
    render(
      <SignalPlots
        signal={signalFixture}
        indexGuideOverlays={[
          {
            lead: "II",
            points: [1, 4],
            ranges: [],
          },
        ]}
      />,
    );

    expect(screen.getByTestId("signal-index-hover-guide-II-1")).toBeInTheDocument();
    expect(screen.getByTestId("signal-index-hover-guide-II-4")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-index-hover-guide-II-10")).not.toBeInTheDocument();
  });

  it("renders unused index guides in red and missing heartbeats as question marks", () => {
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          data: { II: Array.from({ length: 12 }, (_, index) => index) },
          heartbeat_boundaries: [4, 8],
        }}
        indexGuideOverlays={[
          {
            lead: "II",
            points: [1],
            ranges: [],
            index_guides: [
              { sample: 1, status: "used" },
              { sample: 5, status: "unused" },
            ],
            heartbeat_fills: [
              { start: 0, end: 4, present: true, status: "used" },
              { start: 4, end: 8, present: false, status: "unused" },
              { start: 8, end: 12, present: false, status: "missing" },
            ],
          },
        ]}
      />,
    );

    expect(screen.getByTestId("signal-index-hover-guide-II-1")).not.toHaveClass("is-unused");
    expect(screen.getByTestId("signal-index-hover-guide-II-5")).toHaveClass("is-unused");
    expect(screen.getByTestId("signal-heartbeat-fill-II-used-0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-fill-II-unused-4")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-fill-II-missing-8")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-missing-II-8")).toHaveTextContent("?");
  });

  it("draws heartbeat fills and index guides from separate overlays together", () => {
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          data: { II: Array.from({ length: 12 }, (_, index) => index) },
          heartbeat_boundaries: [4, 8],
        }}
        indexGuideOverlays={[
          {
            lead: "II",
            points: [],
            ranges: [],
            heartbeat_fills: [
              { start: 0, end: 4, present: true, status: "used" },
            ],
          },
          {
            lead: "II",
            points: [1],
            ranges: [],
            index_guides: [
              { sample: 1, status: "used" },
            ],
          },
        ]}
      />,
    );

    expect(screen.getByTestId("signal-heartbeat-fill-II-used-0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-index-hover-guide-II-1")).toBeInTheDocument();
  });

  it("changes plot height via 4-step toolbar slider (x1, x2, x3, x6)", () => {
    const onPlotHeightChange = vi.fn();

    render(
      <SignalPlots
        signal={signalFixture}
        plotHeight={81}
        onPlotHeightChange={onPlotHeightChange}
      />,
    );

    const slider = screen.getByTestId("signal-plot-height-slider");
    expect(slider).toHaveValue("0");
    expect(screen.getByTestId("signal-plot-height-value")).toHaveTextContent("x1");
    expect(screen.queryByTestId("signal-debug-toggle")).not.toBeInTheDocument();

    fireEvent.change(slider, { target: { value: "1" } });
    expect(onPlotHeightChange).toHaveBeenLastCalledWith(162);

    fireEvent.change(slider, { target: { value: "2" } });
    expect(onPlotHeightChange).toHaveBeenLastCalledWith(243);

    fireEvent.change(slider, { target: { value: "3" } });
    expect(onPlotHeightChange).toHaveBeenLastCalledWith(486);
  });
});

describe("SignalPlots visible leads", () => {
  it("renders only the requested leads in a single column and can hide one", () => {
    const onHideLead = vi.fn();
    const multiLead: SignalDataPayload = {
      ...signalFixture,
      lead_order: ["I", "II", "V2"],
      data: {
        I: [0, 1, 2],
        II: [0, 1, 2],
        V2: [0, 1, 2],
      },
    };

    render(
      <SignalPlots
        signal={multiLead}
        visibleLeads={["II", "V2"]}
        onHideLead={onHideLead}
      />,
    );

    expect(screen.getByTestId("signal-plot-card-II")).toBeInTheDocument();
    expect(screen.getByTestId("signal-plot-card-V2")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-plot-card-I")).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "12-Lead ECG" })).not.toBeInTheDocument();
    expect(document.querySelector(".signal-plots-grid-single")).not.toBeNull();

    const hide = screen.getByTestId("signal-hide-lead-II");
    expect(hide).toHaveClass("signal-lead-hide-button");
    expect(hide.querySelector(".signal-lead-hide-button-x")).not.toBeNull();
    expect(screen.getByRole("button", { name: "Toggle X lock for lead II" })).toHaveClass("signal-lead-lock-button");
    fireEvent.click(hide);
    expect(onHideLead).toHaveBeenCalledWith("II");
  });

  it("puts the cockpit toolbar above the plots in the scroll area", () => {
    render(<SignalPlots signal={signalFixture} />);
    const scroll = screen.getByTestId("signal-plots-scroll-area");
    const toolbar = screen.getByTestId("signal-lock-toolbar");
    expect(scroll.contains(toolbar)).toBe(true);
    expect(screen.getByRole("heading", { name: "Plot Settings" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Show Leads" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Plot Height" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Icon Size" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Delineation Strategy" })).not.toBeInTheDocument();
  });

  it("does not render a 12-lead vs strip view mode toggle", () => {
    render(<SignalPlots signal={signalFixture} />);
    expect(screen.queryByTestId("signal-view-mode-twelve-lead")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-view-mode-strip")).not.toBeInTheDocument();
  });

  it("puts Delineation Strategy in the cockpit when strategies are provided", () => {
    const onCompareChange = vi.fn();
    const onClear = vi.fn();
    render(
      <SignalPlots
        signal={signalFixture}
        delineationStrategies={["IndependentDelineators", "SharedRPeaks"]}
        primaryDelineationStrategy="IndependentDelineators"
        compareDelineationStrategy=""
        onCompareDelineationStrategyChange={onCompareChange}
        onDelineationCompareClear={onClear}
      />,
    );
    const scroll = screen.getByTestId("signal-lock-toolbar-scroll");
    const toolbar = screen.getByTestId("signal-lock-toolbar");
    const box = screen.getByRole("heading", { name: "Delineation Strategy" }).closest("section");
    expect(toolbar).not.toHaveClass("signal-lock-toolbar--with-delineation");
    expect(scroll.contains(toolbar)).toBe(true);
    expect(box).not.toBeNull();
    expect(scroll.contains(box)).toBe(false);
    expect(scroll.compareDocumentPosition(box as Node) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Delineation Strategy" })).toBeInTheDocument();
    expect(screen.getByLabelText("Primary delineation strategy")).toHaveValue("IndependentDelineators");
    expect(screen.getByLabelText("Compare delineation strategy")).toHaveValue("");
    expect(screen.queryByRole("button", { name: "Turn off delineation comparison" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Compare delineation strategy"), {
      target: { value: "SharedRPeaks" },
    });
    expect(onCompareChange).toHaveBeenCalledWith("SharedRPeaks");
  });

  it("shows plot controls on a simple plot click", () => {
    vi.useFakeTimers();
    render(<SignalPlots signal={signalFixture} />);
    const svg = screen.getByTestId("signal-lead-svg");
    Object.defineProperty(svg, "viewBox", {
      configurable: true,
      value: { baseVal: { width: 980, height: 90 } },
    });
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 100,
      y: 200,
      left: 100,
      top: 200,
      right: 1080,
      bottom: 290,
      width: 980,
      height: 90,
      toJSON: () => ({}),
    });

    fireEvent.click(svg, { button: 0, clientX: 500, clientY: 245, detail: 1 });
    act(() => {
      vi.advanceTimersByTime(300);
    });

    const tooltip = screen.getByTestId("signal-plot-controls-tooltip");
    expect(tooltip).toHaveTextContent("Plot controls");
    expect(tooltip).toHaveTextContent("Drag horizontally — zoom time");
    expect(tooltip).toHaveTextContent("Shift-drag — pan");
    expect(tooltip).toHaveTextContent("Double-click — reset view");
    expect(screen.getAllByTestId("signal-plot-controls-tooltip")).toHaveLength(1);

    fireEvent.mouseMove(svg, { clientX: 520, clientY: 250 });
    expect(screen.queryByTestId("signal-plot-controls-tooltip")).not.toBeInTheDocument();
  });

  it("cancels the plot controls tooltip when the pointer moves before it appears", () => {
    vi.useFakeTimers();
    render(<SignalPlots signal={signalFixture} />);
    const svg = screen.getByTestId("signal-lead-svg");
    fireEvent.click(svg, { button: 0, clientX: 500, clientY: 245, detail: 1 });
    fireEvent.mouseMove(svg, { clientX: 510, clientY: 245 });
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(screen.queryByTestId("signal-plot-controls-tooltip")).not.toBeInTheDocument();
  });

  it("keeps a single hover tooltip and clamps it inside the screen", () => {
    vi.useFakeTimers();
    const previousWidth = window.innerWidth;
    const previousHeight = window.innerHeight;
    Object.defineProperty(window, "innerWidth", { configurable: true, value: 500 });
    Object.defineProperty(window, "innerHeight", { configurable: true, value: 400 });
    const originalRect = HTMLElement.prototype.getBoundingClientRect;
    const rectSpy = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains("signal-hover-tooltip")) {
        return {
          x: 0,
          y: 0,
          left: 0,
          top: 0,
          right: 220,
          bottom: 160,
          width: 220,
          height: 160,
          toJSON: () => ({}),
        };
      }
      return originalRect.call(this);
    });

    try {
      render(
        <SignalPlots
          signal={{
            ...signalFixture,
            lead_order: ["II", "V2"],
            data: { II: [0, 1, 2, 3, 4, 5], V2: [0, 1, 2, 3, 4, 5] },
          }}
        />,
      );
      const leadII = screen.getByLabelText("Lead II");
      const leadV2 = screen.getByLabelText("Lead V2");
      for (const svg of [leadII, leadV2]) {
        Object.defineProperty(svg, "viewBox", {
          configurable: true,
          value: { baseVal: { width: 980, height: 90 } },
        });
        vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
          x: 100,
          y: 200,
          left: 100,
          top: 200,
          right: 1080,
          bottom: 290,
          width: 980,
          height: 90,
          toJSON: () => ({}),
        });
      }

      fireEvent.mouseMove(leadII, { clientX: 450, clientY: 245 });
      act(() => {
        vi.advanceTimersByTime(20);
      });
      expect(screen.getAllByTestId(/signal-hover-tooltip-/)).toHaveLength(1);
      expect(screen.getByTestId("signal-hover-tooltip-II")).toHaveStyle({ left: "272px", top: "232px" });
      expect(screen.getByTestId("signal-hover-dot-II")).toBeInTheDocument();

      fireEvent.mouseMove(leadV2, { clientX: 460, clientY: 245 });
      act(() => {
        vi.advanceTimersByTime(20);
      });
      expect(screen.getAllByTestId(/signal-hover-tooltip-/)).toHaveLength(1);
      expect(screen.queryByTestId("signal-hover-tooltip-II")).not.toBeInTheDocument();
      expect(screen.getByTestId("signal-hover-tooltip-V2")).toBeInTheDocument();
      expect(screen.queryByTestId("signal-hover-dot-II")).not.toBeInTheDocument();
      expect(screen.getByTestId("signal-hover-dot-V2")).toBeInTheDocument();
    } finally {
      rectSpy.mockRestore();
      Object.defineProperty(window, "innerWidth", { configurable: true, value: previousWidth });
      Object.defineProperty(window, "innerHeight", { configurable: true, value: previousHeight });
    }
  });

  it("places the hover dot at the same source sample on stitched lead plots", () => {
    vi.useFakeTimers();
    const values = Array.from({ length: 12 }, (_, index) => index);
    const signal: SignalDataPayload = {
      ...signalFixture,
      sampling_rate: 100,
      data: { II: values },
    };
    const timeX = scaleLinear().domain([0, 11]).range([40, 980]);
    const timeY = scaleLinear().domain([-1.1, 12.1]).range([65, 6]);
    const beatX = scaleLinear().domain([0, 7]).range([40, 512]);
    const beatY = scaleLinear().domain([-1.1, 12.1]).range([221, 6]);
    render(
      <>
        <SignalPlots
          signal={signal}
          comparingDelineation
          primaryDelineationStrategy="A"
          compareDelineationStrategy="B"
          compareDelineation={{ II: {} }}
        />
        <ReportBeatPlot
          lead="II"
          beats={[0, 2]}
          signal={signal}
          heartbeatIntervals={[[0, 4], [4, 8], [8, 12]]}
          follow={DEFAULT_SIGNAL_PLOT_FOLLOW}
        />
      </>,
    );

    const timeSvg = screen.getByTestId("signal-lead-svg");
    const compareSvg = screen.getByTestId("signal-compare-svg-II");
    const beatSvg = screen.getByTestId("report-beat-plot-svg-II");
    mockPlotGeometry(timeSvg, 980, 81);
    mockPlotGeometry(compareSvg, 980, 81);
    mockPlotGeometry(beatSvg, 520, 243);

    fireEvent.mouseMove(timeSvg, { clientX: timeX(10), clientY: 30 });
    act(() => {
      vi.advanceTimersByTime(20);
    });

    const timeDot = within(timeSvg).getByTestId("signal-hover-dot-II");
    const compareDot = within(compareSvg).getByTestId("signal-hover-dot-II-compare");
    const beatDot = within(beatSvg).getByTestId("signal-hover-dot-II");
    expect(timeDot).toHaveAttribute("data-source-sample", "10");
    expect(timeDot).toHaveAttribute("data-plot-sample", "10");
    expect(Number(timeDot.getAttribute("cx"))).toBeCloseTo(timeX(10), 4);
    expect(Number(timeDot.getAttribute("cy"))).toBeCloseTo(timeY(10), 4);
    expect(compareDot).toHaveAttribute("data-source-sample", "10");
    expect(Number(compareDot.getAttribute("cx"))).toBeCloseTo(timeX(10), 4);
    expect(Number(compareDot.getAttribute("cy"))).toBeCloseTo(timeY(10), 4);
    expect(beatDot).toHaveAttribute("data-source-sample", "10");
    expect(beatDot).toHaveAttribute("data-plot-sample", "6");
    expect(Number(beatDot.getAttribute("cx"))).toBeCloseTo(beatX(6), 4);
    expect(Number(beatDot.getAttribute("cy"))).toBeCloseTo(beatY(10), 4);
    expect(Number(beatDot.getAttribute("cx"))).not.toBeCloseTo(timeX(10), 0);

    fireEvent.mouseMove(beatSvg, { clientX: beatX(6), clientY: 80 });
    act(() => {
      vi.advanceTimersByTime(20);
    });
    const timeFromBeat = within(timeSvg).getByTestId("signal-hover-dot-II");
    expect(timeFromBeat).toHaveAttribute("data-source-sample", "10");
    expect(timeFromBeat).toHaveAttribute("data-plot-sample", "10");
    expect(Number(timeFromBeat.getAttribute("cx"))).toBeCloseTo(timeX(10), 4);
    expect(Number(timeFromBeat.getAttribute("cy"))).toBeCloseTo(timeY(10), 4);
    expect(screen.getAllByTestId(/signal-hover-tooltip-/)).toHaveLength(1);
  });

  it("omits the hover dot when the source sample is outside a plot", () => {
    vi.useFakeTimers();
    const values = Array.from({ length: 12 }, (_, index) => index);
    const signal: SignalDataPayload = {
      ...signalFixture,
      data: { II: values },
    };
    const timeX = scaleLinear().domain([0, 11]).range([40, 980]);
    const { rerender } = render(
      <>
        <SignalPlots signal={signal} />
        <ReportBeatPlot
          lead="II"
          beats={[0, 2]}
          signal={signal}
          heartbeatIntervals={[[0, 4], [4, 8], [8, 12]]}
          follow={DEFAULT_SIGNAL_PLOT_FOLLOW}
          viewportCommand={null}
        />
      </>,
    );
    const timeSvg = screen.getByTestId("signal-lead-svg");
    const beatSvg = screen.getByTestId("report-beat-plot-svg-II");
    mockPlotGeometry(timeSvg, 980, 81);
    mockPlotGeometry(beatSvg, 520, 243);

    fireEvent.mouseMove(timeSvg, { clientX: timeX(5), clientY: 30 });
    act(() => {
      vi.advanceTimersByTime(20);
    });
    expect(within(timeSvg).getByTestId("signal-hover-dot-II")).toHaveAttribute("data-plot-sample", "5");
    expect(within(beatSvg).queryByTestId("signal-hover-dot-II")).not.toBeInTheDocument();

    rerender(
      <>
        <SignalPlots signal={signal} />
        <ReportBeatPlot
          lead="II"
          beats={[0, 2]}
          signal={signal}
          heartbeatIntervals={[[0, 4], [4, 8], [8, 12]]}
          follow={DEFAULT_SIGNAL_PLOT_FOLLOW}
          viewportCommand={{ token: 1, op: "zoom", xDomain: [0, 2] }}
        />
      </>,
    );
    const zoomedBeat = screen.getByTestId("report-beat-plot-svg-II");
    mockPlotGeometry(screen.getByTestId("signal-lead-svg"), 980, 81);
    mockPlotGeometry(zoomedBeat, 520, 243);
    fireEvent.mouseMove(screen.getByTestId("signal-lead-svg"), { clientX: timeX(10), clientY: 30 });
    act(() => {
      vi.advanceTimersByTime(20);
    });
    expect(within(screen.getByTestId("signal-lead-svg")).getByTestId("signal-hover-dot-II")).toHaveAttribute("data-source-sample", "10");
    expect(within(zoomedBeat).queryByTestId("signal-hover-dot-II")).not.toBeInTheDocument();
  });

  it("shades outside a diagonal zoom without filling the selection", () => {
    render(<SignalPlots signal={signalFixture} />);
    const svg = screen.getByTestId("signal-lead-svg");
    Object.defineProperty(svg, "viewBox", {
      configurable: true,
      value: { baseVal: { width: 980, height: 81 } },
    });
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 980,
      bottom: 81,
      width: 980,
      height: 81,
      toJSON: () => ({}),
    });

    fireEvent.pointerDown(svg, { button: 0, clientX: 80, clientY: 20, pointerId: 1 });
    act(() => {
      window.dispatchEvent(new PointerEvent("pointermove", {
        bubbles: true,
        clientX: 220,
        clientY: 55,
        pointerId: 1,
      }));
    });

    const overlay = screen.getByTestId("signal-zoom-overlay");
    expect(overlay).toHaveAttribute("data-zoom-mode", "xy");
    expect(overlay.querySelectorAll(".signal-zoom-mask")).toHaveLength(4);
    expect(overlay.querySelector("rect.signal-zoom-guide")).toHaveAttribute("fill", "none");
    expect(overlay.querySelector(".signal-zoom-box")).toBeNull();
  });

  it("toggles lead visibility from cockpit checks", () => {
    const onHideLead = vi.fn();
    const onShowLead = vi.fn();
    const multiLead: SignalDataPayload = {
      ...signalFixture,
      lead_order: ["I", "II", "V2"],
      data: {
        I: [0, 1, 2],
        II: [0, 1, 2],
        V2: [0, 1, 2],
      },
    };

    render(
      <SignalPlots
        signal={multiLead}
        visibleLeads={["II", "V2"]}
        onHideLead={onHideLead}
        onShowLead={onShowLead}
      />,
    );

    expect(screen.getByTestId("signal-show-lead-I")).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByTestId("signal-show-lead-II")).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByTestId("signal-show-lead-II"));
    expect(onHideLead).toHaveBeenCalledWith("II");
    fireEvent.click(screen.getByTestId("signal-show-lead-I"));
    expect(onShowLead).toHaveBeenCalledWith("I");
  });

  it("scales delineation icons from the vertical slider", () => {
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          delineation: { II: { R_peaks: [2] } },
        }}
      />,
    );

    const slider = screen.getByTestId("signal-delineation-icon-slider");
    expect(slider).toHaveValue("1");
    expect(screen.getByTestId("signal-delineation-icon-value")).toHaveTextContent("1");
    const baseRadius = DELINEATION_MARKER_SIZE * 0.72;
    const marker = screen.getByTestId("signal-delineation-II-R_peaks-2");
    expect(marker).toHaveAttribute("r", String(baseRadius));
    fireEvent.change(slider, { target: { value: "2" } });
    expect(screen.getByTestId("signal-delineation-icon-value")).toHaveTextContent("1.25");
    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toHaveAttribute(
      "r",
      String(DELINEATION_MARKER_SIZE * 1.25 * 0.72),
    );
  });

  it("keeps delineation marker radius when plot height changes", () => {
    const { rerender } = render(
      <SignalPlots
        signal={{
          ...signalFixture,
          delineation: { II: { R_peaks: [2] } },
        }}
        plotHeight={81}
      />,
    );
    const baseRadius = DELINEATION_MARKER_SIZE * 0.72;
    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toHaveAttribute("r", String(baseRadius));
    rerender(
      <SignalPlots
        signal={{
          ...signalFixture,
          delineation: { II: { R_peaks: [2] } },
        }}
        plotHeight={486}
      />,
    );
    expect(screen.getByTestId("signal-delineation-II-R_peaks-2")).toHaveAttribute("r", String(baseRadius));
  });

  it("leaves glyph inverse scale unset on plot hosts when viewBox matches width", () => {
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          delineation: { II: { R_peaks: [2] } },
        }}
      />,
    );
    const host = screen.getByTestId("signal-lead-svg").closest(".signal-plot-svg-host");
    expect(host).toBeInstanceOf(HTMLElement);
    expect((host as HTMLElement).style.getPropertyValue("--signal-glyph-inv-x")).toBe("");
  });
});

describe("SignalPlots delineation comparison", () => {
  const labeled: SignalDataPayload = {
    ...signalFixture,
    data: { II: Array.from({ length: 20 }, (_, index) => index) },
    delineation: { II: { T_peaks: [7] } },
    labels: {
      dataset: "ludb",
      record_id: "1",
      diagnoses: [],
      delineation: { II: { P_peaks: [1], R_peaks: [4], T_peaks: [8] } },
      regions: [],
      events: [],
      territories: [],
    },
  };

  it("stacks a second plot with strategy titles and shared GT toggle", () => {
    const onHideLead = vi.fn();
    render(
      <SignalPlots
        signal={labeled}
        comparingDelineation
        primaryDelineationStrategy="NeurokitDwt"
        compareDelineationStrategy="NeurokitProminence"
        compareDelineation={{ II: { T_peaks: [9] } }}
        onHideLead={onHideLead}
      />,
    );

    expect(document.querySelector(".signal-plots-grid-2.is-comparing")).not.toBeNull();
    expect(screen.getByTestId("signal-plot-strategy-title-II")).toHaveTextContent("NeurokitDwt");
    expect(screen.getByTestId("signal-plot-strategy-title-II-compare")).toHaveTextContent("NeurokitProminence");
    expect(screen.getByTestId("signal-compare-svg-II")).toBeInTheDocument();
    expect(screen.getByTestId("signal-delineation-II-T_peaks-7")).toBeInTheDocument();
    expect(screen.getByTestId("signal-delineation-II-compare-T_peaks-9")).toBeInTheDocument();
    expect(screen.getAllByTestId("signal-gt-delineation-II-R_peaks-4")).toHaveLength(2);

    fireEvent.click(screen.getByTestId("signal-show-gt-delineation"));
    expect(screen.queryByTestId("signal-gt-delineation-II-R_peaks-4")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("signal-hide-lead-II"));
    expect(onHideLead).toHaveBeenCalledWith("II");
  });

  it("mirrors index guides and heartbeat boundaries onto the comparison plot", () => {
    render(
      <SignalPlots
        signal={{
          ...labeled,
          heartbeat_boundaries: [2, 8],
        }}
        comparingDelineation
        primaryDelineationStrategy="NeurokitDwt"
        compareDelineationStrategy="NeurokitProminence"
        compareDelineation={{ II: { T_peaks: [9] } }}
        compareHeartbeatBoundaries={[3, 9]}
        indexGuideOverlays={[
          {
            lead: "II",
            points: [1, 4],
            ranges: [],
          },
        ]}
      />,
    );

    expect(screen.getByTestId("signal-index-hover-guide-II-1")).toBeInTheDocument();
    expect(screen.getByTestId("signal-index-hover-guide-II-compare-1")).toBeInTheDocument();
    expect(screen.getByTestId("signal-index-hover-guide-II-4")).toBeInTheDocument();
    expect(screen.getByTestId("signal-index-hover-guide-II-compare-4")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-boundary-II-2")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-boundary-II-compare-3")).toBeInTheDocument();
    expect(screen.getByTestId("signal-heartbeat-boundary-II-compare-9")).toBeInTheDocument();
  });

  it("maps comparison fiducials that use recording coordinates or mismatched lead case", () => {
    render(
      <SignalPlots
        signal={labeled}
        comparingDelineation
        primaryDelineationStrategy="NeurokitDwt"
        compareDelineationStrategy="NeurokitProminence"
        compareDelineation={{ ii: { T_peaks: [25] } }}
        analysisWindowStart={20}
      />,
    );

    expect(screen.getByTestId("signal-delineation-II-compare-T_peaks-5")).toBeInTheDocument();
  });
});

describe("ECG paper grid", () => {
  const grid = __ecgPaperGrid({
    xDomain: [0, 500],
    yDomain: [-1, 1],
    xScale: scaleLinear().domain([0, 500]).range([0, 500]),
    yScale: scaleLinear().domain([-1, 1]).range([200, 0]),
    samplingRate: 500,
    windowStartSample: 0,
    plotLeft: 0,
    plotRight: 500,
    plotTop: 0,
    plotBottom: 200,
  });

  it("uses 0.04 s small squares so five grids are 0.2 s", () => {
    expect(ECG_PAPER_MINOR_SECONDS).toBeCloseTo(0.04, 10);
    expect(ECG_PAPER_MAJOR_SECONDS).toBeCloseTo(0.2, 10);
    expect(ECG_PAPER_MAJOR_SECONDS / ECG_PAPER_MINOR_SECONDS).toBeCloseTo(5, 10);

    for (let index = 1; index < grid.timeSeconds.length; index += 1) {
      expect(grid.timeSeconds[index]! - grid.timeSeconds[index - 1]!).toBeCloseTo(ECG_PAPER_MINOR_SECONDS, 8);
    }
    for (let index = 1; index < grid.majorTimeSeconds.length; index += 1) {
      expect(grid.majorTimeSeconds[index]! - grid.majorTimeSeconds[index - 1]!).toBeCloseTo(ECG_PAPER_MAJOR_SECONDS, 8);
    }
  });

  it("uses 0.1 mV small squares so ten grids are 1 mV and every 5th line is thicker", () => {
    expect(ECG_PAPER_MINOR_MV).toBeCloseTo(0.1, 10);
    expect(ECG_PAPER_MAJOR_MV).toBeCloseTo(0.5, 10);
    expect(ECG_PAPER_MINOR_MV * 10).toBeCloseTo(1, 10);
    expect(ECG_PAPER_MAJOR_MV / ECG_PAPER_MINOR_MV).toBeCloseTo(5, 10);

    for (let index = 1; index < grid.voltages.length; index += 1) {
      expect(grid.voltages[index]! - grid.voltages[index - 1]!).toBeCloseTo(ECG_PAPER_MINOR_MV, 8);
    }
    for (let index = 1; index < grid.majorVoltages.length; index += 1) {
      expect(grid.majorVoltages[index]! - grid.majorVoltages[index - 1]!).toBeCloseTo(ECG_PAPER_MAJOR_MV, 8);
    }
    expect(grid.majorTimeSeconds.every((time) => Math.abs((time / ECG_PAPER_MAJOR_SECONDS) - Math.round(time / ECG_PAPER_MAJOR_SECONDS)) < 1e-8)).toBe(true);
    expect(grid.majorVoltages.every((voltage) => Math.abs((voltage / ECG_PAPER_MAJOR_MV) - Math.round(voltage / ECG_PAPER_MAJOR_MV)) < 1e-8)).toBe(true);
  });

  it("aligns to recording time when the analysis window does not start at 0", () => {
    const shifted = __ecgPaperGrid({
      xDomain: [0, 200],
      yDomain: [-0.5, 0.5],
      xScale: scaleLinear().domain([0, 200]).range([0, 200]),
      yScale: scaleLinear().domain([-0.5, 0.5]).range([100, 0]),
      samplingRate: 500,
      windowStartSample: 15_000,
      plotLeft: 0,
      plotRight: 200,
      plotTop: 0,
      plotBottom: 100,
    });

    expect(shifted.majorTimeSeconds[0]).toBeCloseTo(30, 8);
    expect(shifted.timeSeconds[0]).toBeCloseTo(30, 8);
  });

  it("draws the paper grid on each lead plot", () => {
    render(
      <SignalPlots
        signal={signalFixture}
      />,
    );

    expect(screen.getByTestId("signal-ecg-grid-major-II")).toBeInTheDocument();
    expect(screen.getByTestId("signal-ecg-grid-minor-II")).toBeInTheDocument();
    expect(document.querySelector(".signal-wave")).toHaveClass("signal-wave--black");
  });
});

describe("SignalPlots locked zoom frames", () => {
  function armSvg(svg: Element) {
    Object.defineProperty(svg, "viewBox", {
      configurable: true,
      value: { baseVal: { width: 980, height: DEFAULT_SIGNAL_CHART_HEIGHT } },
    });
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 980,
      bottom: DEFAULT_SIGNAL_CHART_HEIGHT,
      width: 980,
      height: DEFAULT_SIGNAL_CHART_HEIGHT,
      toJSON: () => ({}),
    });
  }

  function dragHorizontally(svg: Element) {
    fireEvent.pointerDown(svg, { button: 0, clientX: 80, clientY: 40, pointerId: 1 });
    act(() => {
      window.dispatchEvent(new PointerEvent("pointermove", {
        bubbles: true,
        clientX: 220,
        clientY: 42,
        pointerId: 1,
      }));
    });
  }

  it("draws the zoom frame on every x-locked lead, and stops when one is unlocked", () => {
    render(
      <SignalPlots
        signal={{
          ...signalFixture,
          lead_order: ["II", "V2"],
          data: {
            II: [0, 1, 2, 3, 4, 5],
            V2: [1, 2, 3, 4, 5, 6],
          },
        }}
      />,
    );

    const leadIi = screen.getByTestId("signal-lead-svg");
    armSvg(leadIi);
    dragHorizontally(leadIi);

    const overlays = screen.getAllByTestId("signal-zoom-overlay");
    expect(overlays).toHaveLength(2);
    for (const overlay of overlays) {
      expect(overlay).toHaveAttribute("data-zoom-mode", "x");
    }
    expect(screen.getByTestId("signal-plot-card-II").querySelector("[data-testid='signal-zoom-overlay']")).not.toBeNull();
    expect(screen.getByTestId("signal-plot-card-V2").querySelector("[data-testid='signal-zoom-overlay']")).not.toBeNull();

    act(() => {
      window.dispatchEvent(new PointerEvent("pointerup", {
        bubbles: true,
        clientX: 220,
        clientY: 42,
        pointerId: 1,
      }));
    });
    fireEvent.click(screen.getByRole("button", { name: "Toggle X lock for lead V2" }));

    armSvg(screen.getByTestId("signal-lead-svg"));
    dragHorizontally(screen.getByTestId("signal-lead-svg"));

    expect(screen.getByTestId("signal-plot-card-II").querySelector("[data-testid='signal-zoom-overlay']")).not.toBeNull();
    expect(screen.getByTestId("signal-plot-card-V2").querySelector("[data-testid='signal-zoom-overlay']")).toBeNull();
    expect(screen.getByTestId("signal-zoom-overlay")).toHaveAttribute("data-zoom-mode", "x");
  });
});
