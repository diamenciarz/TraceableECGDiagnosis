import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DiagnosisTimeline } from "../src/components/signal/DiagnosisTimeline";
import { SignalPlots } from "../src/components/signal/SignalPlots";
import type { DiagnosisTimelinePayload, SignalDataPayload } from "../src/types";
import {
  DIAGNOSIS_BOOLEAN_TRUE,
  DIAGNOSIS_TIMELINE_ROW_HEIGHT,
} from "../src/utils/diagnosisTimeline";

if (typeof globalThis.PointerEvent === "undefined") {
  class PointerEventPolyfill extends MouseEvent {
    pointerId: number;
    constructor(type: string, init: MouseEventInit & { pointerId?: number } = {}) {
      super(type, init);
      this.pointerId = init.pointerId ?? 1;
    }
  }
  globalThis.PointerEvent = PointerEventPolyfill as unknown as typeof PointerEvent;
}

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
  vi.restoreAllMocks();
});

beforeEach(() => {
  HTMLElement.prototype.setPointerCapture = vi.fn();
  HTMLElement.prototype.releasePointerCapture = vi.fn();
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function mockRect(this: Element) {
    const testId = this.getAttribute("data-testid");
    if (testId === "signal-plots-shell") {
      return rect(0, 0, 800, 400);
    }
    if (testId === "signal-top-panel") {
      return rect(0, 0, 800, 80);
    }
    return rect(0, 0, 800, 40);
  });
});

function rect(x: number, y: number, width: number, height: number): DOMRect {
  return {
    x,
    y,
    width,
    height,
    top: y,
    left: x,
    bottom: y + height,
    right: x + width,
    toJSON() {
      return {};
    },
  } as DOMRect;
}

const timeline: DiagnosisTimelinePayload = {
  n_samples: 1000,
  diagnoses: [{ name: "STEMI", kind: "boolean" }],
  heartbeats: [
    { start_sample: 0, end_sample: 200, r_peak: 100 },
    { start_sample: 200, end_sample: 400, r_peak: 300 },
    { start_sample: 400, end_sample: 800, r_peak: 600 },
  ],
  values: { STEMI: [true, false, null] },
  cached_ranges: [{ start_sample: 0, end_sample: 400 }],
};

const signal: SignalDataPayload = {
  signal_id: "signal-1",
  source_kind: "builtin",
  label: "Fixture Signal",
  sampling_rate: 100,
  lead_order: ["II"],
  data: { II: Array.from({ length: 20 }, (_, index) => index) },
  n_samples: 1000,
  diagnosis_timeline: timeline,
};

function renderPlots() {
  const view = render(
    <SignalPlots
      signal={signal}
      analysisNSamples={1000}
      analysisWindowStart={0}
      analysisWindowEnd={20}
      onAnalysisWindowCommit={() => undefined}
    />,
  );
  return view;
}

function openTimeline() {
  dragSplitTo(240);
}

function dragSplitTo(clientY: number) {
  const split = screen.getByTestId("signal-diagnosis-timeline-split");
  fireEvent.pointerDown(split, { clientY, pointerId: 1, buttons: 1 });
  fireEvent.pointerUp(split, { clientY, pointerId: 1 });
}

describe("Diagnosis timeline split", () => {
  it("keeps the plot hidden until the split below the analysis window is dragged", () => {
    renderPlots();
    expect(screen.getByTestId("signal-analysis-window")).toBeInTheDocument();
    expect(screen.getByTestId("signal-diagnosis-timeline-split")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-diagnosis-timeline")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-plot-card-II")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-diagnosis-timeline-split"));
    expect(screen.queryByTestId("signal-diagnosis-timeline")).not.toBeInTheDocument();
  });

  it("shows boolean-true cells in red", () => {
    renderPlots();
    openTimeline();
    expect(screen.getByTestId("signal-diagnosis-timeline")).toBeInTheDocument();
    const present = screen.getByTestId("signal-diagnosis-timeline-cell-STEMI-0");
    expect(present).toHaveAttribute("data-present", "true");
    expect(present.getAttribute("fill")).toBe(DIAGNOSIS_BOOLEAN_TRUE);
    expect(screen.queryByTestId("signal-diagnosis-timeline-cell-STEMI-1")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-diagnosis-timeline-boundary-0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-diagnosis-timeline-boundary-200")).toBeInTheDocument();
  });

  it("hides the timeline when dragged almost shut", () => {
    renderPlots();
    openTimeline();
    expect(screen.getByTestId("signal-diagnosis-timeline")).toBeInTheDocument();
    dragSplitTo(90);
    expect(screen.queryByTestId("signal-diagnosis-timeline")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-plot-card-II")).toBeInTheDocument();
  });

  it("hides lead plots when the timeline is dragged to the bottom", () => {
    renderPlots();
    openTimeline();
    dragSplitTo(390);
    expect(screen.getByTestId("signal-diagnosis-timeline")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-bottom-panel")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-plot-card-II")).not.toBeInTheDocument();
  });

  it("locks the timeline x-axis to the lead plots by default", () => {
    renderPlots();
    openTimeline();
    const lock = screen.getByTestId("signal-diagnosis-timeline-x-lock");
    expect(lock).toHaveAttribute("aria-pressed", "true");
    const align = screen.getByTestId("signal-diagnosis-timeline-align");
    expect(align).toHaveAttribute("data-x-locked", "true");
    fireEvent.click(lock);
    expect(lock).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByTestId("signal-diagnosis-timeline-align")).toHaveAttribute("data-x-locked", "false");
  });

  it("keeps later diagnosis rows in the scrollable plot so scrolling down still shows the grid", () => {
    const diagnoses = Array.from({ length: 20 }, (_, index) => ({
      name: `Dx_${index}`,
      kind: "boolean" as const,
    }));
    const payload: DiagnosisTimelinePayload = {
      n_samples: 400,
      diagnoses,
      heartbeats: [{ start_sample: 0, end_sample: 200, r_peak: 100 }],
      values: Object.fromEntries(diagnoses.map((item) => [item.name, [true]])),
      cached_ranges: [{ start_sample: 0, end_sample: 400 }],
    };
    render(
      <DiagnosisTimeline
        payload={payload}
        samplingRate={100}
        height={80}
        xLocked
        onToggleXLock={() => undefined}
        xDomain={[0, 399]}
        onXDomainChange={() => undefined}
        onXReset={() => undefined}
      />,
    );
    const contentHeight = diagnoses.length * DIAGNOSIS_TIMELINE_ROW_HEIGHT;
    const plot = document.querySelector(".signal-diagnosis-timeline-plot") as HTMLElement;
    const svg = document.querySelector(".signal-diagnosis-timeline-svg") as SVGElement;
    expect(plot).toHaveStyle({ height: `${contentHeight}px` });
    expect(svg).toHaveAttribute("height", String(contentHeight));
    expect(screen.getByTestId("signal-diagnosis-timeline-cell-Dx_19-0")).toBeInTheDocument();
    const scroller = document.querySelector(".signal-diagnosis-timeline-scroll") as HTMLElement;
    scroller.scrollTop = contentHeight;
    fireEvent.scroll(scroller);
    expect(screen.getByTestId("signal-diagnosis-timeline-cell-Dx_19-0")).toBeInTheDocument();
    expect(screen.getByTestId("signal-diagnosis-timeline-boundary-0")).toBeInTheDocument();
  });

  it("shows timeline cells for the current analysis window after it moves later in the recording", () => {
    const moved: SignalDataPayload = {
      ...signal,
      data: { II: Array.from({ length: 20 }, (_, index) => index) },
      n_samples: 1000,
      diagnosis_timeline: {
        ...timeline,
        values: { STEMI: [false, true, null] },
      },
    };
    render(
      <SignalPlots
        signal={moved}
        analysisNSamples={1000}
        analysisWindowStart={200}
        analysisWindowEnd={220}
        onAnalysisWindowCommit={() => undefined}
      />,
    );
    openTimeline();
    expect(screen.getByTestId("signal-diagnosis-timeline-cell-STEMI-1")).toBeInTheDocument();
    expect(screen.queryByTestId("signal-diagnosis-timeline-cell-STEMI-0")).not.toBeInTheDocument();
  });

  it("scales the timeline plot to the ECG data width when X-locked", () => {
    render(
      <DiagnosisTimeline
        payload={timeline}
        samplingRate={100}
        height={160}
        xLocked
        onToggleXLock={() => undefined}
        xDomain={[0, 399]}
        onXDomainChange={() => undefined}
        onXReset={() => undefined}
        alignInnerWidth={360}
      />,
    );
    const svg = document.querySelector(".signal-diagnosis-timeline-svg") as SVGElement;
    expect(svg).toHaveAttribute("width", "100%");
    expect(svg.getAttribute("viewBox")).toMatch(/^0 0 360 /);
    expect(svg).toHaveStyle({ width: "100%" });
  });
});
