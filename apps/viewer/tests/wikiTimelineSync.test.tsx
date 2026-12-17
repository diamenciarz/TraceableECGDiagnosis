import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useMemo, useState } from "react";

import { SignalPlots } from "../src/components/signal/SignalPlots";
import { createWikiEventBus } from "../src/components/wiki/wikiEventBus";
import { WikiTimelinePane } from "../src/components/wiki/WikiTimelinePane";
import type { DiagnosisTimelinePayload, SignalDataPayload, SignalFocusRequest } from "../src/types";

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
});

const timeline: DiagnosisTimelinePayload = {
  n_samples: 20,
  diagnoses: [{ name: "STEMI", kind: "boolean" }],
  heartbeats: [{ start_sample: 0, end_sample: 20, r_peak: 10 }],
  values: { STEMI: [true] },
  cached_ranges: [{ start_sample: 0, end_sample: 20 }],
};

const signal: SignalDataPayload = {
  signal_id: "signal-1",
  source_kind: "builtin",
  label: "Fixture Signal",
  sampling_rate: 100,
  lead_order: ["II"],
  data: { II: Array.from({ length: 20 }, (_, index) => index) },
  n_samples: 20,
  diagnosis_timeline: timeline,
};

const harnessBus: { current: ReturnType<typeof createWikiEventBus> | null } = { current: null };

function SyncHarness({
  showTimeline = true,
  hideDiagnosisTimeline = true,
}: {
  showTimeline?: boolean;
  hideDiagnosisTimeline?: boolean;
}) {
  const bus = useMemo(() => createWikiEventBus(), []);
  harnessBus.current = bus;
  const [focus, setFocus] = useState<SignalFocusRequest | null>(null);
  const [timelineOpen, setTimelineOpen] = useState(showTimeline);
  return (
    <div>
      <SignalPlots
        signal={signal}
        hideDiagnosisTimeline={hideDiagnosisTimeline}
        wikiEventBus={bus}
        wikiTabId="signal"
        focusRequest={focus}
      />
      {timelineOpen ? (
        <WikiTimelinePane
          payload={timeline}
          samplingRate={100}
          wikiEventBus={bus}
          wikiTabId="timeline"
        />
      ) : null}
      <button type="button" data-testid="zoom-signal" onClick={() => setFocus({ token: Date.now(), start: 2, end: 8 })}>
        zoom
      </button>
      <button type="button" data-testid="toggle-timeline" onClick={() => setTimelineOpen((current) => !current)}>
        toggle
      </button>
      <span data-testid="bus-subscribers">{bus.subscriberCount("x-domain")}</span>
    </div>
  );
}

describe("wiki timeline x-axis sync", () => {
  it("keeps a locked timeline in sync with signal zoom and the reverse", () => {
    render(<SyncHarness />);
    expect(screen.getByTestId("wiki-timeline-pane")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("zoom-signal"));
    expect(screen.getByTestId("signal-plots-shell")).toHaveAttribute("data-x-domain", "2:8");
    expect(screen.getByTestId("signal-diagnosis-timeline-align")).toHaveAttribute("data-x-domain", "2:8");

    const plot = screen.getByTestId("signal-diagnosis-timeline-plot");
    fireEvent.pointerDown(plot, { button: 2, clientX: 120, pointerId: 1 });
    act(() => {
      window.dispatchEvent(new PointerEvent("pointermove", { clientX: 40, button: 2, buttons: 2, bubbles: true }));
      window.dispatchEvent(new PointerEvent("pointerup", { clientX: 40, button: 2, bubbles: true }));
    });
    const signalDomain = screen.getByTestId("signal-plots-shell").getAttribute("data-x-domain");
    const timelineDomain = screen.getByTestId("signal-diagnosis-timeline-align").getAttribute("data-x-domain");
    expect(signalDomain).toBe(timelineDomain);
    expect(signalDomain).not.toBe("2:8");
  });

  it("throws nothing after closing Timeline and leaves no subscriber", async () => {
    render(<SyncHarness />);
    fireEvent.click(screen.getByTestId("toggle-timeline"));
    expect(screen.queryByTestId("wiki-timeline-pane")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(harnessBus.current?.subscriberCount("x-domain")).toBe(1);
    });
    expect(() => fireEvent.click(screen.getByTestId("zoom-signal"))).not.toThrow();
    expect(screen.getByTestId("signal-plots-shell")).toHaveAttribute("data-x-domain", "2:8");
  });

  it("renders Timeline alone without errors", () => {
    expect(() => {
      render(<WikiTimelinePane payload={timeline} samplingRate={100} />);
    }).not.toThrow();
    expect(screen.getByTestId("wiki-timeline-pane")).toBeInTheDocument();
  });

  it("reopening Timeline picks up the signal's current domain", () => {
    render(<SyncHarness showTimeline={false} />);
    fireEvent.click(screen.getByTestId("zoom-signal"));
    expect(screen.getByTestId("signal-plots-shell")).toHaveAttribute("data-x-domain", "2:8");
    fireEvent.click(screen.getByTestId("toggle-timeline"));
    expect(screen.getByTestId("signal-diagnosis-timeline-align")).toHaveAttribute("data-x-domain", "2:8");
  });

  it("hides the in-tab timeline in the clinician Signal tab", () => {
    render(<SyncHarness showTimeline={false} hideDiagnosisTimeline />);
    expect(screen.queryByTestId("signal-diagnosis-timeline-split")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-diagnosis-timeline")).not.toBeInTheDocument();
  });

  it("keeps the timeline under the plots in developer mode", () => {
    render(
      <SignalPlots
        signal={signal}
        analysisNSamples={20}
        analysisWindowStart={0}
        analysisWindowEnd={20}
        onAnalysisWindowCommit={() => undefined}
      />,
    );
    expect(screen.getByTestId("signal-diagnosis-timeline-split")).toBeInTheDocument();
  });
});
