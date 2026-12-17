import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { SignalMainPane } from "../src/components/SignalMainPane";
import {
  DELINEATION_ICON_SCALES,
  DEFAULT_SIGNAL_ICON_SCALE,
} from "../src/components/signal/signalIconScale";
import type { SignalDataPayload } from "../src/types";
import {
  normalizeUiPreferences,
  UI_PREFERENCES_STORAGE_KEY,
  writeLocalUiPreferences,
} from "../src/utils/uiPreferences";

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
  window.localStorage.removeItem(UI_PREFERENCES_STORAGE_KEY);
});

function minimalSignal(): SignalDataPayload {
  return {
    signal_id: "test:001",
    source_kind: "uploaded",
    label: "001",
    sampling_rate: 500,
    lead_order: ["II"],
    data: { II: [0, 1, 2, 3, 4] },
    labels: {
      diagnoses: [],
      regions: [],
      events: [],
      territories: [],
    },
  };
}

describe("signal icon scale preference", () => {
  it("ignores a legacy signal_view_mode key without error", () => {
    const legacy = { signal_view_mode: "strip" } as Record<string, unknown>;
    expect(() => normalizeUiPreferences(legacy)).not.toThrow();
    expect(normalizeUiPreferences(legacy).signal_icon_scale).toBe(
      DEFAULT_SIGNAL_ICON_SCALE,
    );
  });

  it("persists signal_icon_scale in UI preferences", () => {
    writeLocalUiPreferences(normalizeUiPreferences({ signal_icon_scale: 1.25 }));
    expect(normalizeUiPreferences({ signal_icon_scale: 1.25 }).signal_icon_scale).toBe(1.25);
    expect(normalizeUiPreferences({}).signal_icon_scale).toBe(DEFAULT_SIGNAL_ICON_SCALE);
  });

  it("does not render a strip vs 12-lead toggle", () => {
    const payload = minimalSignal();
    render(
      <SignalMainPane
        signalPayload={payload}
        rawSignalPayload={payload}
        selectedRule={null}
        hoverTraceOverlays={[]}
        hoverIndexGuideOverlays={[]}
        pinnedTraceOverlays={[]}
        focusRequest={null}
        plotHeight={120}
        onPlotHeightChange={() => undefined}
        signalIconScale={1}
        onSignalIconScaleChange={() => undefined}
      />,
    );
    expect(screen.queryByTestId("signal-view-mode-strip")).not.toBeInTheDocument();
    expect(screen.queryByTestId("signal-view-mode-twelve-lead")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-plot-card-II")).toBeInTheDocument();
  });

  it("keeps icon size when the pane remounts with the same preference", () => {
    const payload = minimalSignal();
    const view = render(
      <SignalMainPane
        signalPayload={payload}
        rawSignalPayload={payload}
        selectedRule={null}
        hoverTraceOverlays={[]}
        hoverIndexGuideOverlays={[]}
        pinnedTraceOverlays={[]}
        focusRequest={null}
        plotHeight={120}
        onPlotHeightChange={() => undefined}
        signalIconScale={1.25}
        onSignalIconScaleChange={() => undefined}
      />,
    );
    expect(screen.getByTestId("signal-delineation-icon-value")).toHaveTextContent("1.25");
    view.unmount();
    render(
      <SignalMainPane
        signalPayload={payload}
        rawSignalPayload={payload}
        selectedRule={null}
        hoverTraceOverlays={[]}
        hoverIndexGuideOverlays={[]}
        pinnedTraceOverlays={[]}
        focusRequest={null}
        plotHeight={120}
        onPlotHeightChange={() => undefined}
        signalIconScale={1.25}
        onSignalIconScaleChange={() => undefined}
      />,
    );
    expect(screen.getByTestId("signal-delineation-icon-value")).toHaveTextContent("1.25");
    expect(DELINEATION_ICON_SCALES).toContain(1.25);
  });
});
