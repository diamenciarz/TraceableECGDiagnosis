import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { SignalMainPane } from "../src/components/SignalMainPane";
import type { SignalDataPayload } from "../src/types";
import { demoDifficultyBadge } from "../src/utils/demoDifficulty";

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

function payload(level: string | undefined): SignalDataPayload {
  return {
    signal_id: "uploaded:staff_iii/039c",
    source_kind: "uploaded",
    label: "039c",
    sampling_rate: 1000,
    lead_order: [],
    data: {},
    labels: {
      diagnoses: [],
      regions: [],
      events: [],
      territories: [],
      ...(level ? { ground_truth: { demo_difficulty: level } } : {}),
    },
  };
}

function renderPane(level: string | undefined, hideGroundTruth = false) {
  return render(
    <SignalMainPane
      signalPayload={null}
      rawSignalPayload={payload(level)}
      selectedRule={null}
      hoverTraceOverlays={[]}
      hoverIndexGuideOverlays={[]}
      pinnedTraceOverlays={[]}
      focusRequest={null}
      plotHeight={120}
      onPlotHeightChange={() => undefined}
      onStartLiveReplay={() => undefined}
      hideGroundTruth={hideGroundTruth}
    />,
  );
}

describe("demo difficulty badge", () => {
  it("shows the user-only level for the selected signal", () => {
    expect(demoDifficultyBadge(payload("most_suggestive").labels)).toBe("Demo: most suggestive context");
    expect(demoDifficultyBadge(payload("intermediate").labels)).toBe("Demo: intermediate context");
    expect(demoDifficultyBadge(payload("least_suggestive").labels)).toBe("Demo: least suggestive context");
    expect(demoDifficultyBadge(payload("baseline").labels)).toBe("Demo: healthy baseline");
    expect(demoDifficultyBadge(payload(undefined).labels)).toBeNull();

    renderPane("most_suggestive");
    expect(screen.getByTestId("demo-difficulty-badge")).toHaveTextContent("Demo: most suggestive context");
    expect(screen.queryByTestId("live-replay-form")).toBeNull();
    cleanup();

    renderPane("baseline");
    expect(screen.getByTestId("demo-difficulty-badge")).toHaveTextContent("Demo: healthy baseline");
    cleanup();

    renderPane("intermediate");
    expect(screen.getByTestId("demo-difficulty-badge")).toHaveTextContent("Demo: intermediate context");
    cleanup();

    renderPane("least_suggestive");
    expect(screen.getByTestId("demo-difficulty-badge")).toHaveTextContent("Demo: least suggestive context");
    cleanup();

    renderPane(undefined);
    expect(screen.queryByTestId("demo-difficulty-badge")).toBeNull();
  });

  it("hides the badge when hideGroundTruth is set", () => {
    renderPane("most_suggestive", true);
    expect(screen.queryByTestId("demo-difficulty-badge")).toBeNull();
  });
});
