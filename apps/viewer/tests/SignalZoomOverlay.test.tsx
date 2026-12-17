import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { SignalZoomOverlay } from "../src/components/signal/SignalZoomOverlay";
import type { PlotZoomPreview } from "../src/utils/signalPlotZoom";

afterEach(() => {
  cleanup();
});

const PLOT = {
  plotLeft: 10,
  plotRight: 210,
  plotTop: 8,
  plotBottom: 108,
};

function renderOverlay(preview: PlotZoomPreview | null, shade?: { shadeX?: boolean; shadeY?: boolean }) {
  return render(
    <svg>
      <SignalZoomOverlay preview={preview} {...PLOT} {...shade} />
    </svg>,
  );
}

describe("SignalZoomOverlay", () => {
  it("shades left and right of a time selection and draws vertical guides", () => {
    const { container } = renderOverlay({
      mode: "x",
      xMin: 50,
      xMax: 120,
      yMin: 20,
      yMax: 80,
    });
    const overlay = container.querySelector('[data-testid="signal-zoom-overlay"]');
    expect(overlay).toHaveAttribute("data-zoom-mode", "x");
    expect(container.querySelectorAll(".signal-zoom-mask")).toHaveLength(2);
    expect(container.querySelectorAll("line.signal-zoom-guide")).toHaveLength(2);
    expect(container.querySelector(".signal-zoom-box")).toBeNull();
  });

  it("shades above and below a voltage selection and draws horizontal guides", () => {
    const { container } = renderOverlay({
      mode: "y",
      xMin: 50,
      xMax: 120,
      yMin: 30,
      yMax: 70,
    });
    expect(container.querySelector('[data-testid="signal-zoom-overlay"]')).toHaveAttribute("data-zoom-mode", "y");
    expect(container.querySelectorAll(".signal-zoom-mask")).toHaveLength(2);
    expect(container.querySelectorAll("line.signal-zoom-guide")).toHaveLength(2);
    expect(container.querySelector(".signal-zoom-box")).toBeNull();
  });

  it("shades only outside a diagonal selection and leaves the interior unfilled", () => {
    const { container } = renderOverlay({
      mode: "xy",
      xMin: 50,
      xMax: 140,
      yMin: 25,
      yMax: 80,
    });
    const overlay = container.querySelector('[data-testid="signal-zoom-overlay"]');
    expect(overlay).toHaveAttribute("data-zoom-mode", "xy");
    expect(container.querySelectorAll(".signal-zoom-mask")).toHaveLength(4);
    expect(container.querySelector(".signal-zoom-box")).toBeNull();
    const frame = container.querySelector("rect.signal-zoom-guide");
    expect(frame).not.toBeNull();
    expect(frame).toHaveAttribute("fill", "none");
    expect(frame).toHaveAttribute("x", "50");
    expect(frame).toHaveAttribute("y", "25");
    expect(frame).toHaveAttribute("width", "90");
    expect(frame).toHaveAttribute("height", "55");
  });

  it("falls back to a time-only overlay when voltage shading is locked off", () => {
    const { container } = renderOverlay({
      mode: "xy",
      xMin: 50,
      xMax: 140,
      yMin: 25,
      yMax: 80,
    }, { shadeX: true, shadeY: false });
    expect(container.querySelector('[data-testid="signal-zoom-overlay"]')).toHaveAttribute("data-zoom-mode", "x");
    expect(container.querySelectorAll(".signal-zoom-mask")).toHaveLength(2);
    expect(container.querySelectorAll("line.signal-zoom-guide")).toHaveLength(2);
  });

  it("renders nothing without a preview", () => {
    const { container } = renderOverlay(null);
    expect(container.querySelector('[data-testid="signal-zoom-overlay"]')).toBeNull();
  });
});
