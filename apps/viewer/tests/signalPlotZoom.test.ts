import { describe, expect, it } from "vitest";

import {
  PLOT_ZOOM_DIAGONAL_RATIO,
  buildPlotZoomPreview,
  resolvePlotZoomMode,
} from "../src/utils/signalPlotZoom";

const PLOT = { left: 40, right: 200, top: 6, bottom: 100 };

describe("resolvePlotZoomMode", () => {
  it("picks time, voltage, or both from drag direction", () => {
    expect(resolvePlotZoomMode(12, 0, false)).toBe("x");
    expect(resolvePlotZoomMode(0, 12, false)).toBe("y");
    expect(resolvePlotZoomMode(12, 12, false)).toBe("xy");
    expect(resolvePlotZoomMode(10, 10 * PLOT_ZOOM_DIAGONAL_RATIO, false)).toBe("x");
    expect(resolvePlotZoomMode(10, 10 * PLOT_ZOOM_DIAGONAL_RATIO + 0.1, false)).toBe("xy");
  });

  it("treats Shift-drag as pan after a tiny move", () => {
    expect(resolvePlotZoomMode(8, 3, true)).toBe("pan");
    expect(resolvePlotZoomMode(1, 0, true)).toBeNull();
    expect(resolvePlotZoomMode(1, 0, false)).toBeNull();
  });
});

describe("buildPlotZoomPreview", () => {
  it("returns null for pan or an empty drag", () => {
    expect(buildPlotZoomPreview(null, PLOT)).toBeNull();
    expect(buildPlotZoomPreview({
      mode: "pan",
      startX: 50,
      startY: 20,
      currentX: 80,
      currentY: 40,
    }, PLOT)).toBeNull();
    expect(buildPlotZoomPreview({
      mode: null,
      startX: 50,
      startY: 20,
      currentX: 80,
      currentY: 40,
    }, PLOT)).toBeNull();
  });

  it("clamps the selection to the plot box and orders min/max", () => {
    expect(buildPlotZoomPreview({
      mode: "xy",
      startX: 10,
      startY: 120,
      currentX: 240,
      currentY: 2,
    }, PLOT)).toEqual({
      mode: "xy",
      xMin: 40,
      xMax: 200,
      yMin: 6,
      yMax: 100,
    });
    expect(buildPlotZoomPreview({
      mode: "x",
      startX: 90,
      startY: 40,
      currentX: 60,
      currentY: 70,
    }, PLOT)).toEqual({
      mode: "x",
      xMin: 60,
      xMax: 90,
      yMin: 40,
      yMax: 70,
    });
  });
});
