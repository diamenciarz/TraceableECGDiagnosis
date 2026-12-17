export type PlotZoomMode = "x" | "y" | "xy" | "pan";

export type PlotZoomPreview = {
  mode: "x" | "y" | "xy";
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
};

export const MIN_PLOT_ZOOM_DRAG_PX = 8;
export const PLOT_ZOOM_DIAGONAL_RATIO = 0.2;

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value));
}

export function pointerToSvgCoordinates(svg: SVGSVGElement, clientX: number, clientY: number): [number, number] {
  const bounds = svg.getBoundingClientRect();
  const viewBox = svg.viewBox.baseVal;
  const userWidth = viewBox && viewBox.width > 0 ? viewBox.width : bounds.width;
  const userHeight = viewBox && viewBox.height > 0 ? viewBox.height : bounds.height;
  return [
    ((clientX - bounds.left) / Math.max(1, bounds.width)) * userWidth,
    ((clientY - bounds.top) / Math.max(1, bounds.height)) * userHeight,
  ];
}

export function resolvePlotZoomMode(dx: number, dy: number, shiftKey: boolean): PlotZoomMode | null {
  if (shiftKey) {
    return Math.max(Math.abs(dx), Math.abs(dy)) >= 2 ? "pan" : null;
  }
  const absX = Math.abs(dx);
  const absY = Math.abs(dy);
  const maxDistance = Math.max(absX, absY);
  if (maxDistance < 2) {
    return null;
  }
  const minDistance = Math.min(absX, absY);
  if (maxDistance > 0 && minDistance / maxDistance > PLOT_ZOOM_DIAGONAL_RATIO) {
    return "xy";
  }
  return absX >= absY ? "x" : "y";
}

export function buildPlotZoomPreview(
  drag: {
    mode: PlotZoomMode | null;
    startX: number;
    startY: number;
    currentX: number;
    currentY: number;
  } | null,
  plot: { left: number; right: number; top: number; bottom: number },
): PlotZoomPreview | null {
  if (!drag?.mode || drag.mode === "pan") {
    return null;
  }
  const startX = clamp(drag.startX, plot.left, plot.right);
  const currentX = clamp(drag.currentX, plot.left, plot.right);
  const startY = clamp(drag.startY, plot.top, plot.bottom);
  const currentY = clamp(drag.currentY, plot.top, plot.bottom);
  return {
    mode: drag.mode,
    xMin: Math.min(startX, currentX),
    xMax: Math.max(startX, currentX),
    yMin: Math.min(startY, currentY),
    yMax: Math.max(startY, currentY),
  };
}
