import type { PlotZoomPreview } from "../../utils/signalPlotZoom";

type SignalZoomOverlayProps = {
  preview: PlotZoomPreview | null;
  plotLeft: number;
  plotRight: number;
  plotTop: number;
  plotBottom: number;
  shadeX?: boolean;
  shadeY?: boolean;
};

function maskRect(
  x: number,
  y: number,
  width: number,
  height: number,
  key: string,
) {
  if (width <= 0 || height <= 0) {
    return null;
  }
  return <rect key={key} x={x} y={y} width={width} height={height} className="signal-zoom-mask" />;
}

export function SignalZoomOverlay({
  preview,
  plotLeft,
  plotRight,
  plotTop,
  plotBottom,
  shadeX = true,
  shadeY = true,
}: SignalZoomOverlayProps) {
  if (!preview) {
    return null;
  }
  const shadeTime = (preview.mode === "x" || preview.mode === "xy") && shadeX;
  const shadeVoltage = (preview.mode === "y" || preview.mode === "xy") && shadeY;
  if (!shadeTime && !shadeVoltage) {
    return null;
  }
  const { xMin, xMax, yMin, yMax } = preview;
  const plotWidth = Math.max(0, plotRight - plotLeft);
  const plotHeight = Math.max(0, plotBottom - plotTop);

  if (shadeTime && shadeVoltage) {
    return (
      <g className="signal-zoom-overlay" data-testid="signal-zoom-overlay" data-zoom-mode="xy">
        {maskRect(plotLeft, plotTop, plotWidth, yMin - plotTop, "top")}
        {maskRect(plotLeft, yMax, plotWidth, plotBottom - yMax, "bottom")}
        {maskRect(plotLeft, yMin, xMin - plotLeft, yMax - yMin, "left")}
        {maskRect(xMax, yMin, plotRight - xMax, yMax - yMin, "right")}
        <rect
          x={xMin}
          y={yMin}
          width={Math.max(0, xMax - xMin)}
          height={Math.max(0, yMax - yMin)}
          fill="none"
          className="signal-zoom-guide"
        />
      </g>
    );
  }

  if (shadeTime) {
    return (
      <g className="signal-zoom-overlay" data-testid="signal-zoom-overlay" data-zoom-mode="x">
        {maskRect(plotLeft, plotTop, xMin - plotLeft, plotHeight, "left")}
        {maskRect(xMax, plotTop, plotRight - xMax, plotHeight, "right")}
        <line x1={xMin} x2={xMin} y1={plotTop} y2={plotBottom} className="signal-zoom-guide" />
        <line x1={xMax} x2={xMax} y1={plotTop} y2={plotBottom} className="signal-zoom-guide" />
      </g>
    );
  }

  return (
    <g className="signal-zoom-overlay" data-testid="signal-zoom-overlay" data-zoom-mode="y">
      {maskRect(plotLeft, plotTop, plotWidth, yMin - plotTop, "top")}
      {maskRect(plotLeft, yMax, plotWidth, plotBottom - yMax, "bottom")}
      <line x1={plotLeft} x2={plotRight} y1={yMin} y2={yMin} className="signal-zoom-guide" />
      <line x1={plotLeft} x2={plotRight} y1={yMax} y2={yMax} className="signal-zoom-guide" />
    </g>
  );
}
