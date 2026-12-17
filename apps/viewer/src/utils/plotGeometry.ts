/** Shared lead-plot geometry. Domain math that still differs between callers stays in those files. */

export type PlotDomain = [number, number];

export const PLOT_MIN_Y_SPAN = 1e-6;

export function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value));
}

export function normalizeDomain([start, end]: PlotDomain): PlotDomain {
  return start <= end ? [start, end] : [end, start];
}

export function clampYDomain(domain: PlotDomain, baseDomain: PlotDomain): PlotDomain {
  const [baseStart, baseEnd] = normalizeDomain(baseDomain);
  const baseSpan = Math.max(PLOT_MIN_Y_SPAN, baseEnd - baseStart);
  let span = Math.max(PLOT_MIN_Y_SPAN, domain[1] - domain[0]);
  span = Math.min(span, baseSpan);
  const halfSpan = span / 2;
  const minCenter = baseStart + halfSpan;
  const maxCenter = baseEnd - halfSpan;
  const rawCenter = (domain[0] + domain[1]) / 2;
  const center = clamp(rawCenter, minCenter, Math.max(minCenter, maxCenter));
  return [center - halfSpan, center + halfSpan];
}

export function panYDomain(
  domain: PlotDomain,
  baseDomain: PlotDomain,
  dy: number,
  plotHeight: number,
): PlotDomain {
  const span = Math.max(PLOT_MIN_Y_SPAN, domain[1] - domain[0]);
  const delta = (dy / Math.max(1, plotHeight)) * span;
  return clampYDomain([domain[0] + delta, domain[1] + delta], baseDomain);
}

export function trianglePath(cx: number, cy: number, size: number, direction: "up" | "down"): string {
  const half = size;
  const height = size * 1.15;
  if (direction === "up") {
    return `M ${cx} ${cy - height} L ${cx + half} ${cy + height * 0.55} L ${cx - half} ${cy + height * 0.55} Z`;
  }
  return `M ${cx} ${cy + height} L ${cx + half} ${cy - height * 0.55} L ${cx - half} ${cy - height * 0.55} Z`;
}

export function formatAxisNumber(value: number): string {
  if (!Number.isFinite(value)) {
    return "0";
  }
  const abs = Math.abs(value);
  if (abs >= 100) {
    return value.toFixed(0);
  }
  if (abs >= 10) {
    return value.toFixed(1);
  }
  if (abs >= 1) {
    return value.toFixed(2);
  }
  return value.toFixed(3);
}

/** Keep a domain inside the recording. A span of 1 sample or less is only clamped, not widened. */
export function clampPlotDomain(domain: PlotDomain, fullDomain: PlotDomain): PlotDomain {
  const [fullStart, fullEnd] = fullDomain;
  const span = domain[1] - domain[0];
  if (span <= 1) {
    return [Math.max(fullStart, domain[0]), Math.min(fullEnd, domain[1])];
  }

  let start = domain[0];
  let end = domain[1];
  if (start < fullStart) {
    end += fullStart - start;
    start = fullStart;
  }
  if (end > fullEnd) {
    start -= end - fullEnd;
    end = fullEnd;
  }

  start = Math.max(fullStart, start);
  end = Math.min(fullEnd, end);
  if (end - start < 1) {
    return [start, Math.min(fullEnd, start + 1)];
  }
  return [start, end];
}

export function zoomYDomainByFractions(
  domain: PlotDomain,
  baseDomain: PlotDomain,
  topFraction: number,
  bottomFraction: number,
): PlotDomain {
  const [start, end] = domain;
  const span = Math.max(PLOT_MIN_Y_SPAN, end - start);
  const topValue = end - topFraction * span;
  const bottomValue = end - bottomFraction * span;
  const [nextStart, nextEnd] = normalizeDomain([topValue, bottomValue]);
  if (nextEnd - nextStart < PLOT_MIN_Y_SPAN) {
    return domain;
  }
  return clampYDomain([nextStart, nextEnd], baseDomain);
}

export function zoomOutDomainByFractions(domain: PlotDomain, startFraction: number, endFraction: number): PlotDomain {
  const [fractionStart, fractionEnd] = normalizeDomain([startFraction, endFraction]);
  const fractionSpan = Math.max(PLOT_MIN_Y_SPAN, fractionEnd - fractionStart);
  const [domainStart, domainEnd] = normalizeDomain(domain);
  const domainSpan = Math.max(PLOT_MIN_Y_SPAN, domainEnd - domainStart);
  const nextSpan = domainSpan / fractionSpan;
  const nextStart = domainStart - fractionStart * nextSpan;
  const nextEnd = nextStart + nextSpan;
  return normalizeDomain([nextStart, nextEnd]);
}

export function zoomOutYDomainByFractions(
  domain: PlotDomain,
  topFraction: number,
  bottomFraction: number,
): PlotDomain {
  const [fractionTop, fractionBottom] = normalizeDomain([topFraction, bottomFraction]);
  const fractionSpan = Math.max(PLOT_MIN_Y_SPAN, fractionBottom - fractionTop);
  const [domainStart, domainEnd] = normalizeDomain(domain);
  const domainSpan = Math.max(PLOT_MIN_Y_SPAN, domainEnd - domainStart);
  const nextSpan = domainSpan / fractionSpan;
  const nextEnd = domainEnd + fractionTop * nextSpan;
  const nextStart = nextEnd - nextSpan;
  return normalizeDomain([nextStart, nextEnd]);
}
