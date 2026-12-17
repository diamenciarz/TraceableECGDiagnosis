export const DELINEATION_ICON_SCALES = [0.75, 1, 1.25] as const;

export type SignalIconScale = (typeof DELINEATION_ICON_SCALES)[number];

export const DEFAULT_SIGNAL_ICON_SCALE: SignalIconScale = 1;

export const DELINEATION_MARKER_SIZE = 4.625;
export const TRACE_ALIGNED_MARKER_SIZE = 5.875;

export function normalizeSignalIconScale(value: unknown): SignalIconScale {
  const numeric = typeof value === "number" ? value : Number(value);
  if (Number.isFinite(numeric)) {
    for (const scale of DELINEATION_ICON_SCALES) {
      if (Math.abs(scale - numeric) < 0.001) {
        return scale;
      }
    }
  }
  return DEFAULT_SIGNAL_ICON_SCALE;
}
