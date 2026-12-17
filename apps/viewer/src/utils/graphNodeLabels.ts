export const NODE_FONT_SIZE_MIN = 18;
export const NODE_FONT_SIZE_MAX = 38;
export const NODE_FONT_SIZE_DEFAULT = 18;
export const NODE_LABEL_SIZE_STORAGE_KEY = "graph-viewer.node-label-size";

const DRAW_THRESHOLD_AT_MIN = 8;
const DRAW_THRESHOLD_AT_MAX = 2;

export function clampNodeFontSize(value: unknown): number {
  const size = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(size)) {
    return NODE_FONT_SIZE_DEFAULT;
  }
  return Math.min(NODE_FONT_SIZE_MAX, Math.max(NODE_FONT_SIZE_MIN, Math.round(size)));
}

/** Node/counter size multiplier. 1 at the slider minimum, larger as labels grow. */
export function nodeSizeScale(fontSize: number): number {
  return clampNodeFontSize(fontSize) / NODE_FONT_SIZE_DEFAULT;
}

/** vis-network hides a label when fontSize * zoomScale < drawThreshold - 1. */
export function nodeLabelDrawThreshold(fontSize: number): number {
  const size = clampNodeFontSize(fontSize);
  const t = (size - NODE_FONT_SIZE_MIN) / (NODE_FONT_SIZE_MAX - NODE_FONT_SIZE_MIN);
  return DRAW_THRESHOLD_AT_MIN + t * (DRAW_THRESHOLD_AT_MAX - DRAW_THRESHOLD_AT_MIN);
}

export function readStoredNodeFontSize(): number {
  if (typeof window === "undefined") {
    return NODE_FONT_SIZE_DEFAULT;
  }
  try {
    return clampNodeFontSize(window.localStorage.getItem(NODE_LABEL_SIZE_STORAGE_KEY));
  } catch {
    return NODE_FONT_SIZE_DEFAULT;
  }
}

export function writeStoredNodeFontSize(fontSize: number): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    window.localStorage.setItem(NODE_LABEL_SIZE_STORAGE_KEY, String(clampNodeFontSize(fontSize)));
  } catch {
    // Ignore quota / private-mode failures.
  }
}
