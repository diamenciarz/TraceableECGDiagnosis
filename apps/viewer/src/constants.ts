/** Shown in cost fields. The backend has no dollar default of its own. */
export const DEFAULT_COST_LIMIT_USD = 2;

export const NODE_TYPE_COLORS: Record<string, string> = {
  Rule: "#096abe",
  ECG: "#43A047",
  Patient: "#F9A825",
  Diagnosis: "#E53935",
  Qualifier: "#30cadf",
  unknown: "#9E9E9E",
};

export const EDGE_STYLES: Record<string, { dashes: boolean | number[] }> = {
  HAS_CONDITION: { dashes: false },
  SUGGESTS: { dashes: false },
  CONTRADICTS: { dashes: [10, 20] },
  REQUIRES: { dashes: [10, 20] },
  unknown: { dashes: false },
};

export function canonicalNodeType(value: string | null | undefined): string {
  if (!value) return "unknown";
  const normalized = String(value).trim();
  if (normalized === "Concept") {
    return "Qualifier";
  }
  return normalized in NODE_TYPE_COLORS ? normalized : "unknown";
}

/** Active fills are this fraction less bright than `NODE_TYPE_COLORS`. */
export const ACTIVE_NODE_BRIGHTNESS_REDUCTION = 0.2;
/** Inactive node fills are this fraction less bright than the active color. */
export const INACTIVE_NODE_BRIGHTNESS_REDUCTION = 0.2;
/** Inactive Qualifier cards are dimmed more than other types. */
export const INACTIVE_QUALIFIER_BRIGHTNESS_REDUCTION = 0.3;

/** Shared fill for graph nodes, left-panel cards, and search result chips. */
export function nodeTypeColor(type: string | null | undefined): string {
  const base = NODE_TYPE_COLORS[canonicalNodeType(type)] ?? NODE_TYPE_COLORS.unknown;
  return dimNodeTypeColor(base, ACTIVE_NODE_BRIGHTNESS_REDUCTION);
}

function hexToRgb(hex: string): [number, number, number] {
  const normalized = hex.replace("#", "");
  return [
    Number.parseInt(normalized.slice(0, 2), 16),
    Number.parseInt(normalized.slice(2, 4), 16),
    Number.parseInt(normalized.slice(4, 6), 16),
  ];
}

function rgbToHex(r: number, g: number, b: number): string {
  return `#${[r, g, b].map((channel) => channel.toString(16).padStart(2, "0")).join("")}`;
}

/**
 * Canonical type with the highest count. Ties keep legend order
 * (Rule, ECG, Patient, Diagnosis, Qualifier).
 */
export function mostPopularNodeType(
  types: Iterable<string | null | undefined>,
): string {
  const counts = new Map<string, number>();
  for (const type of types) {
    const key = canonicalNodeType(type);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  let best = "unknown";
  let bestCount = 0;
  for (const type of Object.keys(NODE_TYPE_COLORS)) {
    const n = counts.get(type) ?? 0;
    if (n > bestCount) {
      best = type;
      bestCount = n;
    }
  }
  return best;
}

function rgbToHsl(r: number, g: number, b: number): [number, number, number] {
  const nr = r / 255;
  const ng = g / 255;
  const nb = b / 255;
  const max = Math.max(nr, ng, nb);
  const min = Math.min(nr, ng, nb);
  const lightness = (max + min) / 2;
  if (max === min) {
    return [0, 0, lightness];
  }
  const delta = max - min;
  const saturation = lightness > 0.5 ? delta / (2 - max - min) : delta / (max + min);
  let hue = 0;
  if (max === nr) {
    hue = ((ng - nb) / delta + (ng < nb ? 6 : 0)) / 6;
  } else if (max === ng) {
    hue = ((nb - nr) / delta + 2) / 6;
  } else {
    hue = ((nr - ng) / delta + 4) / 6;
  }
  return [hue, saturation, lightness];
}

function hueToRgb(p: number, q: number, t: number): number {
  let tone = t;
  if (tone < 0) tone += 1;
  if (tone > 1) tone -= 1;
  if (tone < 1 / 6) return p + (q - p) * 6 * tone;
  if (tone < 1 / 2) return q;
  if (tone < 2 / 3) return p + (q - p) * (2 / 3 - tone) * 6;
  return p;
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  if (s === 0) {
    const gray = Math.round(l * 255);
    return [gray, gray, gray];
  }
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  return [
    Math.round(hueToRgb(p, q, h + 1 / 3) * 255),
    Math.round(hueToRgb(p, q, h) * 255),
    Math.round(hueToRgb(p, q, h - 1 / 3) * 255),
  ];
}

/** Same hue/saturation as `hex`, with lightness scaled by (1 - reduction). */
export function dimNodeTypeColor(
  hex: string,
  reduction: number = INACTIVE_NODE_BRIGHTNESS_REDUCTION,
): string {
  const [r, g, b] = hexToRgb(hex);
  const [h, s, l] = rgbToHsl(r, g, b);
  const nextL = Math.max(0, Math.min(1, l * (1 - reduction)));
  const [nr, ng, nb] = hslToRgb(h, s, nextL);
  return rgbToHex(nr, ng, nb);
}

function inactiveBrightnessReduction(type: string | null | undefined): number {
  return canonicalNodeType(type) === "Qualifier"
    ? INACTIVE_QUALIFIER_BRIGHTNESS_REDUCTION
    : INACTIVE_NODE_BRIGHTNESS_REDUCTION;
}

/** Left-panel card fill: active uses `nodeTypeColor`, inactive is that color dimmed. */
export function nodeTypeWash(type: string | null | undefined, inactive = false): string {
  const hex = nodeTypeColor(type);
  return inactive ? dimNodeTypeColor(hex, inactiveBrightnessReduction(type)) : hex;
}
