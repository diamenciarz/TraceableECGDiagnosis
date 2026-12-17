export const LEDGER_STATUS_ORDER = ["open", "present", "absent", "undetermined"] as const;

/** Shared ledger-status background colours (hex). Slightly tuned for WCAG AA text contrast. */
export const LEDGER_STATUS_BG_HEX: Record<string, string> = {
  open: "#609ad6",
  present: "#48a868",
  absent: "#cc7a7a",
  undetermined: "#c49c40",
  unknown: "#989898",
};

/** Single text colour for status groups, summary controls, and diagnosis row buttons. */
export const LEDGER_STATUS_TEXT_HEX = "#081018";

/** Diagnosis buttons mix this much of the status background with black (see CSS). */
export const LEDGER_STATUS_BUTTON_MIX_RATIO = 0.85;

const LEDGER_STATUS_KEYS = [...LEDGER_STATUS_ORDER, "unknown"] as const;

function parseHexRgb(hex: string): [number, number, number] {
  const normalized = hex.replace("#", "").trim();
  return [
    Number.parseInt(normalized.slice(0, 2), 16),
    Number.parseInt(normalized.slice(2, 4), 16),
    Number.parseInt(normalized.slice(4, 6), 16),
  ];
}

export function mixLedgerStatusButtonBg(hex: string, mixRatio = LEDGER_STATUS_BUTTON_MIX_RATIO): string {
  const [r, g, b] = parseHexRgb(hex);
  const mix = (channel: number) => Math.round(channel * mixRatio);
  const toHex = (channel: number) => channel.toString(16).padStart(2, "0");
  return `#${toHex(mix(r))}${toHex(mix(g))}${toHex(mix(b))}`;
}

function relativeLuminance([r, g, b]: [number, number, number]): number {
  const channels = [r, g, b].map((value) => {
    const channel = value / 255;
    return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
}

export function contrastRatio(foregroundHex: string, backgroundHex: string): number {
  const foreground = relativeLuminance(parseHexRgb(foregroundHex));
  const background = relativeLuminance(parseHexRgb(backgroundHex));
  const lighter = Math.max(foreground, background);
  const darker = Math.min(foreground, background);
  return (lighter + 0.05) / (darker + 0.05);
}

export function ledgerStatusButtonBgHex(status: string): string {
  const bg = LEDGER_STATUS_BG_HEX[status] ?? LEDGER_STATUS_BG_HEX.unknown;
  return mixLedgerStatusButtonBg(bg);
}

/** Shared ledger-status → CSS class map for legend, chips, bars, and group chrome. */
export const LEDGER_STATUS_CLASS: Record<string, string> = {
  open: "reasoning-ledger-status-open",
  present: "reasoning-ledger-status-present",
  absent: "reasoning-ledger-status-absent",
  undetermined: "reasoning-ledger-status-undetermined",
};

export const LEDGER_STATUS_CONTRAST_TARGETS = LEDGER_STATUS_KEYS.map((status) => ({
  status,
  backgroundHex: LEDGER_STATUS_BG_HEX[status],
  buttonHex: mixLedgerStatusButtonBg(LEDGER_STATUS_BG_HEX[status]),
}));

export function ledgerStatusClass(status: string): string {
  return LEDGER_STATUS_CLASS[status] ?? "reasoning-ledger-status-unknown";
}

export function ledgerStatusTitle(status: string): string {
  if (status === "open") {
    return "Open";
  }
  if (status === "present") {
    return "Present";
  }
  if (status === "absent") {
    return "Absent";
  }
  if (status === "undetermined") {
    return "Undetermined";
  }
  return status || "Unknown";
}

export function ledgerStatusRank(status: string): number {
  const index = LEDGER_STATUS_ORDER.indexOf(status as (typeof LEDGER_STATUS_ORDER)[number]);
  return index >= 0 ? index : LEDGER_STATUS_ORDER.length;
}

export const EVIDENCE_LEVEL_LABELS: Record<number, string> = {
  0: "Not evaluable",
  1: "Not inspected",
  2: "Inspected",
  3: "Cited in evidence",
};

/** Shared evidence-level → CSS class map for heatmap cells and the level legend. */
export const EVIDENCE_LEVEL_CLASS: Record<number, string> = {
  0: "reasoning-evidence-level-not-evaluable",
  1: "reasoning-evidence-level-not-inspected",
  2: "reasoning-evidence-level-inspected",
  3: "reasoning-evidence-level-cited",
};

export function evidenceLevelClass(level: number): string {
  return EVIDENCE_LEVEL_CLASS[level] ?? EVIDENCE_LEVEL_CLASS[0];
}

export function formatEvidenceLevel(level: number): string {
  return EVIDENCE_LEVEL_LABELS[level] ?? `Level ${level}`;
}
