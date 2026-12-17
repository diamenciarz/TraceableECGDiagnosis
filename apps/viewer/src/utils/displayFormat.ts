/** Shared human-facing formatters for report and wiki surfaces (STA-343). */

export function humanizeId(id: string | undefined | null): string {
  const text = String(id ?? "").trim();
  if (!text) {
    return "";
  }
  return text.replace(/_/g, " ");
}

export function prettifyUnit(unit: string | undefined | null): string {
  const text = String(unit ?? "").trim();
  if (!text) {
    return "";
  }
  return text
    .replace(/x10\^9\/L/gi, "×10⁹/L")
    .replace(/x10\^6\/L/gi, "×10⁶/L")
    .replace(/x10\^3\/L/gi, "×10³/L")
    .replace(/x10\^12\/L/gi, "×10¹²/L");
}

export function decimalPlacesForUnit(unit: string | undefined | null): number | null {
  const normalized = String(unit ?? "")
    .trim()
    .toLowerCase();
  if (!normalized) {
    return null;
  }
  if (normalized === "ms" || normalized === "bpm" || normalized.endsWith("/min") || normalized === "deg") {
    return 0;
  }
  if (normalized === "mm" || normalized === "cm") {
    return 1;
  }
  if (normalized === "mv" || normalized === "v" || normalized.includes("mv")) {
    return 2;
  }
  return null;
}

export function formatNumericByUnit(value: number, unit?: string | null): string {
  const places = decimalPlacesForUnit(unit);
  if (places === 0) {
    return String(Math.round(value));
  }
  if (places != null) {
    return value.toFixed(places);
  }
  const rounded = Number(value.toPrecision(4));
  return Number.isInteger(rounded) ? String(rounded) : String(rounded);
}

export function formatMeasurementValue(value: number | null | undefined, unit?: string | null): string {
  if (value == null || !Number.isFinite(value)) {
    return "";
  }
  const formatted = formatNumericByUnit(value, unit);
  const suffix = prettifyUnit(unit);
  return suffix ? `${formatted} ${suffix}` : formatted;
}

export type FeatureLeadStats = {
  min?: number;
  max?: number;
  mean?: number;
  median?: number;
  n?: number;
  unit?: string;
  lead?: string;
};

export function formatFeatureLeadStats(stats: FeatureLeadStats): string {
  const unit = prettifyUnit(stats.unit);
  const center =
    stats.median != null && Number.isFinite(stats.median)
      ? stats.median
      : stats.mean != null && Number.isFinite(stats.mean)
        ? stats.mean
        : null;
  if (center == null) {
    return "";
  }
  const medianText = formatNumericByUnit(center, unit);
  const min =
    stats.min != null && Number.isFinite(stats.min) ? formatNumericByUnit(stats.min, unit) : null;
  const max =
    stats.max != null && Number.isFinite(stats.max) ? formatNumericByUnit(stats.max, unit) : null;
  const range =
    min != null && max != null ? ` (${min}–${max}` : min != null ? ` (${min}–` : max != null ? " (–" : "";
  const rangeClose = range ? `${range}${unit ? ` ${unit}` : ""}, n ${stats.n ?? 0} beats)` : "";
  const head = unit ? `median ${medianText} ${unit}` : `median ${medianText}`;
  return `${head}${rangeClose}`;
}

const RULE_STATUS_LABEL: Record<string, string> = {
  fired: "fired",
  not_fired: "not fired",
  true: "true",
  false: "false",
  unknown: "unknown",
};

export function humanizeRuleStatus(status: string | undefined | null): string {
  const key = String(status ?? "").trim().toLowerCase();
  if (!key) {
    return "";
  }
  return RULE_STATUS_LABEL[key] ?? humanizeId(key);
}

export function formatPatientEvidenceDisplayValue(
  value: string | number | boolean | null | undefined,
  unit?: string,
): string {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "boolean") {
    return value ? "yes" : "no";
  }
  if (typeof value === "number") {
    const body = formatNumericByUnit(value, unit);
    const suffix = prettifyUnit(unit);
    return suffix ? `${body} ${suffix}` : body;
  }
  const suffix = prettifyUnit(unit);
  return suffix ? `${String(value)} ${suffix}` : String(value);
}

export function formatPatientEvidencePolarity(polarity: string | undefined): string {
  if (polarity === "explicitly_negative") {
    return "explicitly negative";
  }
  if (polarity === "asserted") {
    return "asserted";
  }
  return "";
}

export function shouldShowPatientEvidencePolarity(polarity: string | undefined): boolean {
  return Boolean(polarity && polarity !== "asserted");
}
