import type { ReasoningMeasurementStatus } from "../../services/api";

export const MEASUREMENT_STATUS_CLASS: Record<ReasoningMeasurementStatus, string> = {
  normal: "reasoning-measurement-status-normal",
  abnormal: "reasoning-measurement-status-abnormal",
  not_measured: "reasoning-measurement-status-not-measured",
  not_computed: "reasoning-measurement-status-not-computed",
  not_assessed: "reasoning-measurement-status-not-assessed",
  needs_source: "reasoning-measurement-status-needs-source",
  implausible: "reasoning-measurement-status-implausible",
};

export function measurementStatusClass(status: string | undefined): string {
  if (status && status in MEASUREMENT_STATUS_CLASS) {
    return MEASUREMENT_STATUS_CLASS[status as ReasoningMeasurementStatus];
  }
  return "reasoning-measurement-status-unknown";
}

export function measurementProblemLabel(item: {
  label?: string;
  display?: string;
  unit?: string;
  status?: string;
}): string {
  const label = String(item.label ?? "").trim();
  const display = String(item.display ?? "").trim();
  const unit = String(item.unit ?? "").trim();
  let text = label && display ? `${label} ${display}` : label || display;
  if (unit) {
    text = `${text} ${unit}`.trim();
  }
  if (item.status === "implausible") {
    return `${text} (implausible)`;
  }
  return text;
}
