import { useState, type ReactNode } from "react";

import type { ReasoningReportMeasurementItem } from "../../services/api";
import { formatMeasurementValue, humanizeId } from "../../utils/displayFormat";
import { FoldTriangle } from "../FoldTriangle";
import { measurementProblemLabel, measurementStatusClass } from "./reasoningMeasurementStatus";

type LeadRow = {
  lead?: string;
  value?: number;
  n?: number;
  unit?: string;
};

function leadRows(item: ReasoningReportMeasurementItem): LeadRow[] {
  const leads = (item as ReasoningReportMeasurementItem & { leads?: LeadRow[] }).leads;
  return Array.isArray(leads) ? leads : [];
}

function statusLabel(status: string | undefined): string {
  if (!status) {
    return "";
  }
  return status.replace(/_/g, " ");
}

export function ReasoningMeasurementsTable({
  items,
}: {
  items: ReasoningReportMeasurementItem[];
}) {
  return (
    <table className="reasoning-report-table reasoning-measurements-table" data-testid="reasoning-measurements-table">
      <thead>
        <tr>
          <th>Measurement</th>
          <th>Value</th>
          <th>Status</th>
          <th>Beats</th>
          <th />
        </tr>
      </thead>
      <tbody>
        {items.map((item) => (
          <MeasurementRow key={item.id} item={item} />
        ))}
      </tbody>
    </table>
  );
}

function MeasurementRow({ item }: { item: ReasoningReportMeasurementItem }) {
  const [open, setOpen] = useState(false);
  const leads = leadRows(item);
  const unit = item.unit || leads[0]?.unit || "";
  const value =
    item.value != null && Number.isFinite(item.value)
      ? item.value
      : item.display != null && item.display !== "" && Number.isFinite(Number(item.display))
        ? Number(item.display)
        : null;
  const note = String(item.cutoff_note ?? "").trim();
  const valueTextBase =
    value != null
      ? formatMeasurementValue(value, unit)
      : String(item.display ?? "").trim() || "not computed by the pipeline";
  const valueText = note && !valueTextBase.includes(note) ? `${valueTextBase}; ${note}` : valueTextBase;
  const beatCount = item.n ?? leads.reduce((sum, row) => sum + (row.n ?? 0), 0);

  return (
    <>
      <tr data-testid={`reasoning-measurement-row-${item.id}`}>
        <td>{item.label || humanizeId(item.id)}</td>
        <td>{valueText}</td>
        <td>
          <span className={`reasoning-measurement-badge ${measurementStatusClass(item.status)}`}>
            {statusLabel(item.status)}
          </span>
        </td>
        <td>{beatCount ? `${beatCount} beats` : "—"}</td>
        <td>
          {leads.length ? (
            <button
              type="button"
              className="reasoning-measurement-by-lead-toggle interactive"
              data-testid={`reasoning-measurement-by-lead-${item.id}`}
              aria-expanded={open}
              onClick={() => setOpen((current) => !current)}
            >
              <FoldTriangle expanded={open} />
              By lead
            </button>
          ) : null}
        </td>
      </tr>
      {open && leads.length ? (
        <tr data-testid={`reasoning-measurement-leads-${item.id}`}>
          <td colSpan={5}>
            <ul className="reasoning-measurement-leads-list">
              {leads.map((row) => (
                <li key={`${item.id}-${row.lead}`}>
                  {row.lead}: {formatMeasurementValue(row.value ?? null, row.unit || unit)}
                  {row.n ? ` (${row.n} beats)` : ""}
                </li>
              ))}
            </ul>
          </td>
        </tr>
      ) : null}
    </>
  );
}

export function measurementItemsFromSection(
  items: ReasoningReportMeasurementItem[] | undefined,
): ReasoningReportMeasurementItem[] {
  if (!items?.length) {
    return [];
  }
  return items.filter((item) => Boolean(item.id));
}

export function measurementProblemList(items: ReasoningReportMeasurementItem[]): ReactNode {
  const problems = items.filter((item) => item.status === "implausible");
  if (!problems.length) {
    return null;
  }
  return (
    <ul className="reasoning-report-measurement-problems-list" data-testid="reasoning-report-measurement-problems">
      {problems.map((item) => (
        <li
          key={item.id}
          data-testid={`reasoning-measurement-problem-${item.id}`}
          className={measurementStatusClass(item.status)}
        >
          {measurementProblemLabel(item)}
        </li>
      ))}
    </ul>
  );
}
