import { useEffect, useMemo, useState, type ReactNode } from "react";

import { FoldTriangle } from "../FoldTriangle";
import {
  VisitHeatmap,
  type VisitFile,
  type VisitSection,
} from "../kb/VisitHeatmap";
import {
  fetchReasoningCoverage,
  type ReasoningCoverageLedgerRow,
  type ReasoningCoverageSectionVisit,
} from "../../services/api";
import {
  EVIDENCE_LEVEL_CLASS,
  LEDGER_STATUS_ORDER,
  evidenceLevelClass,
  formatEvidenceLevel,
  ledgerStatusClass,
  ledgerStatusRank,
  ledgerStatusTitle,
} from "./reasoningCoverageStatus";

function evidenceLevel(section: VisitSection): number {
  if (section.writes?.length) {
    return section.writes.length;
  }
  return section.write_count || 0;
}

function decidedByTitle(decidedBy: string): string {
  const text = (decidedBy || "").trim();
  if (text === "code") {
    return "code";
  }
  if (text === "agent") {
    return "agent";
  }
  return text || "unassigned";
}

function groupKey(status: string, decidedBy: string): string {
  return `${status}|${decidedBy}`;
}

function parseVisitMeta(
  visit: ReasoningCoverageSectionVisit,
  ledgerByDiagnosis: Map<string, ReasoningCoverageLedgerRow>,
): { diagnosis: string; status: string; decidedBy: string } {
  const diagnosis = (visit.file_name || "").trim();
  const ledger = ledgerByDiagnosis.get(diagnosis);
  const status = (ledger?.status || visit.version.split(":")[0] || "open").trim();
  const decidedBy = (ledger?.decided_by || visit.version.split(":")[1] || "").trim();
  return { diagnosis, status, decidedBy };
}

function toHeatmapFile(visit: ReasoningCoverageSectionVisit): VisitFile {
  return {
    file_name: visit.file_name,
    version: "",
    sections: visit.sections.map((section) => ({
      index: section.index,
      title: section.title,
      source_id: `${visit.file_name}/${section.source_id}`,
      write_count: section.write_count,
      writes: [],
    })),
  };
}

type CoverageGroup = {
  key: string;
  status: string;
  decidedBy: string;
  title: string;
  files: VisitFile[];
};

function buildCoverageGroups(
  visits: ReasoningCoverageSectionVisit[],
  ledgerRows: ReasoningCoverageLedgerRow[],
): CoverageGroup[] {
  const ledgerByDiagnosis = new Map<string, ReasoningCoverageLedgerRow>();
  for (const row of ledgerRows) {
    const id = (row.diagnosis || row.id || "").trim();
    if (id) {
      ledgerByDiagnosis.set(id, row);
    }
  }

  const grouped = new Map<string, CoverageGroup>();
  for (const visit of visits) {
    const { diagnosis, status, decidedBy } = parseVisitMeta(visit, ledgerByDiagnosis);
    if (!diagnosis) {
      continue;
    }
    const key = groupKey(status, decidedBy);
    const existing = grouped.get(key);
    const file = toHeatmapFile(visit);
    if (existing) {
      existing.files.push(file);
    } else {
      grouped.set(key, {
        key,
        status,
        decidedBy,
        title: `${ledgerStatusTitle(status)} · ${decidedByTitle(decidedBy)}`,
        files: [file],
      });
    }
  }

  return [...grouped.values()].sort((left, right) => {
    const statusDiff = ledgerStatusRank(left.status) - ledgerStatusRank(right.status);
    if (statusDiff !== 0) {
      return statusDiff;
    }
    const byRank = decidedByTitle(left.decidedBy).localeCompare(decidedByTitle(right.decidedBy));
    if (byRank !== 0) {
      return byRank;
    }
    return left.title.localeCompare(right.title);
  }).map((group) => ({
    ...group,
    files: [...group.files].sort((a, b) => (a.file_name || "").localeCompare(b.file_name || "")),
  }));
}

function defaultGroupExpanded(status: string): boolean {
  return status === "open";
}

function CoverageGroupFolder({
  status,
  label,
  meta,
  decidedBy,
  testId,
  open,
  onToggle,
  children,
}: {
  status: string;
  label: string;
  meta: string;
  decidedBy: string;
  testId: string;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  const statusClass = ledgerStatusClass(status);
  return (
    <article
      className={`builder-section-thought reasoning-coverage-group ${statusClass}`.trim()}
      data-status={status}
    >
      <div
        className={`reasoning-coverage-status-bar ${statusClass}`}
        data-testid={`${testId}-status-bar`}
        aria-hidden="true"
      />
      <button
        type="button"
        className="builder-section-thought-header"
        onClick={onToggle}
        aria-expanded={open}
        data-testid={testId}
      >
        <span className="fold-toggle kb-builder-event-fold" aria-hidden="true">
          <FoldTriangle expanded={open} />
        </span>
        <span
          className={`reasoning-coverage-status-chip ${statusClass}`}
          data-testid={`${testId}-status-chip`}
        >
          {label}
        </span>
        <span className="builder-section-thought-meta">{meta}</span>
        {decidedBy === "code" || decidedBy === "agent" ? (
          <span className="builder-section-thought-meta reasoning-decided-by-badge" data-testid={`${testId}-decided-by`}>
            {decidedByTitle(decidedBy)}
          </span>
        ) : null}
      </button>
      {open ? <div className="builder-coverage-children">{children}</div> : null}
    </article>
  );
}

function CoverageLegend({ statuses }: { statuses: readonly string[] }) {
  return (
    <ul className="reasoning-coverage-legend" data-testid="reasoning-coverage-legend">
      {statuses.map((status) => (
        <li key={status}>
          <span
            className={`reasoning-coverage-legend-swatch ${ledgerStatusClass(status)}`}
            data-testid={`reasoning-coverage-legend-${status}`}
            aria-hidden="true"
          />
          {ledgerStatusTitle(status)}
        </li>
      ))}
    </ul>
  );
}

function EvidenceLevelLegend() {
  return (
    <ul className="reasoning-coverage-evidence-legend" data-testid="reasoning-coverage-evidence-legend">
      {Object.entries(EVIDENCE_LEVEL_CLASS).map(([level, className]) => (
        <li key={level}>
          <span
            className={`reasoning-coverage-evidence-swatch ${className}`}
            data-testid={`reasoning-coverage-evidence-legend-${level}`}
            aria-hidden="true"
          />
          {formatEvidenceLevel(Number(level))}
        </li>
      ))}
    </ul>
  );
}

export function ReasoningEvidenceCoveragePanel({
  path,
  live = false,
  selectedDiagnosis,
  onDiagnosisSelect,
}: {
  path: string;
  live?: boolean;
  selectedDiagnosis?: string | null;
  onDiagnosisSelect?: (diagnosisId: string) => void;
}) {
  const [visits, setVisits] = useState<ReasoningCoverageSectionVisit[]>([]);
  const [ledgerRows, setLedgerRows] = useState<ReasoningCoverageLedgerRow[]>([]);
  const [error, setError] = useState("");
  const [reload, setReload] = useState(0);
  const [groupOpen, setGroupOpen] = useState<Record<string, boolean>>({});
  const usable = (path || "").trim();

  useEffect(() => {
    if (!usable || !live) {
      return;
    }
    const timer = window.setInterval(() => setReload((value) => value + 1), 1200);
    return () => window.clearInterval(timer);
  }, [usable, live]);

  useEffect(() => {
    if (!usable) {
      setVisits([]);
      setLedgerRows([]);
      setError("");
      return;
    }
    let cancelled = false;
    setError("");
    void fetchReasoningCoverage(usable)
      .then((payload) => {
        if (!cancelled) {
          setVisits(payload.section_visits ?? []);
          setLedgerRows(payload.ledger_rows ?? []);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setVisits([]);
          setLedgerRows([]);
          setError(err instanceof Error ? err.message : "Could not load coverage.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [usable, reload]);

  const groups = useMemo(
    () => buildCoverageGroups(visits, ledgerRows),
    [visits, ledgerRows],
  );

  const statusesInData = useMemo(() => {
    const seen = new Set<string>();
    for (const group of groups) {
      seen.add(group.status);
    }
    return LEDGER_STATUS_ORDER.filter((status) => seen.has(status));
  }, [groups]);

  const statusCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const group of groups) {
      counts.set(group.status, (counts.get(group.status) ?? 0) + group.files.length);
    }
    return counts;
  }, [groups]);

  const columnLabels = useMemo(() => {
    const sample = visits[0]?.sections ?? [];
    return sample.map((section) => section.title || section.source_id);
  }, [visits]);

  function groupExpanded(key: string, status: string): boolean {
    if (Object.hasOwn(groupOpen, key)) {
      return groupOpen[key];
    }
    return defaultGroupExpanded(status);
  }

  function toggleGroup(key: string, status: string) {
    setGroupOpen((current) => ({
      ...current,
      [key]: !groupExpanded(key, status),
    }));
  }

  function expandStatus(status: string) {
    setGroupOpen((current) => {
      const next = { ...current };
      for (const group of groups) {
        if (group.status === status) {
          next[group.key] = true;
        }
      }
      return next;
    });
  }

  function selectDiagnosis(file: VisitFile) {
    const diagnosisId = (file.file_name || "").trim();
    if (diagnosisId) {
      onDiagnosisSelect?.(diagnosisId);
    }
  }

  return (
    <div className="reasoning-evidence-coverage" data-testid="reasoning-evidence-coverage">
      <p className="kb-builder-progress-note">
        Ledger rows grouped by status and decided-by. Cell colours follow the evidence-level legend.
      </p>
      <CoverageLegend statuses={statusesInData.length ? statusesInData : LEDGER_STATUS_ORDER} />
      <EvidenceLevelLegend />
      {statusesInData.length ? (
        <div className="reasoning-coverage-summary" data-testid="reasoning-coverage-summary" role="group" aria-label="Diagnoses by ledger status">
          {statusesInData.map((status) => {
            const count = statusCounts.get(status) ?? 0;
            if (count <= 0) {
              return null;
            }
            return (
              <button
                key={status}
                type="button"
                className={`reasoning-coverage-summary-segment ${ledgerStatusClass(status)}`}
                data-testid={`reasoning-coverage-summary-${status}`}
                aria-label={`Show ${ledgerStatusTitle(status)} diagnoses (${count})`}
                onClick={() => expandStatus(status)}
              >
                {ledgerStatusTitle(status)} ({count})
              </button>
            );
          })}
        </div>
      ) : null}
      {columnLabels.length ? (
        <p className="kb-builder-progress-note reasoning-coverage-columns" data-testid="reasoning-coverage-columns">
          {columnLabels.join(" · ")}
        </p>
      ) : null}
      {error ? <p className="kb-builder-progress-note">{error}</p> : null}
      {!usable ? (
        <p className="kb-builder-progress-note">Start or load a reasoning run to see coverage.</p>
      ) : groups.length === 0 ? (
        <p className="kb-builder-progress-note">No ledger rows yet.</p>
      ) : (
        groups.map((group) => (
          <CoverageGroupFolder
            key={group.key}
            status={group.status}
            label={ledgerStatusTitle(group.status)}
            meta={String(group.files.length)}
            decidedBy={group.decidedBy}
            testId={`reasoning-coverage-group-${group.key}`}
            open={groupExpanded(group.key, group.status)}
            onToggle={() => toggleGroup(group.key, group.status)}
          >
            <VisitHeatmap
              files={group.files}
              title=""
              testId={`reasoning-coverage-heatmap-${group.key}`}
              sourceTestId={(name) => `reasoning-coverage-source-${group.key}-${name}`}
              cellTestId={(id) => `reasoning-coverage-cell-${id}`}
              countOf={evidenceLevel}
              formatCount={formatEvidenceLevel}
              tone="write"
              activeClass="has-evidence-level"
              cellClassName={evidenceLevelClass}
              selectedRowKey={selectedDiagnosis ?? null}
              rowKey={(file) => file.file_name || ""}
              rowLedgerStatusClass={ledgerStatusClass(group.status)}
              onRowSelect={selectDiagnosis}
            />
          </CoverageGroupFolder>
        ))
      )}
    </div>
  );
}
