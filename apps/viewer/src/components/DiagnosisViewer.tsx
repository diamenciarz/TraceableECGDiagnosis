import { useEffect, useMemo, useRef, useState } from "react";

import type {
  GraphResponse,
  ReasoningDiagnosisEntry,
  ReasoningLog,
  RuleVisualization,
  SignalDataPayload,
  SignalLeadOverlay,
  SignalPlotFollowSettings,
  SourcePayload,
} from "../types";
import { DEFAULT_SIGNAL_PLOT_FOLLOW } from "../types";
import { parseMotivationLinks, type MotivationCitation } from "../utils/motivationLinks";
import { applyFoldToggle } from "../hooks/useFoldState";
import { collectFoldIds, foldAncestorIds, foldDescendantIds, type ReportLink } from "../utils/reportLinks";
import { centerElementInScroller } from "../utils/windowGeometry";
import { FoldAllButtons } from "./FoldAllButtons";
import { FoldTriangle } from "./FoldTriangle";
import { FloatingWindow } from "./FloatingWindow";
import { ReportMarkdown } from "./ReportMarkdown";
import { isOutOfDate } from "../utils/updateReportLogic";
import type { MissingPatientApplyResult } from "./report/MissingPatientInfo";

const NO_OVERLAYS: SignalLeadOverlay[] = [];

type DiagnosisViewerProps = {
  open: boolean;
  log: ReasoningLog | null;
  focusDiagnosis?: string | null;
  topInset: number;
  leftPaneWidth: number;
  maximizedLeftInset: number;
  maximizedRightInset: number;
  maximizeRequestToken?: number;
  onReportLink?: (link: ReportLink) => void;
  onCitationClick?: (citation: MotivationCitation) => void;
  onClose: () => void;
  ruleViews?: RuleVisualization[] | null;
  signal?: SignalDataPayload | null;
  heartbeatIntervals?: Array<[number, number]>;
  graph?: GraphResponse | null;
  sources?: Record<string, SourcePayload> | null;
  plotFollow?: SignalPlotFollowSettings;
  hideGroundTruth?: boolean;
  interactionHoverOverlays?: SignalLeadOverlay[];
  interactionPinnedOverlays?: SignalLeadOverlay[];
  indexGuideOverlays?: SignalLeadOverlay[];
  windowStartSample?: number;
  onOpenSource?: (sourceId: string) => void;
  live?: { tokensUsed?: number; tokenCap?: number | null } | null;
  graphPath?: string | null;
  patientId?: string | null;
  signalId?: string | null;
  delineationStrategy?: string;
  windowEndSample?: number;
  onMissingInfoApplied?: (result: MissingPatientApplyResult) => void;
};

function impactLabel(entry: ReasoningDiagnosisEntry): string {
  if (entry.change === "enabled") {
    return "enabled";
  }
  if (entry.change === "disabled") {
    return "disabled";
  }
  if (entry.change === "beats_changed") {
    return `${entry.beat_delta.added.length} added / ${entry.beat_delta.removed.length} removed beats`;
  }
  return "unchanged";
}

function hasFallbackMotivations(log: ReasoningLog): boolean {
  return (log.diagnoses ?? []).some((entry) => (entry.motivations ?? []).length > 0);
}

export function DiagnosisViewer({
  open,
  log,
  focusDiagnosis = null,
  topInset,
  leftPaneWidth,
  maximizedLeftInset,
  maximizedRightInset,
  maximizeRequestToken = 0,
  onReportLink,
  onCitationClick,
  onClose,
  ruleViews = null,
  signal = null,
  heartbeatIntervals = [],
  graph = null,
  sources = null,
  plotFollow = DEFAULT_SIGNAL_PLOT_FOLLOW,
  hideGroundTruth = false,
  interactionHoverOverlays = NO_OVERLAYS,
  interactionPinnedOverlays = NO_OVERLAYS,
  indexGuideOverlays = NO_OVERLAYS,
  windowStartSample = 0,
  onOpenSource,
  live = null,
  graphPath = null,
  patientId = null,
  signalId = null,
  delineationStrategy,
  windowEndSample,
  onMissingInfoApplied,
}: DiagnosisViewerProps) {
  const diagnoses = log?.diagnoses ?? [];
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const entryRefs = useRef<Record<string, HTMLElement | null>>({});
  const lastFocusTokenRef = useRef<number | null>(null);
  const reportBlocks = Array.isArray(log?.report) ? log.report : [];
  const showReport = reportBlocks.length > 0;

  useEffect(() => {
    if (!open || !focusDiagnosis) {
      return;
    }
    if (lastFocusTokenRef.current === maximizeRequestToken) {
      return;
    }
    lastFocusTokenRef.current = maximizeRequestToken;
    const name = focusDiagnosis;
    const foldId = `dx:${name}`;
    const ancestors = showReport ? foldAncestorIds(reportBlocks, foldId) : [];
    setExpanded((current) => {
      const next = new Set(current);
      next.add(foldId);
      next.add(name);
      for (const id of ancestors) {
        next.add(id);
      }
      return next;
    });
    let cancelled = false;
    const frame = window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        if (cancelled) {
          return;
        }
        const scroller = scrollerRef.current;
        const target = entryRefs.current[name]
          ?? entryRefs.current[foldId]
          ?? scroller?.querySelector<HTMLElement>(`[data-report-fold-id="${foldId}"]`);
        if (target && scroller) {
          centerElementInScroller(target, scroller);
        }
      });
    });
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(frame);
    };
  }, [focusDiagnosis, maximizeRequestToken, open, log?.report, showReport]);

  const ordered = useMemo(() => {
    return [...diagnoses].sort((left, right) => right.impact - left.impact || left.name.localeCompare(right.name));
  }, [diagnoses]);

  function fallbackFoldIds(): string[] {
    const ids: string[] = [];
    for (const entry of ordered) {
      ids.push(`dx:${entry.name}`);
      (entry.motivations ?? []).forEach((_, index) => {
        ids.push(`mot:${entry.name}:${index}`);
      });
    }
    return ids;
  }

  function fallbackDescendants(key: string): string[] {
    if (!key.startsWith("dx:")) {
      return [];
    }
    const name = key.slice(3);
    const entry = ordered.find((item) => item.name === name);
    return (entry?.motivations ?? []).map((_, index) => `mot:${name}:${index}`);
  }

  function toggle(key: string, options: { recursive?: boolean; descendants?: string[] } = {}) {
    const descendants = options.descendants ?? (
      showReport ? foldDescendantIds(reportBlocks, key) : fallbackDescendants(key)
    );
    setExpanded((current) => applyFoldToggle(current, key, {
      recursive: options.recursive,
      descendants,
    }));
  }

  const allFoldIds = showReport ? collectFoldIds(reportBlocks) : fallbackFoldIds();

  function handleCitation(citation: MotivationCitation) {
    if (onReportLink) {
      const id = citation.id || citation.target || citation.field || "";
      onReportLink({
        scheme: "node",
        id,
        query: {},
        href: `node:${id}`,
        label: id,
      });
      return;
    }
    onCitationClick?.(citation);
  }

  const summary = log?.summary;

  return (
    <FloatingWindow
      open={open}
      title="Diagnosis Viewer"
      subtitle={log?.agent_name ? `Agent ${log.agent_name}` : undefined}
      topInset={topInset}
      maximizedLeftInset={maximizedLeftInset}
      maximizedRightInset={maximizedRightInset}
      leftPaneWidth={leftPaneWidth}
      maximizeMode="leftPane"
      maximizeRequestToken={maximizeRequestToken}
      openMaximized
      testId="diagnosis-viewer"
      onClose={onClose}
      headerExtra={live ? (
        <span
          className="diagnosis-live-badge"
          data-testid="diagnosis-live-badge"
          title={live.tokenCap == null ? "Token cap off" : `Token cap ${live.tokenCap}`}
        >
          {typeof live.tokensUsed === "number"
            ? `Live · ${live.tokensUsed} tokens`
            : "Live"}
        </span>
      ) : null}
    >
      <div ref={scrollerRef} className="book-tree-scroll diagnosis-viewer-body" data-testid="diagnosis-viewer-body">
        {log && allFoldIds.length > 0 ? (
          <FoldAllButtons
            onFoldAll={() => setExpanded(new Set())}
            onUnfoldAll={() => setExpanded(new Set(allFoldIds))}
            foldTestId="diagnosis-viewer-fold-all"
            unfoldTestId="diagnosis-viewer-unfold-all"
          />
        ) : null}
        {isOutOfDate(log) ? (
          <p className="source-viewer-state" data-testid="diagnosis-viewer-out-of-date">
            Out of date: {log?.corrections_unavailable_reason || "the values changed after this report."}
          </p>
        ) : null}
        {!log ? (
          <p className="source-viewer-state">No reasoning run yet.</p>
        ) : showReport ? (
          <ReportMarkdown
            blocks={reportBlocks}
            expanded={expanded}
            onToggleFold={toggle}
            showFoldAll={false}
            onReportLink={onReportLink}
            ruleViews={ruleViews}
            signal={signal}
            heartbeatIntervals={heartbeatIntervals}
            graph={graph}
            sources={sources}
            plotFollow={plotFollow}
            hideGroundTruth={hideGroundTruth}
            interactionHoverOverlays={interactionHoverOverlays}
            interactionPinnedOverlays={interactionPinnedOverlays}
            indexGuideOverlays={indexGuideOverlays}
            windowStartSample={windowStartSample}
            onOpenSource={onOpenSource}
            graphPath={graphPath}
            patientId={patientId}
            signalId={signalId}
            delineationStrategy={delineationStrategy}
            windowEndSample={windowEndSample}
            onMissingInfoApplied={onMissingInfoApplied}
            onFoldRef={(id, node) => {
              entryRefs.current[id] = node;
              if (id.startsWith("dx:")) {
                entryRefs.current[id.slice(3)] = node;
              }
            }}
          />
        ) : hasFallbackMotivations(log) || diagnoses.length > 0 ? (
          <>
            <section className="book-tree-node diagnosis-viewer-summary">
              <h4>Run summary</h4>
              <p>
                Enabled {summary?.enabled?.length ?? 0}
                {" · "}Disabled {summary?.disabled?.length ?? 0}
                {" · "}Modified {summary?.beats_changed?.length ?? 0}
                {summary?.reordered ? " · order changed" : ""}
              </p>
            </section>
            {ordered.map((entry) => {
              const openDx = expanded.has(`dx:${entry.name}`);
              return (
                <article
                  key={entry.name}
                  ref={(node) => {
                    entryRefs.current[entry.name] = node;
                  }}
                  className="book-tree-node"
                  data-testid={`diagnosis-viewer-entry-${entry.name}`}
                >
                  <div className="book-tree-header-row">
                    <button
                      type="button"
                      className="book-tree-toggle interactive"
                      title="Shift+click to fold or unfold all nested children"
                      onClick={(event) => toggle(`dx:${entry.name}`, { recursive: event.shiftKey })}
                      aria-expanded={openDx}
                      aria-label={openDx ? `Collapse ${entry.name}` : `Expand ${entry.name}`}
                    >
                      <FoldTriangle expanded={openDx} />
                    </button>
                    <button type="button" className="book-section-title" onClick={(event) => toggle(`dx:${entry.name}`, { recursive: event.shiftKey })}>
                      <span className="book-section-title-main">
                        <span>{entry.name}</span>
                        <span className="signal-meta-hz">{impactLabel(entry)}</span>
                      </span>
                    </button>
                  </div>
                  {openDx && (
                    <div className="book-tree-content diagnosis-viewer-detail">
                      <p>
                        Math {entry.math_active ? "active" : "inactive"} ({entry.math_r_peaks.length} beats)
                        {" → "}
                        Overlay {entry.overlay_active ? "active" : "inactive"} ({entry.overlay_r_peaks.length} beats)
                      </p>
                      {entry.beat_delta.added.length > 0 && (
                        <p>Added beats: {entry.beat_delta.added.join(", ")}</p>
                      )}
                      {entry.beat_delta.removed.length > 0 && (
                        <p>Removed beats: {entry.beat_delta.removed.join(", ")}</p>
                      )}
                      {(entry.motivations ?? []).map((motivation, index) => {
                        const motKey = `mot:${entry.name}:${index}`;
                        const motOpen = expanded.has(motKey);
                        return (
                          <div key={motKey} className="book-tree-node">
                            <div className="book-tree-header-row">
                              <button
                                type="button"
                                className="book-tree-toggle interactive"
                                title="Shift+click to fold or unfold all nested children"
                                onClick={(event) => toggle(motKey, { recursive: event.shiftKey })}
                                aria-expanded={motOpen}
                                aria-label={motOpen ? `Collapse Motivation ${index + 1}` : `Expand Motivation ${index + 1}`}
                              >
                                <FoldTriangle expanded={motOpen} />
                              </button>
                              <button type="button" className="book-section-title" onClick={(event) => toggle(motKey, { recursive: event.shiftKey })}>
                                Motivation {index + 1}
                              </button>
                            </div>
                            {motOpen && (
                              <div className="book-tree-content">
                                <p>
                                  {parseMotivationLinks(motivation.text, motivation.citations).map((part, partIndex) => (
                                    part.kind === "text" ? (
                                      <span key={partIndex}>{part.text}</span>
                                    ) : (
                                      <button
                                        key={partIndex}
                                        type="button"
                                        className="motivation-link"
                                        onClick={() => handleCitation(part.citation)}
                                      >
                                        {part.text}
                                      </button>
                                    )
                                  ))}
                                </p>
                                {motivation.grounds && (
                                  <GroundsBlock grounds={motivation.grounds} />
                                )}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </article>
              );
            })}
          </>
        ) : (
          <p className="source-viewer-state">No report for this run.</p>
        )}
      </div>
    </FloatingWindow>
  );
}

function GroundsBlock({ grounds }: { grounds: NonNullable<ReasoningDiagnosisEntry["motivations"][number]["grounds"]> }) {
  const sections: Array<[string, Array<Record<string, unknown>> | undefined]> = [
    ["Qualifiers", grounds.qualifiers],
    ["Features", grounds.features],
    ["Patient", grounds.patient],
    ["Documents", grounds.documents],
    ["Nodes", grounds.nodes],
  ];
  return (
    <div className="diagnosis-viewer-grounds">
      {sections.map(([label, rows]) => {
        if (!rows?.length) {
          return null;
        }
        return (
          <div key={label}>
            <h5>{label}</h5>
            <ul>
              {rows.map((row, index) => (
                <li key={`${label}-${index}`}>
                  {String(row.id ?? row.field ?? row.name ?? row.link ?? JSON.stringify(row))}
                  {row.text ? `: ${String(row.text).slice(0, 240)}` : ""}
                  {row.value != null ? ` = ${String(row.value)}` : ""}
                </li>
              ))}
            </ul>
          </div>
        );
      })}
    </div>
  );
}
