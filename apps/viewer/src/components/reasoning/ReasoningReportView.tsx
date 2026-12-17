import { Fragment, useMemo, useState, type MouseEvent, type ReactNode } from "react";

import type {
  ReasoningCodeChecks,
  ReasoningReportChangeItem,
  ReasoningReportFold,
  ReasoningReportMeasurementItem,
  ReasoningReportNotAssessedItem,
  ReasoningReportSection,
  ReasoningReportWidget,
  ReasoningWikiTarget,
} from "../../services/api";
import type { ReportBlock } from "../../types";
import { applyFoldToggle } from "../../hooks/useFoldState";
import { FoldAllButtons } from "../FoldAllButtons";
import { FoldTriangle } from "../FoldTriangle";
import { AnnotatedStrip } from "../report/AnnotatedStrip";
import { ChangedSinceLastRun } from "../report/ChangedSinceLastRun";
import { ConfidenceLabel } from "../report/ConfidenceLabel";
import { ContiguousLeadMap } from "../report/ContiguousLeadMap";
import { EvidenceCard } from "../report/EvidenceCard";
import { FeatureTrend } from "../report/FeatureTrend";
import { ImpressionBanner } from "../report/ImpressionBanner";
import { MissingPatientInfo } from "../report/MissingPatientInfo";
import { ThresholdGauge } from "../report/ThresholdGauge";
import { WidgetActions } from "../widgets/WidgetActions";
import { AiText } from "../kit/AiText";
import type { ReportLink } from "../../utils/reportLinks";
import { reportSignalLinkFromBlock } from "../../utils/reportLinks";
import { StepLink } from "../report/widgetData";
import { humanizeId } from "../../utils/displayFormat";
import {
  collectSectionFoldIds,
  initialExpandedFolds,
  splitReasoningInline,
  wikiTargetReportLink,
  wikiTargetsFromRow,
  type InlineSegment,
} from "./reasoningReportParse";
import { measurementItemsFromSection, measurementProblemList, ReasoningMeasurementsTable } from "./ReasoningMeasurementsTable";
import { parseConclusionEvidenceBody } from "./reasoningConclusionEvidence";
import { renderProse, renderReasoningInline } from "./reasoningReportProse";

function WikiTargetLinks({
  targets,
  onReportLink,
  testIdPrefix,
}: {
  targets: ReasoningWikiTarget[];
  onReportLink?: (link: ReportLink) => void;
  testIdPrefix: string;
}) {
  if (!targets.length) {
    return null;
  }
  return (
    <span className="reasoning-report-wiki-links">
      {targets.map((target) => {
        const link = wikiTargetReportLink(target);
        if (!link) {
          return null;
        }
        return (
          <StepLink
            key={`${target.type}-${target.id}`}
            scheme={link.scheme}
            id={link.id}
            label={link.label}
            onReportLink={onReportLink}
            testId={`${testIdPrefix}-${target.type}-${target.id}`}
          />
        );
      })}
    </span>
  );
}

function widgetTitleForBlock(block: ReportBlock): string {
  if (block.type === "gauge") {
    return "Threshold gauge";
  }
  if (block.type === "missing") {
    return "Missing patient information";
  }
  if (block.type === "evidence") {
    return "Evidence";
  }
  if (block.type === "trend") {
    return "Feature trend";
  }
  if (block.type === "impression") {
    return "Impression";
  }
  if (block.type === "strip") {
    return "Annotated strip";
  }
  if (block.type === "leads") {
    return "Contiguous leads";
  }
  if (block.type === "changed") {
    return "Changed since last run";
  }
  if (block.type === "confidence") {
    return "Source certainty";
  }
  return "Report widget";
}

function ReasoningReportWidget({
  block,
  notMeasured,
  wikiTargets,
  onReportLink,
  widgetKey,
}: {
  block: ReportBlock;
  notMeasured: boolean;
  wikiTargets?: ReasoningWikiTarget[];
  onReportLink?: (link: ReportLink) => void;
  widgetKey: string;
}) {
  const targets = wikiTargets ?? [];
  const primaryLink = targets.length ? wikiTargetReportLink(targets[0]) : null;
  const signalLink = reportSignalLinkFromBlock(block);
  let body: ReactNode = null;
  if (notMeasured) {
    body = (
      <p className="reasoning-report-not-measured" data-testid="reasoning-report-not-measured">
        not measured
      </p>
    );
  } else if (block.type === "gauge") {
    body = <ThresholdGauge block={block} ruleViews={null} signal={null} />;
  } else if (block.type === "missing") {
    body = <MissingPatientInfo entries={block.entries ?? []} />;
  } else if (block.type === "evidence") {
    body = <EvidenceCard block={block} ruleViews={null} graph={null} sources={null} signal={null} onReportLink={onReportLink} />;
  } else if (block.type === "trend") {
    body = <FeatureTrend block={block} ruleViews={null} />;
  } else if (block.type === "impression") {
    body = <ImpressionBanner block={block} />;
  } else if (block.type === "strip") {
    body = <AnnotatedStrip block={block} ruleViews={null} signal={null} heartbeatIntervals={[]} />;
  } else if (block.type === "leads") {
    body = <ContiguousLeadMap block={block} />;
  } else if (block.type === "changed") {
    body = <ChangedSinceLastRun block={block} />;
  } else if (block.type === "confidence") {
    body = <ConfidenceLabel block={block} graph={null} />;
  }
  return (
    <WidgetActions
      widgetId={widgetKey}
      title={widgetTitleForBlock(block)}
      showOpenPage={Boolean(primaryLink && onReportLink)}
      showOpenInSignal={Boolean(signalLink && onReportLink)}
      onOpenPage={() => {
        if (primaryLink) {
          onReportLink?.(primaryLink);
        }
      }}
      onOpenInSignal={() => {
        if (signalLink) {
          onReportLink?.(signalLink);
        }
      }}
    >
      <span className="reasoning-report-embed-block">
        {targets.length ? (
          <WikiTargetLinks targets={targets} onReportLink={onReportLink} testIdPrefix={`reasoning-wiki-${widgetKey}`} />
        ) : null}
        {body}
      </span>
    </WidgetActions>
  );
}

function ReportFoldTree({
  folds,
  openFolds,
  toggleFold,
  renderBody,
}: {
  folds: ReasoningReportFold[];
  openFolds: Set<string>;
  toggleFold: (id: string, event: MouseEvent<HTMLButtonElement>) => void;
  renderBody: (fold: ReasoningReportFold) => ReactNode;
}) {
  return (
    <>
      {folds.map((fold) => {
        const foldId = fold.id;
        const open = openFolds.has(foldId);
        return (
          <article
            key={foldId}
            className="book-tree-node reasoning-report-fold"
            data-report-fold-id={foldId}
            data-testid={`reasoning-report-fold-${foldId}`}
          >
            <div className="book-tree-header-row">
              <button
                type="button"
                className="book-tree-toggle interactive"
                title="Shift+click to fold or unfold all nested children"
                onClick={(event) => toggleFold(foldId, event)}
                aria-expanded={open}
              >
                <FoldTriangle expanded={open} />
              </button>
              <button
                type="button"
                className="book-section-title"
                onClick={(event) => toggleFold(foldId, event)}
              >
                <span>{fold.title || foldId}</span>
              </button>
            </div>
            {open ? (
              <div className="book-tree-content" data-testid={`reasoning-report-fold-body-${foldId}`}>
                {renderBody(fold)}
                {(fold.folds ?? []).length ? (
                  <ReportFoldTree
                    folds={fold.folds ?? []}
                    openFolds={openFolds}
                    toggleFold={toggleFold}
                    renderBody={renderBody}
                  />
                ) : null}
              </div>
            ) : null}
          </article>
        );
      })}
    </>
  );
}

function buildDiagnosisLabelMap(sections: ReasoningReportSection[]): Map<string, string> {
  const labels = new Map<string, string>();
  for (const section of sections) {
    for (const fold of section.folds ?? []) {
      if (!fold.id?.startsWith("conclusion_") || fold.id.endsWith("_trace")) {
        continue;
      }
      const dxId = fold.id.slice("conclusion_".length);
      if (dxId && fold.title) {
        labels.set(dxId, fold.title);
      }
    }
  }
  return labels;
}

function notAssessedFolds(section: ReasoningReportSection): ReasoningReportFold[] {
  const items = (section.items ?? []).filter(isNotAssessedItem);
  if (!items.length) {
    return section.folds ?? [];
  }
  const byId = new Map((section.folds ?? []).map((fold) => [fold.id, fold]));
  return items.map((item) => {
    const dxId = String(item.diagnosis || item.label || "").trim();
    const foldId = dxId ? `not_assessed_${dxId}` : "";
    const existing = foldId ? byId.get(foldId) : undefined;
    const title = item.label || humanizeId(dxId);
    const body = existing?.body || [item.reason, item.missing_fields?.length ? `Missing: ${item.missing_fields.join(", ")}` : ""]
      .filter(Boolean)
      .join("\n");
    return {
      id: existing?.id || foldId || title,
      title: existing?.title || title,
      body,
      open: existing?.open ?? false,
      folds: existing?.folds,
    };
  });
}

function ConclusionEvidenceFoldBody({
  body,
  onEvidenceClick,
  codeChecks,
  onReportLink,
}: {
  body: string;
  onEvidenceClick: (evidenceId: string) => void;
  codeChecks?: ReasoningCodeChecks | null;
  onReportLink?: (link: ReportLink) => void;
}) {
  const parsed = parseConclusionEvidenceBody(body);
  if (!parsed.length) {
    return renderProse(body, "conclusion-evidence-fallback", (chunk, _proseKey) => chunk);
  }
  return (
    <ul className="reasoning-conclusion-evidence-list">
      {parsed.map((row) => {
        const hasChecks = Boolean(codeChecks?.by_evidence_id?.[row.evidenceId]);
        return (
          <li key={row.evidenceId} data-testid={`reasoning-conclusion-evidence-${row.evidenceId}`}>
            {hasChecks ? (
              <button
                type="button"
                className="reasoning-report-evidence-ref"
                data-evidence-id={row.evidenceId}
                data-testid={`reasoning-evidence-ref-${row.evidenceId}`}
                onClick={() => onEvidenceClick(row.evidenceId)}
              >
                {row.evidenceId}
              </button>
            ) : (
              <span className="reasoning-report-evidence-chip">{row.evidenceId}</span>
            )}
            <ul className="reasoning-conclusion-evidence-bullets">
              {row.bullets.map((bullet, index) => (
                <li key={`${row.evidenceId}-${index}`}>
                  {bullet.featureRef ? (
                    <>
                      <StepLink
                        scheme="feature"
                        id={bullet.featureRef.id}
                        label={bullet.featureRef.label}
                        onReportLink={onReportLink}
                      />
                      {bullet.featureRef.beats ? <span> beats {bullet.featureRef.beats}</span> : null}
                      {bullet.featureRef.lead ? <span> lead {bullet.featureRef.lead}</span> : null}
                    </>
                  ) : bullet.ruleRef ? (
                    <StepLink
                      scheme="rule"
                      id={bullet.ruleRef.id}
                      label={bullet.text}
                      onReportLink={onReportLink}
                    />
                  ) : bullet.quoteRef ? (
                    <StepLink
                      scheme="quote"
                      id={bullet.quoteRef.id}
                      label={bullet.text}
                      onReportLink={onReportLink}
                    />
                  ) : bullet.docRef ? (
                    <StepLink
                      scheme="quote"
                      id={bullet.docRef.id}
                      label={bullet.text}
                      onReportLink={onReportLink}
                    />
                  ) : (
                    bullet.text
                  )}
                </li>
              ))}
            </ul>
          </li>
        );
      })}
    </ul>
  );
}

function renderInlineSegments(
  segments: InlineSegment[],
  keyBase: string,
  onEvidenceClick: (evidenceId: string) => void,
  filledWidgets?: ReasoningReportWidget[],
  onReportLink?: (link: ReportLink) => void,
  diagnosisLabels?: Map<string, string>,
  codeChecks?: ReasoningCodeChecks | null,
  widgetOffset = 0,
): ReactNode {
  let embedIndex = widgetOffset;
  return segments.map((segment, index) => {
    const key = `${keyBase}-${index}`;
    if (segment.kind === "text") {
      return <Fragment key={key}>{renderReasoningInline(segment.text, key)}</Fragment>;
    }
    if (segment.kind === "diagnosis") {
      const label = diagnosisLabels?.get(segment.id) || humanizeId(segment.id);
      return (
        <StepLink
          key={key}
          scheme="node"
          id={segment.id}
          label={label}
          onReportLink={onReportLink}
          testId={`reasoning-diagnosis-ref-${segment.id}`}
        />
      );
    }
    if (segment.kind === "evidence") {
      const hasChecks = Boolean(codeChecks?.by_evidence_id?.[segment.id]);
      if (!hasChecks) {
        return (
          <span key={key} className="reasoning-report-evidence-ref is-static">
            {segment.id}
          </span>
        );
      }
      return (
        <button
          key={key}
          type="button"
          className="reasoning-report-evidence-ref"
          data-evidence-id={segment.id}
          data-testid={`reasoning-evidence-ref-${segment.id}`}
          onClick={() => onEvidenceClick(segment.id)}
        >
          {segment.id}
        </button>
      );
    }
    if (segment.kind === "value") {
      return (
        <span
          key={key}
          className="reasoning-report-value"
          data-testid="reasoning-report-value"
          data-feature={segment.feature}
          data-lead={segment.lead}
          data-rule={segment.rule}
        >
          {segment.text}
        </span>
      );
    }
    const widget = filledWidgets?.[embedIndex];
    embedIndex += 1;
    return (
      <span key={key} className="reasoning-report-embed">
        <ReasoningReportWidget
          block={segment.block}
          notMeasured={segment.notMeasured}
          wikiTargets={wikiTargetsFromRow(widget ?? {})}
          onReportLink={onReportLink}
          widgetKey={keyBase}
        />
      </span>
    );
  });
}

function normalizeNotAssessedItem(
  item: ReasoningReportNotAssessedItem | ReasoningReportChangeItem,
): ReasoningReportNotAssessedItem {
  if (item.kind === "not_assessed") {
    return item;
  }
  const { kind: _ignored, ...rest } = item;
  return { kind: "not_assessed", ...rest };
}

type ReasoningReportSectionItem =
  | ReasoningReportNotAssessedItem
  | ReasoningReportChangeItem
  | ReasoningReportMeasurementItem;

function normalizeReportSections(sections: ReasoningReportSection[]): ReasoningReportSection[] {
  return sections.map((section) => {
    if (section.id !== "not_assessed" || !section.items?.length) {
      return section;
    }
    return {
      ...section,
      items: section.items.map((item) => {
        if (isMeasurementItem(item)) {
          return item;
        }
        return normalizeNotAssessedItem(item);
      }),
    };
  });
}

function isNotAssessedItem(item: ReasoningReportSectionItem): item is ReasoningReportNotAssessedItem {
  return "kind" in item && item.kind === "not_assessed";
}

function isMeasurementItem(item: ReasoningReportSectionItem): item is ReasoningReportMeasurementItem {
  return !("kind" in item);
}

export function ReasoningReportView({
  sections,
  codeChecks,
  expandAllForPrint = false,
  showAiMarker = false,
  onReportLink,
}: {
  sections: ReasoningReportSection[];
  codeChecks?: ReasoningCodeChecks | null;
  expandAllForPrint?: boolean;
  showAiMarker?: boolean;
  onReportLink?: (link: ReportLink) => void;
}) {
  const normalizedSections = useMemo(() => normalizeReportSections(sections), [sections]);
  const diagnosisLabelMap = useMemo(() => buildDiagnosisLabelMap(normalizedSections), [normalizedSections]);
  const foldIds = useMemo(() => collectSectionFoldIds(normalizedSections), [normalizedSections]);
  const [expanded, setExpanded] = useState<Set<string>>(() => initialExpandedFolds(normalizedSections));
  const [linkedOpen, setLinkedOpen] = useState<Set<string>>(() => new Set());
  const [drawerEvidenceId, setDrawerEvidenceId] = useState<string | null>(null);

  const openFolds = expandAllForPrint ? new Set([...foldIds, ...linkedOpen]) : expanded;

  function toggleFold(id: string, event: MouseEvent<HTMLButtonElement>) {
    const descendants = foldIds.filter((foldId) => foldId !== id);
    setExpanded((current) =>
      applyFoldToggle(current, id, {
        recursive: event.shiftKey,
        descendants: event.shiftKey ? descendants : undefined,
      }),
    );
  }

  function openFoldTarget(target: string) {
    setLinkedOpen((current) => {
      const next = new Set(current);
      next.add(target);
      return next;
    });
    setExpanded((current) => {
      const next = new Set(current);
      next.add(target);
      return next;
    });
  }

  const hiddenSectionIds = useMemo(() => {
    if (expandAllForPrint) {
      return new Set<string>();
    }
    const hidden = new Set<string>();
    for (const section of normalizedSections) {
      if (section.id === "measurements") {
        const gate = normalizedSections.find((item) => item.fold_target === section.id);
        if (gate && !openFolds.has(section.id) && !openFolds.has(gate.id)) {
          hidden.add(section.id);
        }
      }
    }
    return hidden;
  }, [normalizedSections, openFolds, expandAllForPrint]);

  const drawerChecks =
    drawerEvidenceId && codeChecks?.by_evidence_id
      ? codeChecks.by_evidence_id[drawerEvidenceId]
      : null;

  function handleReportLink(link: ReportLink) {
    onReportLink?.(link);
  }

  function wrapModelSection(sectionId: string, body: ReactNode): ReactNode {
    if (!showAiMarker || (sectionId !== "findings" && sectionId !== "conclusion")) {
      return body;
    }
    return <AiText marked>{body}</AiText>;
  }

  return (
    <div
      className={`reasoning-report-view${expandAllForPrint ? " is-print-expanded" : ""}`}
      data-testid="reasoning-report-view"
    >
      {!expandAllForPrint ? (
        <FoldAllButtons
          onFoldAll={() => setExpanded(new Set())}
          onUnfoldAll={() => setExpanded(new Set(foldIds))}
          foldTestId="reasoning-report-fold-all"
          unfoldTestId="reasoning-report-unfold-all"
        />
      ) : null}
      {normalizedSections.map((section) => {
        if (hiddenSectionIds.has(section.id)) {
          return null;
        }
        const body = String(section.body ?? section.markdown ?? "");
        let widgetOrdinal = 0;
        const inlineRenderer = (chunk: string, key: string) => {
          const segments = splitReasoningInline(chunk, section.widgets);
          return segments.map((segment, index) => {
            const embed = segment.kind === "embed";
            const segmentKey = embed ? `${section.id}-${widgetOrdinal}` : `${key}-${index}`;
            const offset = embed ? widgetOrdinal : 0;
            if (embed) {
              widgetOrdinal += 1;
            }
            return (
              <Fragment key={segmentKey}>
                {renderInlineSegments(
                  [segment],
                  segmentKey,
                  (evidenceId) => {
                    if (codeChecks?.by_evidence_id?.[evidenceId]) {
                      setDrawerEvidenceId(evidenceId);
                    }
                  },
                  section.widgets,
                  handleReportLink,
                  diagnosisLabelMap,
                  codeChecks,
                  offset,
                )}
              </Fragment>
            );
          });
        };
        const segmentBody = renderProse(body, section.id, inlineRenderer);
        const measurementItems = measurementItemsFromSection(
          section.items?.filter(isMeasurementItem) as ReasoningReportMeasurementItem[] | undefined,
        );
        const skipBodyParagraph =
          section.id === "not_assessed" && (section.items?.filter(isNotAssessedItem).length ?? 0) > 0;
        return (
          <section
            key={section.id}
            className="reasoning-report-section"
            data-testid={`reasoning-report-section-${section.id}`}
            id={`reasoning-report-section-${section.id}`}
          >
            <h3>{section.title || section.id}</h3>
            {section.id === "measurements" && measurementItems.length ? (
              <>
                {measurementProblemList(measurementItems)}
                <ReasoningMeasurementsTable items={measurementItems} />
              </>
            ) : null}
            <div className="reasoning-report-body">
              {wrapModelSection(
                section.id,
                skipBodyParagraph ? null : section.id === "measurements" && measurementItems.length ? null : section.fold_target ? (
                  <button
                    type="button"
                    className="reasoning-report-fold-target"
                    data-testid={`reasoning-fold-target-${section.fold_target}`}
                    onClick={() => openFoldTarget(section.fold_target || "")}
                  >
                    {segmentBody}
                  </button>
                ) : (
                  segmentBody
                ),
              )}
            </div>
            {section.id === "not_assessed" ? (
              <MissingPatientInfo
                entries={[{
                  fields: Array.from(new Set(
                    (section.items ?? []).filter(isNotAssessedItem).flatMap((item) => item.missing_fields ?? []),
                  )).map((id) => ({ id })),
                }]}
              />
            ) : null}
            <ReportFoldTree
              folds={
                section.id === "not_assessed"
                  ? notAssessedFolds(section)
                  : section.folds ?? []
              }
              openFolds={openFolds}
              toggleFold={toggleFold}
              renderBody={(fold) => {
                if (fold.id.startsWith("conclusion_") && !fold.id.endsWith("_trace")) {
                  return (
                    <ConclusionEvidenceFoldBody
                      body={String(fold.body ?? "")}
                      codeChecks={codeChecks}
                      onReportLink={handleReportLink}
                      onEvidenceClick={(evidenceId) => {
                        if (codeChecks?.by_evidence_id?.[evidenceId]) {
                          setDrawerEvidenceId(evidenceId);
                        }
                      }}
                    />
                  );
                }
                return renderProse(String(fold.body ?? ""), fold.id, (chunk, key) =>
                  renderInlineSegments(
                    splitReasoningInline(chunk, fold.widgets ?? section.widgets),
                    key,
                    (evidenceId) => {
                      if (codeChecks?.by_evidence_id?.[evidenceId]) {
                        setDrawerEvidenceId(evidenceId);
                      }
                    },
                    fold.widgets ?? section.widgets,
                    handleReportLink,
                    diagnosisLabelMap,
                    codeChecks,
                  ),
                );
              }}
            />
          </section>
        );
      })}
      {drawerEvidenceId && drawerChecks ? (
        <aside className="reasoning-report-evidence-drawer" data-testid="reasoning-report-evidence-drawer">
          <header>
            <strong>{drawerEvidenceId}</strong>
            <button type="button" onClick={() => setDrawerEvidenceId(null)}>
              Close
            </button>
          </header>
          <ul data-testid="reasoning-report-code-checks">
            {Object.entries(drawerChecks).map(([checkKey, value]) => (
              <li key={checkKey}>
                {checkKey}: {String(value)}
              </li>
            ))}
          </ul>
        </aside>
      ) : null}
    </div>
  );
}
