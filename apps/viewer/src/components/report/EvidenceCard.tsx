import type { EvidenceBlock, GraphResponse, RuleVisualization, SignalDataPayload, SourcePayload } from "../../types";
import { humanizeId } from "../../utils/displayFormat";
import { sourceConflictViews, storedQuotesForNode } from "../../utils/quoteExcerpts";
import type { ReportLink } from "../../utils/reportLinks";
import { ConflictDecision } from "./ConflictDecision";
import {
  StepLink,
  featureValues,
  formatWidgetValue,
  ruleByName,
  ruleOutputs,
  subjectField,
} from "./widgetData";

type EvidenceCardProps = {
  block: EvidenceBlock;
  ruleViews?: RuleVisualization[] | null;
  graph?: GraphResponse | null;
  signal?: SignalDataPayload | null;
  sources?: Record<string, SourcePayload> | null;
  onReportLink?: (link: ReportLink) => void;
  onOpenSource?: (sourceId: string) => void;
};

export function EvidenceCard({
  block,
  ruleViews = null,
  graph = null,
  signal = null,
  sources = null,
  onReportLink,
  onOpenSource,
}: EvidenceCardProps) {
  const diagnosis = (block.diagnosis || "").trim();
  const ruleName = (block.rule || "").trim();
  const quoteNode = (block.node || diagnosis).trim();
  const features = block.features ?? [];
  const patients = block.patient ?? [];
  const beats = [...(block.beats ?? [])].sort((left, right) => left - right);
  const rule = ruleByName(ruleViews, ruleName);
  const outputs = ruleOutputs(rule);
  const quotes = storedQuotesForNode(graph, quoteNode);
  const conflicts = sourceConflictViews(graph, diagnosis, sources).concat(
    quoteNode !== diagnosis ? sourceConflictViews(graph, quoteNode, sources) : [],
  );

  return (
    <article className="report-widget report-evidence" data-testid="report-evidence">
      <header className="report-widget-title">
        Evidence
        {diagnosis ? (
          <>
            {" · "}
            <StepLink scheme="node" id={diagnosis} label={humanizeId(diagnosis)} onReportLink={onReportLink} />
          </>
        ) : null}
      </header>
      {ruleName ? (
        <p className="report-widget-line">
          Rule <StepLink scheme="rule" id={ruleName} label={humanizeId(ruleName)} onReportLink={onReportLink} />
          {rule?.formula ? <span> · {rule.formula}</span> : null}
        </p>
      ) : null}
      {beats.length ? (
        <ul className="report-evidence-beats">
          {beats.map((ordinal) => {
            const output = outputs.get(ordinal);
            const seenFeatures = new Set<string>();
            return (
              <li key={ordinal}>
                <StepLink scheme="beat" id={String(ordinal)} label={`Beat ${ordinal}`} onReportLink={onReportLink} />
                {output !== undefined ? <span> · {formatWidgetValue(output)}</span> : null}
                {features.map((feature) => {
                  if (seenFeatures.has(feature)) {
                    return null;
                  }
                  seenFeatures.add(feature);
                  const value = featureValues(ruleViews, feature, ruleName).get(ordinal);
                  return (
                    <span key={feature}>
                      {" · "}
                      <StepLink scheme="feature" id={feature} label={humanizeId(feature)} onReportLink={onReportLink} />
                      {value !== undefined ? <span> {formatWidgetValue(value)}</span> : null}
                    </span>
                  );
                })}
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="report-widget-line" data-testid="report-evidence-all-beats">
          All beats
          {features.filter((feature, index, list) => list.indexOf(feature) === index).map((feature) => (
            <span key={feature}>
              {" · "}
              <StepLink scheme="feature" id={feature} label={humanizeId(feature)} onReportLink={onReportLink} />
            </span>
          ))}
        </p>
      )}
      {patients.map((field) => {
        const value = subjectField(signal, field);
        return (
          <p key={field} className="report-widget-line">
            <StepLink scheme="patient" id={field} label={humanizeId(field)} onReportLink={onReportLink} />
            {value ? <span> {value}</span> : null}
          </p>
        );
      })}
      {quotes.map((row) => (
        <blockquote key={`${row.sourceId}-${row.sentence}`} className="report-quote-body">
          {row.sentence}
          {row.sourceId ? (
            <button type="button" className="open-sources-button" onClick={() => onOpenSource?.(row.sourceId)}>
              Open in Source
            </button>
          ) : null}
        </blockquote>
      ))}
      <ConflictDecision views={conflicts} onOpenSource={onOpenSource} />
    </article>
  );
}
