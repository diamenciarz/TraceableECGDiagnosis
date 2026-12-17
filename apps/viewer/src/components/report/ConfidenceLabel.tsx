import type { ConfidenceBlock, GraphResponse, StatedFigure } from "../../types";
import { storedQuotesForNode, type QuoteExcerpt } from "../../utils/quoteExcerpts";

type ConfidenceLabelProps = {
  block: ConfidenceBlock;
  graph?: GraphResponse | null;
  onOpenSource?: (sourceId: string) => void;
  showUnlabelledValue?: boolean;
};

function formatConfidenceValue(value: ConfidenceBlock["value"]): string {
  if (value === null || value === undefined) {
    return "";
  }
  return String(value).trim();
}

function figureLine(figure: StatedFigure): string {
  return `${figure.label}: ${figure.value}`;
}

function quotesForBlock(
  graph: GraphResponse | null | undefined,
  nodeId: string,
  sourceId: string,
): QuoteExcerpt[] {
  if (!sourceId) {
    return [];
  }
  const matched = storedQuotesForNode(graph, nodeId, sourceId);
  if (matched.length) {
    return matched;
  }
  return storedQuotesForNode(graph, nodeId);
}

function figureNodes(figures: StatedFigure[], keyPrefix: string) {
  return figures.map((figure, index) => (
    <p key={`${keyPrefix}-${figure.label}-${figure.value}-${index}`} className="report-confidence-figure">
      {figureLine(figure)}
    </p>
  ));
}

export function ConfidenceLabel({
  block,
  graph = null,
  onOpenSource,
  showUnlabelledValue = false,
}: ConfidenceLabelProps) {
  const nodeId = (block.node || "").trim();
  const sourceId = (block.source || "").trim();
  const valueText = showUnlabelledValue ? formatConfidenceValue(block.value) : "";
  const figures = block.stated_figures ?? [];
  const quotes = quotesForBlock(graph, nodeId, sourceId);
  const openSourceId = (quotes[0]?.sourceId || sourceId).trim();
  return (
    <aside className="report-widget report-confidence" data-testid="report-confidence">
      <header className="report-widget-title">Source certainty</header>
      {valueText ? <p className="report-confidence-value">{valueText}</p> : null}
      {quotes.map((row) => (
        <blockquote key={`${row.sourceId}-${row.sentence}`} className="report-quote-body">
          <p className="report-quote-source">{row.sourceId || sourceId}</p>
          {row.sentence}
          {figureNodes(figures, `${row.sourceId}-${row.sentence}`)}
        </blockquote>
      ))}
      {quotes.length === 0 ? figureNodes(figures, "figures") : null}
      {openSourceId ? (
        <button type="button" className="open-sources-button" onClick={() => onOpenSource?.(openSourceId)}>
          Open in Source
        </button>
      ) : null}
    </aside>
  );
}
