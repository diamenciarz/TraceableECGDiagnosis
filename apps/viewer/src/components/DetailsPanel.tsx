import {
  useMemo,
  useState,
} from "react";

import { canonicalNodeType } from "../constants";
import type { DetailEntity, GraphResponse, NodeHistoryEvent, SourcePayload } from "../types";
import { FoldTriangle } from "./FoldTriangle";
import { QuoteChip } from "./QuoteChip";
import { Icon } from "./kit/Icon";
import { NodeAttributeList } from "./details/NodeAttributeList";
import { SubtypeLinks } from "./details/SubtypeLinks";
import { ConflictDecision } from "./report/ConflictDecision";
import { MarkdownView } from "./MarkdownView";
import { normalizeBookNewlines } from "../utils/bookText";
import { subtypeGroups } from "../utils/detailsGraph";
import { quoteTextMarks, renderSourcePageContent, resolveSourceQuotes } from "../utils/qualifierQuotes";
import { quoteGroups } from "../utils/quoteDisplay";
import { sourceConflictView } from "../utils/quoteExcerpts";
import { sectionTitleForSource } from "../utils/sourceTitle";

type DetailsPanelProps = {
  entity: DetailEntity;
  sources: Record<string, SourcePayload>;
  nodeHistory?: NodeHistoryEvent[];
  onSourceClick: (sourceId: string) => void;
  onOpenInSource: (sourceId: string) => void;
  onCiteClick?: (articleId: string, sourceId: string) => void;
  onGraphWriteClick?: (name: string) => void;
  graph?: GraphResponse | null;
  onOpenWikiPage?: () => void;
  onOpenSubtreeTab?: () => void;
};

function linkTargetName(event: NodeHistoryEvent): string | null {
  const details = event.details ?? {};
  const edge = details.edge;
  const fromEdge =
    edge && typeof edge === "object" && !Array.isArray(edge)
      ? (edge as { to?: unknown }).to
      : undefined;
  const raw = details.to ?? details.target ?? fromEdge;
  if (typeof raw !== "string") {
    return null;
  }
  const target = raw.trim();
  return target || null;
}

export function DetailsPanel({
  entity,
  sources,
  nodeHistory = [],
  onSourceClick,
  onOpenInSource,
  onCiteClick,
  onGraphWriteClick,
  graph = null,
  onOpenWikiPage,
  onOpenSubtreeTab,
}: DetailsPanelProps) {
  const [expandedQuoteKeys, setExpandedQuoteKeys] = useState<Set<string>>(new Set());

  const sourceIds = useMemo(() => {
    if (!entity) return [];
    return entity.kind === "node" ? entity.node.sources : entity.edge.sources;
  }, [entity]);

  const attributes = useMemo(() => {
    if (!entity) return [];

    if (entity.kind === "node") {
      const nodeType = canonicalNodeType(entity.node.type);
      const rawType = String(entity.node.type || "").trim();
      const hiddenKeys = new Set<string>(["quote", "sources", "name", "label"]);
      if (nodeType === "ECG") {
        hiddenKeys.add("datatype");
        hiddenKeys.add("ecg_feature");
        hiddenKeys.add("lead_scope");
      }
      if (rawType.toLowerCase() === "patient") {
        hiddenKeys.add("subject_key");
      }
      return Object.entries(entity.node.attrs).filter(
        ([key]) => !hiddenKeys.has(key.toLowerCase()),
      );
    }

    const skip = new Set(["from", "to", "relation", "relationship"]);
    return Object.entries(entity.edge.attrs).filter(([key]) => !skip.has(key));
  }, [entity]);

  const history = useMemo(() => {
    if (!entity || entity.kind !== "node") {
      return [];
    }
    const nodeId = entity.node.id;
    const label = entity.node.label;
    const normalize = (value: string) => value.trim().toLowerCase().replace(/[\s-]+/g, "_");
    const nodeKey = normalize(nodeId);
    const labelKey = normalize(label);
    return nodeHistory
      .filter((event) => {
        const key = normalize(event.node || "");
        return event.node === nodeId || event.node === label || key === nodeKey || key === labelKey;
      })
      .slice()
      .reverse();
  }, [entity, nodeHistory]);

  const subtypes = useMemo(() => {
    if (!entity || entity.kind !== "node" || canonicalNodeType(entity.node.type) !== "Diagnosis") {
      return { parents: [], children: [] };
    }
    return subtypeGroups(graph, entity.node.id);
  }, [entity, graph]);

  return (
    <aside className="details-panel" data-testid="details-panel">
      <div className="details-header">
        {!entity && <h3>Details</h3>}
        {entity?.kind === "node" && (
          <p className="details-title-line">
            <span className="details-kind">Node Details</span>
            <span className="details-inline-fields">
              <span className="details-inline-key">name</span>
              <span className="details-inline-value">{normalizeBookNewlines(entity.node.label)}</span>
              <span className="details-inline-key">label</span>
              <span className="details-inline-value">{normalizeBookNewlines(entity.node.id)}</span>
              <span className="details-inline-key">type</span>
              <span className="details-inline-value">{normalizeBookNewlines(entity.node.type)}</span>
            </span>
          </p>
        )}
        {entity?.kind === "edge" && (
          <p className="details-title-line">
            <span className="details-kind">Edge Details</span>
            <span className="details-inline-fields">
              <span className="details-inline-key">from</span>
              <span className="details-inline-value">{normalizeBookNewlines(entity.edge.from)}</span>
              <span className="details-inline-key">to</span>
              <span className="details-inline-value">{normalizeBookNewlines(entity.edge.to)}</span>
            </span>
          </p>
        )}
        {entity?.kind !== "edge" && (
          <div className="details-header-actions">
            <button
              type="button"
              className="open-sources-button"
              disabled={Boolean(entity) && sourceIds.length === 0}
              onClick={() => {
                onOpenInSource(sourceIds[0] ?? "");
              }}
            >
              <Icon name="open-page" label="Open Sources" />
            </button>
            {onOpenWikiPage ? (
              <button
                type="button"
                className="action-btn"
                data-testid="details-open-page"
                onClick={onOpenWikiPage}
              >
                <Icon name="open-page" label="Open page" />
              </button>
            ) : null}
            {onOpenSubtreeTab ? (
              <button
                type="button"
                className="action-btn"
                data-testid="details-open-subtree"
                onClick={onOpenSubtreeTab}
              >
                <Icon name="detach" label="Open subtree as tab" />
              </button>
            ) : null}
          </div>
        )}
      </div>

      {!entity && <p>Select a node or edge to inspect.</p>}

      {entity && (
        <>
          <NodeAttributeList attributes={attributes} />

          {entity.kind === "node" && (
            <section data-testid="node-sources">
              <div className="sources-heading-row">
                <h4>Sources</h4>
                {sourceIds.length === 0 ? (
                  <p className="sources-empty">No sources available.</p>
                ) : (
                  <div className="source-chip-row">
                    {sourceIds.map((sourceId) => (
                      <button
                        key={sourceId}
                        type="button"
                        className="source-chip"
                        data-testid={`source-chip-${sourceId}`}
                        onClick={() => onOpenInSource(sourceId)}
                      >
                        {sourceId}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </section>
          )}

          {entity.kind === "node" && (
            <SubtypeLinks
              parents={subtypes.parents}
              children={subtypes.children}
              onOpen={onGraphWriteClick}
            />
          )}

          {entity.kind === "node" && (
            <section className="node-history" data-testid="node-history">
              <h4>Node History</h4>
              {history.length === 0 && (
                <p className="sources-empty">
                  {nodeHistory.length === 0
                    ? "No node_history.json loaded with this graph."
                    : "No history events for this node."}
                </p>
              )}
              {history.map((event) => {
                const targetName = linkTargetName(event);
                const conflict = event.op === "source_conflict_resolved" ? sourceConflictView(event, sources) : null;
                const conflictViews = conflict && conflict.kind !== "unspecified" ? [conflict] : [];
                return (
                <article key={event.event_id || `${event.at}-${event.op}`} className="node-history-event">
                  <header className="node-history-event-header">
                    <span className="node-history-op">{event.op || "edit"}</span>
                    {targetName ? (
                      <button
                        type="button"
                        className="node-history-target-button"
                        aria-label={`Target ${targetName}`}
                        onClick={() => onGraphWriteClick?.(targetName)}
                      >
                        <span className="node-history-target-kind">Target</span>
                        <span className="node-history-target-name">{targetName}</span>
                      </button>
                    ) : (
                      event.tool ? <span className="node-history-tool">{event.tool}</span> : null
                    )}
                    {event.at ? <time dateTime={event.at}>{event.at.replace("T", " ").slice(0, 19)}</time> : null}
                  </header>
                  {event.thoughts ? <p className="node-history-thoughts">{event.thoughts}</p> : null}
                  <ConflictDecision
                    views={conflictViews}
                    onOpenSource={onOpenInSource}
                    showHeading={false}
                    showReason={false}
                    testId="history-conflict-decision"
                  />
                  <div className="node-history-quotes">
                    {quoteGroups(event.quotes).map((group) => {
                      const sourceId = group.sourceId;
                      const spans = group.displays;
                      if (spans.length === 0) {
                        return null;
                      }
                      const key = `${event.event_id}:${sourceId}`;
                      const expanded = expandedQuoteKeys.has(key);
                      const source = sources[sourceId];
                      const sectionTitle = sectionTitleForSource(source, sourceId);
                      const highlights = resolveSourceQuotes(
                        { [sourceId]: group.highlights },
                        [sourceId],
                        sources,
                      );
                      return (
                        <div key={key} className={`node-history-quote ${expanded ? "expanded" : "collapsed"}`}>
                          <QuoteChip
                            aria-expanded={expanded}
                            onClick={() => {
                              onSourceClick(sourceId);
                              setExpandedQuoteKeys((previous) => {
                                const next = new Set(previous);
                                if (expanded) {
                                  next.delete(key);
                                } else {
                                  next.add(key);
                                }
                                return next;
                              });
                            }}
                          >
                            <span className="fold-toggle" aria-hidden="true">
                              <FoldTriangle expanded={expanded} />
                            </span>
                            <span className="node-history-quote-list">
                              {spans.map((span, quoteIndex) => (
                                <span key={`${key}-quote-${quoteIndex}`} className="node-history-quote-item">
                                  <span className="node-history-quote-bullet" aria-hidden="true">•</span>
                                  <span>{span}</span>
                                </span>
                              ))}
                            </span>
                          </QuoteChip>
                          {expanded && source && (
                            <div className="node-history-quote-section">
                              <div className="node-history-quote-section-header">
                                <h5 className="node-history-quote-title">{sectionTitle}</h5>
                                <button
                                  type="button"
                                  className="open-in-book-button"
                                  onClick={() => onOpenInSource(sourceId)}
                                >
                                  <Icon name="open-in-signal" label="Open in Source" />
                                </button>
                              </div>
                              {source.original_format === "markdown" ? (
                                <MarkdownView
                                  source={normalizeBookNewlines(source.page_content)}
                                  marks={quoteTextMarks(
                                    normalizeBookNewlines(source.page_content),
                                    highlights[sourceId] ?? group.highlights,
                                    "source-quote-highlight",
                                    `history-quote-${sourceId}`,
                                  )}
                                  citations={{
                                    fileName: String(source.metadata?.file_name ?? ""),
                                    version: String(source.metadata?.version ?? ""),
                                    citeTestId: (id) => `source-cite-${sourceId}-${id}`,
                                    articleTestId: (id) => `source-article-${sourceId}-${id}`,
                                    onCiteClick: (articleId, event) => {
                                      event.stopPropagation();
                                      onCiteClick?.(articleId, sourceId);
                                    },
                                    onArticleClick: (articleId, event) => {
                                      event.stopPropagation();
                                      onCiteClick?.(articleId, sourceId);
                                    },
                                  }}
                                  testId={`history-markdown-${sourceId}`}
                                />
                              ) : (
                                <p>
                                  {renderSourcePageContent(
                                    normalizeBookNewlines(source.page_content),
                                    highlights[sourceId] ?? group.highlights,
                                    {
                                      testIdPrefix: `history-quote-${sourceId}`,
                                      citations: {
                                        sourceId,
                                        onCiteClick,
                                        onArticleClick: onCiteClick,
                                      },
                                    },
                                  )}
                                </p>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </article>
                );
              })}
            </section>
          )}

          {entity.kind === "edge" && (
            <section>
              <div className="sources-heading-row">
                <h4>Sources</h4>
                {sourceIds.length === 0 && <p className="sources-empty">No sources available.</p>}
                <div className="source-chip-row">
                  {sourceIds.map((sourceId) => (
                    <button
                      key={sourceId}
                      className="source-chip"
                      onClick={() => onSourceClick(sourceId)}
                    >
                      {sourceId}
                    </button>
                  ))}
                </div>
              </div>
            </section>
          )}
        </>
      )}
    </aside>
  );
}
