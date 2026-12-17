import type { MouseEvent, ReactElement } from "react";

import type { AgentReasoningMessage } from "../types";
import {
  formatVisitTime,
  isNodeHistoryMessage,
  joinVisitSearchFields,
  visitFieldAnchorBase,
  visitFromMessage,
  visitSearchFields,
  type SectionVisit,
  type VisitSearchField,
} from "../utils/sectionReasoning";
import { fieldOverlapsForMatches, findQueryMatches } from "../utils/bookSearch";
import { renderHighlightedRanges } from "../utils/bookText";

type GraphWriteHandlers = {
  onGraphWriteClick?: (name: string) => void;
  onGraphWriteDoubleClick?: (name: string) => void;
  onGraphWriteMiddleClick?: (name: string) => void;
};

type SectionReasoningPanelProps = {
  sectionId: string;
  messages: AgentReasoningMessage[];
  expanded: boolean;
  onToggle: () => void;
  searchQuery: string;
} & GraphWriteHandlers;

function graphWriteButtonProps(name: string, handlers: GraphWriteHandlers) {
  return {
    onClick: () => handlers.onGraphWriteClick?.(name),
    onDoubleClick: () => handlers.onGraphWriteDoubleClick?.(name),
    onMouseDown: (event: MouseEvent<HTMLButtonElement>) => {
      if (event.button !== 1) {
        return;
      }
      event.preventDefault();
      handlers.onGraphWriteMiddleClick?.(name);
    },
  };
}

function highlightVisit(
  visit: SectionVisit,
  searchQuery: string,
  sectionId: string,
  visitIndex: number,
) {
  const fields = visitSearchFields(visit);
  const joined = joinVisitSearchFields(fields);
  const matches = findQueryMatches(joined.haystack, searchQuery);
  const highlight = (field: VisitSearchField | undefined) => {
    if (!field) {
      return "";
    }
    const range = joined.ranges.find((item) => item.field === field);
    const ranges = range ? fieldOverlapsForMatches(range.start, range.end, matches) : [];
    return renderHighlightedRanges(field.text, ranges, visitFieldAnchorBase(sectionId, visitIndex, field));
  };
  const fieldOf = (kind: VisitSearchField["kind"], extra?: Partial<VisitSearchField>) => (
    fields.find((field) => (
      field.kind === kind
      && (extra?.quoteIndex === undefined || field.quoteIndex === extra.quoteIndex)
      && (extra?.writeName === undefined || field.writeName === extra.writeName)
    ))
  );
  return { highlight, fieldOf };
}

function EditCard({
  message,
  searchQuery,
  sectionId,
  visitIndex,
  onGraphWriteClick,
  onGraphWriteDoubleClick,
  onGraphWriteMiddleClick,
}: {
  message: AgentReasoningMessage;
  searchQuery: string;
  sectionId: string;
  visitIndex: number;
} & GraphWriteHandlers): ReactElement {
  const visit = visitFromMessage(message);
  const details = message.details ?? {};
  const op = String(details.op || message.role || "edit");
  const node = String(details.node || "");
  const timeLabel = formatVisitTime(visit.updatedAt);
  const { highlight, fieldOf } = highlightVisit(visit, searchQuery, sectionId, visitIndex);
  return (
    <article className="book-reasoning-edit" data-testid="book-reasoning-edit">
      <header className="book-reasoning-edit-header">
        <span className="book-reasoning-edit-op">{highlight(fieldOf("role")) || op}</span>
        {node ? (
          <button
            type="button"
            className="book-reasoning-visit-write"
            data-testid="book-reasoning-visit-write"
            {...graphWriteButtonProps(node, {
              onGraphWriteClick,
              onGraphWriteDoubleClick,
              onGraphWriteMiddleClick,
            })}
          >
            {highlight(fieldOf("write", { writeName: node })) || node}
          </button>
        ) : null}
        {timeLabel ? (
          <span className="book-reasoning-visit-meta">
            <time dateTime={visit.updatedAt}>{timeLabel}</time>
          </span>
        ) : null}
      </header>
      {visit.quotes.length > 0 ? (
        <ul className="book-reasoning-edit-quotes">
          {visit.quotes.map((span, index) => (
            <li key={`${node}-quote-${index}`}>
              {highlight(fieldOf("quote", { quoteIndex: index })) || span}
            </li>
          ))}
        </ul>
      ) : null}
    </article>
  );
}

export function SectionReasoningPanel({
  sectionId,
  messages,
  expanded,
  onToggle,
  searchQuery,
  onGraphWriteClick,
  onGraphWriteDoubleClick,
  onGraphWriteMiddleClick,
}: SectionReasoningPanelProps): ReactElement {
  const writes = messages.filter(isNodeHistoryMessage);
  const items = writes.length > 0 ? writes : messages;
  const countLabel = items.length === 1 ? "1 write" : `${items.length} writes`;

  return (
    <div className="book-reasoning-panel" data-testid="book-reasoning-panel">
      <button
        type="button"
        className="book-reasoning-section-toggle"
        onClick={onToggle}
        aria-expanded={expanded}
      >
        <span>{expanded ? "Hide section use history" : "Show section use history"}</span>
        <span className="book-reasoning-section-count">{countLabel}</span>
      </button>

      {expanded && (
        <div className="book-reasoning-message-list">
          {items.map((message, visitIndex) => (
            <EditCard
              key={`${sectionId}:${visitIndex}`}
              message={message}
              searchQuery={searchQuery}
              sectionId={sectionId}
              visitIndex={visitIndex}
              onGraphWriteClick={onGraphWriteClick}
              onGraphWriteDoubleClick={onGraphWriteDoubleClick}
              onGraphWriteMiddleClick={onGraphWriteMiddleClick}
            />
          ))}
        </div>
      )}
    </div>
  );
}
