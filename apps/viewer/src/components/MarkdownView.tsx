import { Fragment, type MouseEvent, type ReactNode } from "react";

import { SectionIdLink } from "./SectionIdLink";
import type { TextMark } from "../utils/bookText";
import {
  normalizeMarkdown,
  parseBlocks,
  parseInline,
  safeMarkdownHref,
  type Block,
  type Inline,
} from "../utils/markdownTokens";
import { isSectionIdField, parseSourceId } from "../utils/sourceId";

type MarkdownViewProps = {
  source: string;
  className?: string;
  testId?: string;
  /** Offsets are into `source` after `\r\n` / `\r` become `\n`. */
  marks?: TextMark[];
  citations?: MarkdownCitations;
  /** Override default link URL validation (defaults to safeMarkdownHref, without grammar schemes). */
  linkHref?: (raw: string) => string | null;
};

export type MarkdownCitations = {
  fileName: string;
  version: string;
  onCiteClick: (articleId: string, event: MouseEvent<HTMLButtonElement>) => void;
  onArticleClick: (articleId: string, event: MouseEvent<HTMLButtonElement>) => void;
  citeTestId?: (id: string) => string;
  articleTestId?: (id: string) => string;
  articleDomId?: (articleId: string) => string;
};

type MarkState = {
  marks: TextMark[];
  placedAnchors: Set<string>;
  placedTests: Set<string>;
  key: number;
};

function claim(seen: Set<string>, value: string | undefined): string | undefined {
  if (!value || seen.has(value)) {
    return undefined;
  }
  seen.add(value);
  return value;
}

function applyMarks(text: string, offset: number, state: MarkState | null): ReactNode {
  if (!text || !state || state.marks.length === 0) {
    return text;
  }
  const end = offset + text.length;
  const hits = state.marks
    .map((mark) => ({
      mark,
      localStart: Math.max(mark.start, offset) - offset,
      localEnd: Math.min(mark.end, end) - offset,
    }))
    .filter((hit) => hit.localStart < hit.localEnd)
    .sort((left, right) => left.localStart - right.localStart || right.localEnd - left.localEnd);
  if (hits.length === 0) {
    return text;
  }
  const parts: ReactNode[] = [];
  let cursor = 0;
  hits.forEach((hit) => {
    if (hit.localStart < cursor) {
      return;
    }
    if (hit.localStart > cursor) {
      parts.push(text.slice(cursor, hit.localStart));
    }
    const key = state.key;
    state.key += 1;
    parts.push(
      <mark
        key={key}
        className={hit.mark.className}
        data-search-anchor={claim(state.placedAnchors, hit.mark.anchor)}
        data-testid={claim(state.placedTests, hit.mark.testId)}
      >
        {text.slice(hit.localStart, hit.localEnd)}
      </mark>,
    );
    cursor = hit.localEnd;
  });
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
}

function claimOverlapping(start: number, end: number, state: MarkState | null): { anchor?: string; testId?: string } {
  if (!state) {
    return {};
  }
  let anchor: string | undefined;
  let testId: string | undefined;
  for (const mark of state.marks) {
    if (mark.end <= start || mark.start >= end) {
      continue;
    }
    if (!anchor) {
      anchor = claim(state.placedAnchors, mark.anchor);
    }
    if (!testId) {
      testId = claim(state.placedTests, mark.testId);
    }
  }
  return { anchor, testId };
}

type ResolveHref = (raw: string) => string | null;

function renderInlineNodes(
  nodes: Inline[],
  state: MarkState | null,
  citations: MarkdownCitations | undefined,
  resolveHref: ResolveHref,
): ReactNode[] {
  return nodes.map((node, index) => renderInlineNode(node, index, state, citations, resolveHref));
}

function renderInlineNode(
  node: Inline,
  key: number,
  state: MarkState | null,
  citations: MarkdownCitations | undefined,
  resolveHref: ResolveHref,
): ReactNode {
  if (node.kind === "text") {
    return <Fragment key={key}>{applyMarks(node.text, node.offset, state)}</Fragment>;
  }
  if (node.kind === "strong") {
    return (
      <strong key={key}>
        {renderInlineNodes(node.children, state, citations, resolveHref)}
      </strong>
    );
  }
  if (node.kind === "em") {
    return (
      <em key={key}>
        {renderInlineNodes(node.children, state, citations, resolveHref)}
      </em>
    );
  }
  if (node.kind === "code") {
    return <code key={key}>{applyMarks(node.text, node.offset + 1, state)}</code>;
  }
  if (node.kind === "cite") {
    return renderCite(node, key, state, citations);
  }
  if (node.kind === "article") {
    return renderArticle(node, key, state, citations);
  }
  if (node.kind === "link") {
    return renderLink(node, key, state, citations, resolveHref);
  }
  return <Fragment key={key}>{applyMarks(node.raw, node.offset, state)}</Fragment>;
}

function renderCite(
  node: Extract<Inline, { kind: "cite" }>,
  key: number,
  state: MarkState | null,
  citations?: MarkdownCitations,
): ReactNode {
  if (!citations) {
    return applyMarks(node.raw, node.offset, state);
  }
  const buttons = node.ids.map((entry, idIndex) => (
    <span key={`${key}-${entry.id}-${idIndex}`}>
      {idIndex > 0 ? <span className="book-cite-sep">,</span> : null}
      <button
        type="button"
        className="book-cite-link"
        data-testid={citations.citeTestId?.(entry.id) ?? `book-cite-${entry.id}`}
        onClick={(event) => {
          event.stopPropagation();
          citations.onCiteClick(entry.id, event);
        }}
      >
        {applyMarks(entry.id, entry.offset, state)}
      </button>
    </span>
  ));
  const leftover = claimOverlapping(node.offset, node.offset + node.raw.length, state);
  return (
    <span key={key} className="book-cite-group" data-search-anchor={leftover.anchor} data-testid={leftover.testId}>
      {buttons}
    </span>
  );
}

function renderArticle(
  node: Extract<Inline, { kind: "article" }>,
  key: number,
  state: MarkState | null,
  citations?: MarkdownCitations,
): ReactNode {
  if (!citations) {
    return applyMarks(node.raw, node.offset, state);
  }
  const idOffset = node.offset + "\\article{".length;
  const label = applyMarks(node.id, idOffset, state);
  const leftover = claimOverlapping(node.offset, node.offset + node.raw.length, state);
  return (
    <button
      key={key}
      type="button"
      className="book-article-link"
      id={citations.articleDomId?.(node.id)}
      data-testid={citations.articleTestId?.(node.id) ?? `book-article-${node.id}`}
      data-search-anchor={leftover.anchor}
      onClick={(event) => {
        event.stopPropagation();
        citations.onArticleClick(node.id, event);
      }}
    >
      [{label}]
    </button>
  );
}

function renderLink(
  node: Extract<Inline, { kind: "link" }>,
  key: number,
  state: MarkState | null,
  citations: MarkdownCitations | undefined,
  resolveHref: ResolveHref,
): ReactNode {
  const children = renderInlineNodes(node.label, state, citations, resolveHref);
  const href = resolveHref(node.href);
  const leftover = claimOverlapping(node.offset, node.offset + node.raw.length, state);
  if (!href) {
    return <span key={key} data-search-anchor={leftover.anchor} data-testid={leftover.testId}>{children}</span>;
  }
  return (
    <a
      key={key}
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      data-search-anchor={leftover.anchor}
      data-testid={leftover.testId}
    >
      {children}
    </a>
  );
}

export function renderInline(text: string): ReactNode[] {
  return renderInlineNodes(parseInline(text, 0, { escapes: false }), null, undefined, safeMarkdownHref);
}

function renderSpan(
  span: { inline: Inline[] },
  state: MarkState | null,
  citations: MarkdownCitations | undefined,
  resolveHref: ResolveHref,
): ReactNode[] {
  return renderInlineNodes(span.inline, state, citations, resolveHref);
}

function renderBlock(
  block: Block,
  key: number,
  state: MarkState | null,
  citations: MarkdownCitations | undefined,
  resolveHref: ResolveHref,
): ReactNode {
  if (block.kind === "rule") {
    return <hr key={key} />;
  }
  if (block.kind === "fence") {
    return (
      <pre key={key}>
        <code className={block.lang ? `language-${block.lang}` : undefined}>
          {block.lines.map((row, index) => (
            <Fragment key={index}>
              {index > 0 ? "\n" : null}
              {applyMarks(row.text, row.offset, state)}
            </Fragment>
          ))}
        </code>
      </pre>
    );
  }
  if (block.kind === "heading") {
    const HeadingTag = `h${block.level}` as const;
    return <HeadingTag key={key}>{renderSpan(block.span, state, citations, resolveHref)}</HeadingTag>;
  }
  if (block.kind === "table") {
    return (
      <table key={key}>
        <thead>
          <tr>
            {block.header.map((cell, index) => (
              <th key={index}>{renderSpan(cell, state, citations, resolveHref)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {block.rows.map((row, rowIndex) => (
            <tr key={rowIndex}>
              {row.map((cell, col) => (
                <td key={col}>{renderSpan(cell, state, citations, resolveHref)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    );
  }
  if (block.kind === "list") {
    const ListTag = block.ordered ? "ol" : "ul";
    return (
      <ListTag key={key}>
        {block.items.map((item, index) => (
          <li key={index}>{renderSpan(item, state, citations, resolveHref)}</li>
        ))}
      </ListTag>
    );
  }
  return (
    <p key={key}>
      {block.lines.map((row, index) => (
        <Fragment key={index}>
          {index > 0 ? " " : null}
          {renderSpan(row, state, citations, resolveHref)}
        </Fragment>
      ))}
    </p>
  );
}

export function MarkdownView({ source, className, testId, marks, citations, linkHref }: MarkdownViewProps) {
  const state: MarkState | null = marks && marks.length > 0
    ? { marks, placedAnchors: new Set(), placedTests: new Set(), key: 0 }
    : null;
  const resolveHref = linkHref ?? safeMarkdownHref;
  const blocks = parseBlocks(source, { escapes: false }).map((block, key) => (
    renderBlock(block, key, state, citations, resolveHref)
  ));

  return (
    <div className={`markdown-view ${className ?? ""}`.trim()} data-testid={testId}>
      {blocks.length > 0 ? blocks : <Fragment />}
    </div>
  );
}

/** Inline markdown with literal newlines (`**bold**`, `*italic*`, `` `code` ``). */
export function FormattedText({ source, className, testId }: MarkdownViewProps) {
  const lines = normalizeMarkdown(source).split("\n");
  return (
    <span className={`formatted-text ${className ?? ""}`.trim()} data-testid={testId}>
      {lines.map((line, index) => (
        <Fragment key={index}>
          {index > 0 ? <br /> : null}
          {renderInline(line)}
        </Fragment>
      ))}
    </span>
  );
}

function homogeneousSingleFieldObjects(
  value: unknown[],
): { field: string; values: unknown[] } | null {
  if (value.length === 0) {
    return null;
  }
  let field: string | null = null;
  const values: unknown[] = [];
  for (const item of value) {
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      return null;
    }
    const entries = Object.entries(item as Record<string, unknown>);
    if (entries.length !== 1) {
      return null;
    }
    const [key, entryValue] = entries[0];
    if (field == null) {
      field = key;
    } else if (field !== key) {
      return null;
    }
    values.push(entryValue);
  }
  return field ? { field, values } : null;
}

export function CompactObjectList({
  field,
  values,
}: {
  field: string;
  values: unknown[];
}) {
  return (
    <ul className="formatted-compact-list" data-compact-field={field}>
      {values.map((item, index) => (
        <li key={index}>
          <FormattedValue value={item} field={field} />
        </li>
      ))}
    </ul>
  );
}

function asSectionIdString(value: unknown): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const text = value.trim();
  return text && parseSourceId(text) ? text : null;
}

export function FormattedValue({ value, field }: { value: unknown; field?: string }) {
  if (value == null) {
    return <span className="formatted-empty">null</span>;
  }
  if (typeof value === "string") {
    const sectionId = field && isSectionIdField(field) ? asSectionIdString(value) : null;
    if (sectionId) {
      return (
        <span className="formatted-scalar">
          <SectionIdLink sectionId={sectionId} />
        </span>
      );
    }
    return <FormattedText source={value} className="formatted-scalar" />;
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return <span className="formatted-scalar">{String(value)}</span>;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return <span className="formatted-empty">[]</span>;
    }
    const homogeneous = homogeneousSingleFieldObjects(value);
    if (homogeneous) {
      return <CompactObjectList field={homogeneous.field} values={homogeneous.values} />;
    }
    const scalar = value.every((item) => item == null || ["string", "number", "boolean"].includes(typeof item));
    if (scalar) {
      return (
        <span className="formatted-scalar">
          {value.map((item, index) => (
            <Fragment key={index}>
              {index > 0 ? ", " : null}
              <FormattedValue value={item} field={field} />
            </Fragment>
          ))}
        </span>
      );
    }
    return (
      <ul className="formatted-list">
        {value.map((item, index) => (
          <li key={index}>
            <FormattedValue value={item} field={field} />
          </li>
        ))}
      </ul>
    );
  }
  if (typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>);
    if (entries.length === 0) {
      return <span className="formatted-empty">{"{}"}</span>;
    }
    return (
      <dl className="formatted-fields">
        {entries.map(([key, item]) => {
          const homogeneous = Array.isArray(item) ? homogeneousSingleFieldObjects(item) : null;
          return (
            <div key={key} className="formatted-field">
              <dt>{key}</dt>
              <dd>
                {homogeneous ? (
                  <CompactObjectList field={homogeneous.field} values={homogeneous.values} />
                ) : (
                  <FormattedValue value={item} field={key} />
                )}
              </dd>
            </div>
          );
        })}
      </dl>
    );
  }
  return <FormattedText source={String(value)} />;
}
