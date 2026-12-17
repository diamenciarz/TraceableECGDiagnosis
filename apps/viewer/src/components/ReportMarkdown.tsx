import { Fragment, useEffect, useState, type MouseEvent, type ReactNode } from "react";

import type {
  GraphResponse,
  ReportBlock,
  RuleVisualization,
  SignalDataPayload,
  SignalLeadOverlay,
  SignalPlotFollowSettings,
  SignalTraceNode,
  SourcePayload,
} from "../types";
import { DEFAULT_SIGNAL_PLOT_FOLLOW } from "../types";
import { collectNodeQuoteExcerpts } from "../utils/quoteExcerpts";
import { reportLinkTooltip } from "../utils/reportLinkTooltip";
import { parseBlocks, safeMarkdownHref, type Block, type Inline } from "../utils/markdownTokens";
import { applyFoldToggle } from "../hooks/useFoldState";
import {
  ALLOWED_SCHEMES,
  collectFoldIds,
  findTraceNodeByName,
  foldAncestorIds,
  foldDescendantIds,
  formatBeats,
  parseBraceHref,
  parseHref,
  type ReportLink,
} from "../utils/reportLinks";
import { FoldAllButtons } from "./FoldAllButtons";
import { FoldTriangle } from "./FoldTriangle";
import { AnnotatedStrip } from "./report/AnnotatedStrip";
import { ChangedSinceLastRun } from "./report/ChangedSinceLastRun";
import { ConfidenceLabel } from "./report/ConfidenceLabel";
import { ContiguousLeadMap } from "./report/ContiguousLeadMap";
import { EvidenceCard } from "./report/EvidenceCard";
import { FeatureTrend } from "./report/FeatureTrend";
import { ImpressionBanner } from "./report/ImpressionBanner";
import { MissingPatientInfo, type MissingPatientApplyResult } from "./report/MissingPatientInfo";
import { ThresholdGauge } from "./report/ThresholdGauge";
import { ReportBeatPlot } from "./signal/ReportBeatPlot";

const NO_OVERLAYS: SignalLeadOverlay[] = [];

export type { ReportLink };

type ReportMarkdownProps = {
  blocks: ReportBlock[];
  className?: string;
  testId?: string;
  onReportLink?: (link: ReportLink) => void;
  expanded?: Set<string>;
  onToggleFold?: (id: string, options?: { recursive?: boolean; descendants?: string[] }) => void;
  showFoldAll?: boolean;
  expandFoldId?: string | null;
  expandRequestToken?: number;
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
  onFoldRef?: (id: string, node: HTMLElement | null) => void;
  graphPath?: string | null;
  patientId?: string | null;
  signalId?: string | null;
  delineationStrategy?: string;
  windowEndSample?: number;
  onMissingInfoApplied?: (result: MissingPatientApplyResult) => void;
};

function formatStubValue(value: unknown): string {
  if (typeof value === "boolean") {
    return value ? "True" : "False";
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? (Number.isInteger(value) ? String(value) : value.toFixed(2)) : String(value);
  }
  if (value == null) {
    return "";
  }
  return String(value);
}

function ReportLinkAnchor({
  link,
  tooltip,
  onClick,
}: {
  link: ReportLink;
  tooltip: string | null;
  onClick: (event: MouseEvent<HTMLAnchorElement>, link: ReportLink) => void;
}) {
  const [hover, setHover] = useState(false);
  const [pos, setPos] = useState({ left: 0, top: 0 });
  return (
    <span className="report-link-wrap">
      <a
        className="motivation-link"
        href={link.href}
        data-scheme={link.scheme}
        data-id={link.id}
        onClick={(event) => onClick(event, link)}
        onAuxClick={ALLOWED_SCHEMES.has(link.scheme.toLowerCase()) ? (event) => event.preventDefault() : undefined}
        onMouseEnter={(event) => {
          if (!tooltip) {
            return;
          }
          const rect = event.currentTarget.getBoundingClientRect();
          setPos({ left: rect.left, top: rect.bottom + 6 });
          setHover(true);
        }}
        onMouseLeave={() => setHover(false)}
      >
        {link.label}
      </a>
      {hover && tooltip ? (
        <span
          className="report-link-tooltip"
          data-testid={`report-link-tooltip-${link.scheme}-${link.id}`}
          style={{ left: pos.left, top: pos.top }}
        >
          {tooltip}
        </span>
      ) : null}
    </span>
  );
}

function valuesForBeats(node: SignalTraceNode, beats: number[] | null): unknown[] {
  const raw = node.value;
  if (!Array.isArray(raw)) {
    return raw == null ? [] : [raw];
  }
  if (!beats || beats.length === 0) {
    return raw;
  }
  return beats.map((ordinal) => raw[ordinal]).filter((item) => item !== undefined);
}

export function ReportMarkdown({
  blocks,
  className,
  testId = "report-markdown",
  onReportLink,
  expanded,
  onToggleFold,
  showFoldAll,
  expandFoldId = null,
  expandRequestToken = 0,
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
  onFoldRef,
  graphPath = null,
  patientId = null,
  signalId = null,
  delineationStrategy,
  windowEndSample,
  onMissingInfoApplied,
}: ReportMarkdownProps) {
  const reportBlocks = blocks ?? [];
  const [internalExpanded, setInternalExpanded] = useState<Set<string>>(() => new Set());
  const [choiceSelection, setChoiceSelection] = useState<Record<string, string>>({});

  useEffect(() => {
    if (!expandFoldId) {
      return;
    }
    const ancestors = foldAncestorIds(reportBlocks, expandFoldId);
    const ids = [...ancestors, expandFoldId];
    if (onToggleFold) {
      return;
    }
    setInternalExpanded((current) => {
      const next = new Set(current);
      for (const id of ids) {
        next.add(id);
      }
      return next;
    });
  }, [expandFoldId, expandRequestToken, onToggleFold, reportBlocks]);

  const openFolds = expanded ?? internalExpanded;

  function toggleFold(id: string, recursive = false) {
    const descendants = recursive ? foldDescendantIds(reportBlocks, id) : [];
    if (onToggleFold) {
      onToggleFold(id, { recursive, descendants });
      return;
    }
    setInternalExpanded((current) => applyFoldToggle(current, id, { recursive, descendants }));
  }

  const foldIds = collectFoldIds(reportBlocks);
  const canShowFoldAll = showFoldAll ?? (onToggleFold == null && foldIds.length > 0);

  function handleLinkClick(event: MouseEvent<HTMLAnchorElement>, link: ReportLink) {
    event.preventDefault();
    event.stopPropagation();
    onReportLink?.(link);
  }

  function renderInlines(nodes: Inline[], keyPrefix: string): ReactNode[] {
    return nodes.map((node, index) => renderOneInline(node, `${keyPrefix}-${index}`));
  }

  function linkLabel(node: Extract<Inline, { kind: "link" }>): string {
    const tail = node.href.length + 3;
    if (node.raw.endsWith(")") && node.raw.length > tail) {
      return node.raw.slice(1, node.raw.length - tail);
    }
    return node.raw;
  }

  function renderOneInline(node: Inline, key: string): ReactNode {
    if (node.kind === "text") {
      return <Fragment key={key}>{node.text}</Fragment>;
    }
    if (node.kind === "strong") {
      return <strong key={key}>{renderInlines(node.children, key)}</strong>;
    }
    if (node.kind === "em") {
      return <em key={key}>{renderInlines(node.children, key)}</em>;
    }
    if (node.kind === "code") {
      return <code key={key}>{node.text}</code>;
    }
    if (node.kind === "link") {
      const href = safeMarkdownHref(node.href, { grammar: true });
      const label = renderInlines(node.label, `${key}-l`);
      if (!href) {
        return <span key={key}>{label}</span>;
      }
      const link: ReportLink = { ...parseHref(href), label: linkLabel(node) };
      return (
        <ReportLinkAnchor
          key={key}
          link={link}
          tooltip={reportLinkTooltip(graph, link)}
          onClick={handleLinkClick}
        />
      );
    }
    if (node.kind === "brace") {
      const parsed = parseBraceHref(node.body);
      const href = safeMarkdownHref(parsed.href, { grammar: true });
      if (!href) {
        return <span key={key}>{node.raw}</span>;
      }
      const link: ReportLink = { ...parsed, href, label: node.body };
      return (
        <ReportLinkAnchor
          key={key}
          link={link}
          tooltip={reportLinkTooltip(graph, link)}
          onClick={handleLinkClick}
        />
      );
    }
    return <Fragment key={key}>{node.raw}</Fragment>;
  }

  function renderSpan(span: { inline: Inline[] }, key: string): ReactNode[] {
    return renderInlines(span.inline, key);
  }

  function renderMarkdownBlock(block: Block, key: string): ReactNode {
    if (block.kind === "rule") {
      return <hr key={key} />;
    }
    if (block.kind === "fence") {
      return (
        <pre key={key}>
          <code className={block.lang ? `language-${block.lang}` : undefined}>
            {block.lines.map((line) => line.text).join("\n")}
          </code>
        </pre>
      );
    }
    if (block.kind === "heading") {
      const HeadingTag = `h${block.level}` as const;
      return <HeadingTag key={key}>{renderSpan(block.span, key)}</HeadingTag>;
    }
    if (block.kind === "table") {
      return (
        <table key={key}>
          <thead>
            <tr>
              {block.header.map((cell, col) => (
                <th key={col}>{renderSpan(cell, `${key}-th-${col}`)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {block.rows.map((row, rowIndex) => (
              <tr key={rowIndex}>
                {row.map((cell, col) => (
                  <td key={col}>{renderSpan(cell, `${key}-td-${rowIndex}-${col}`)}</td>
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
          {block.items.map((item, itemIndex) => (
            <li key={itemIndex}>{renderSpan(item, `${key}-${itemIndex}`)}</li>
          ))}
        </ListTag>
      );
    }
    return (
      <p key={key}>
        {block.lines.map((line, lineIndex) => (
          <Fragment key={lineIndex}>
            {lineIndex > 0 ? " " : null}
            {renderSpan(line, `${key}-l${lineIndex}`)}
          </Fragment>
        ))}
      </p>
    );
  }

  function renderMarkdown(text: string, keyBase: string): ReactNode[] {
    return parseBlocks(text).map((block, index) => renderMarkdownBlock(block, `${keyBase}-${index}`));
  }

  function renderFigure(block: Extract<ReportBlock, { type: "figure" }>, key: string): ReactNode {
    const lead = block.lead || "";
    const beats = block.beats ?? [];
    const overlays = block.overlays || "";
    const beatLabel = beats.some((item) => Number.isInteger(item)) ? formatBeats(beats) : "";
    const caption = [
      lead ? `lead ${lead}` : null,
      beatLabel ? `beats ${beatLabel}` : null,
      overlays ? `overlays ${overlays}` : null,
    ].filter(Boolean).join(" · ");
    return (
      <figure key={key} className="report-figure" data-testid="report-figure">
        <figcaption className="report-figure-caption">
          Figure{caption ? ` · ${caption}` : ""}
        </figcaption>
        <ReportBeatPlot
          lead={lead}
          beats={beats}
          signal={signal}
          heartbeatIntervals={heartbeatIntervals}
          follow={plotFollow}
          hideGroundTruth={hideGroundTruth}
          windowStartSample={windowStartSample}
          interactionHoverOverlays={interactionHoverOverlays}
          interactionPinnedOverlays={interactionPinnedOverlays}
          indexGuideOverlays={indexGuideOverlays}
        />
      </figure>
    );
  }

  function renderQuote(block: Extract<ReportBlock, { type: "quote" }>, key: string): ReactNode {
    const sourceId = (block.source || block.id || "").trim();
    const nodeId = (block.node || "").trim();
    const excerpts = collectNodeQuoteExcerpts(graph, sourceId, nodeId || undefined);
    return (
      <aside key={key} className="report-quote" data-testid="report-quote">
        <p className="report-quote-source">{sourceId || "Source excerpt"}</p>
        {excerpts.length ? (
          excerpts.map((row, index) => (
            <blockquote key={`${row.node}-${index}`} className="report-quote-body">
              {row.sentence}
            </blockquote>
          ))
        ) : (
          <p className="report-figure-values">No pack excerpt for this source.</p>
        )}
        {sourceId ? (
          <button
            type="button"
            className="open-sources-button"
            onClick={() => onOpenSource?.(sourceId)}
          >
            Open in Source
          </button>
        ) : null}
      </aside>
    );
  }

  function renderTable(block: Extract<ReportBlock, { type: "table" }>, key: string): ReactNode {
    const features = (block.features ?? []).map((item) => item.trim()).filter(Boolean);
    const beats = block.beats ?? [];
    const beatLabel = beats.some((item) => Number.isInteger(item)) ? formatBeats(beats) : "";
    const caption = [
      features.length ? `features ${features.join(", ")}` : null,
      beatLabel ? `beats ${beatLabel}` : null,
    ].filter(Boolean).join(" · ");
    const rows = features.map((name) => {
      const found = findTraceNodeByName(ruleViews, name)?.node ?? null;
      return {
        name,
        values: found ? valuesForBeats(found, beats.length ? beats : null) : [],
      };
    });
    const hasValues = rows.some((row) => row.values.length > 0);
    return (
      <div key={key} className="report-table-block" data-testid="report-table">
        <p className="report-table-caption">Table{caption ? ` · ${caption}` : ""}</p>
        {hasValues ? (
          <table>
            <thead>
              <tr>
                <th>Feature</th>
                {(beats.length ? beats : rows[0]?.values.map((_, index) => index) ?? []).map((beat) => (
                  <th key={beat}>{beats.length ? beat : beat}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.name}>
                  <td>{row.name}</td>
                  {row.values.map((value, index) => (
                    <td key={index}>{formatStubValue(value)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p>{features.length ? features.join(", ") : "Table stub"}{beatLabel ? ` · beats ${beatLabel}` : ""}</p>
        )}
      </div>
    );
  }

  function renderBlocks(blocks: ReportBlock[], keyBase: string): ReactNode[] {
    return blocks.map((block, index) => {
      const key = `${keyBase}-${index}`;
      if (block.type === "text") {
        const nodes = renderMarkdown(block.markdown || "", key);
        return nodes.length ? <Fragment key={key}>{nodes}</Fragment> : null;
      }
      if (block.type === "figure") {
        return renderFigure(block, key);
      }
      if (block.type === "quote") {
        return renderQuote(block, key);
      }
      if (block.type === "table") {
        return renderTable(block, key);
      }
      if (block.type === "evidence") {
        return (
          <EvidenceCard
            key={key}
            block={block}
            ruleViews={ruleViews}
            graph={graph}
            sources={sources}
            signal={signal}
            onReportLink={onReportLink}
            onOpenSource={onOpenSource}
          />
        );
      }
      if (block.type === "trend") {
        return <FeatureTrend key={key} block={block} ruleViews={ruleViews} onReportLink={onReportLink} />;
      }
      if (block.type === "impression") {
        return <ImpressionBanner key={key} block={block} onReportLink={onReportLink} />;
      }
      if (block.type === "strip") {
        return (
          <AnnotatedStrip
            key={key}
            block={block}
            ruleViews={ruleViews}
            signal={signal}
            heartbeatIntervals={heartbeatIntervals}
            plotFollow={plotFollow}
            hideGroundTruth={hideGroundTruth}
            interactionHoverOverlays={interactionHoverOverlays}
            interactionPinnedOverlays={interactionPinnedOverlays}
            indexGuideOverlays={indexGuideOverlays}
            windowStartSample={windowStartSample}
            onReportLink={onReportLink}
          />
        );
      }
      if (block.type === "leads") {
        return <ContiguousLeadMap key={key} block={block} />;
      }
      if (block.type === "gauge") {
        return (
          <ThresholdGauge
            key={key}
            block={block}
            ruleViews={ruleViews}
            signal={signal}
            onReportLink={onReportLink}
          />
        );
      }
      if (block.type === "changed") {
        return <ChangedSinceLastRun key={key} block={block} onReportLink={onReportLink} />;
      }
      if (block.type === "confidence") {
        return (
          <ConfidenceLabel key={key} block={block} graph={graph} onOpenSource={onOpenSource} />
        );
      }
      if (block.type === "missing") {
        return (
          <MissingPatientInfo
            key={key}
            entries={block.entries ?? []}
            graphPath={graphPath}
            patientId={patientId}
            signalId={signalId}
            delineationStrategy={delineationStrategy}
            windowStartSample={windowStartSample}
            windowEndSample={windowEndSample}
            onApplied={onMissingInfoApplied}
          />
        );
      }
      if (block.type === "choice") {
        const children = block.blocks ?? [];
        const choiceId = block.id || key;
        const foldChildren = children.filter((child): child is Extract<ReportBlock, { type: "fold" }> => child.type === "fold");
        const selectedId = choiceSelection[choiceId] || foldChildren[0]?.id || "";
        const selected = foldChildren.find((child) => child.id === selectedId) ?? foldChildren[0];
        return (
          <div key={key} className="report-choice" data-testid={`report-choice-${choiceId}`}>
            <div className="report-choice-header">
              <span>{block.title || "Choice"}</span>
              {foldChildren.length > 0 ? (
                <select
                  aria-label={block.title || "Choice"}
                  value={selected?.id ?? ""}
                  onChange={(event) => {
                    setChoiceSelection((current) => ({ ...current, [choiceId]: event.target.value }));
                  }}
                >
                  {foldChildren.map((child) => (
                    <option key={child.id} value={child.id}>
                      {child.title || child.id}
                    </option>
                  ))}
                </select>
              ) : null}
            </div>
            {children.filter((child) => child.type !== "fold").map((child, childIndex) => (
              <Fragment key={`${key}-other-${childIndex}`}>
                {renderBlocks([child], `${key}-other-${childIndex}`)}
              </Fragment>
            ))}
            {selected ? (
              <div className="book-tree-content" data-testid={`report-choice-selected-${selected.id}`}>
                {renderBlocks(selected.blocks ?? [], `${key}-sel`)}
              </div>
            ) : null}
          </div>
        );
      }
      const foldId = block.id || key;
      const open = openFolds.has(foldId);
      return (
        <article
          key={key}
          className="book-tree-node"
          data-report-fold-id={foldId}
          data-testid={`report-fold-${foldId}`}
          ref={(node) => onFoldRef?.(foldId, node)}
        >
          <div className="book-tree-header-row">
            <button
              type="button"
              className="book-tree-toggle interactive"
              title="Shift+click to fold or unfold all nested children"
              onClick={(event) => toggleFold(foldId, event.shiftKey)}
              aria-expanded={open}
              aria-label={open ? `Collapse ${block.title || foldId}` : `Expand ${block.title || foldId}`}
            >
              <FoldTriangle expanded={open} />
            </button>
            <button type="button" className="book-section-title" onClick={(event) => toggleFold(foldId, event.shiftKey)}>
              <span className="book-section-title-main">
                <span>{block.title || foldId}</span>
              </span>
            </button>
          </div>
          {open ? (
            <div className="book-tree-content">
              {renderBlocks(block.blocks ?? [], `${key}-c`)}
            </div>
          ) : null}
        </article>
      );
    });
  }

  return (
    <div className={`markdown-view report-markdown ${className ?? ""}`.trim()} data-testid={testId}>
      {canShowFoldAll ? (
        <FoldAllButtons
          onFoldAll={() => setInternalExpanded(new Set())}
          onUnfoldAll={() => setInternalExpanded(new Set(foldIds))}
          foldTestId="report-markdown-fold-all"
          unfoldTestId="report-markdown-unfold-all"
        />
      ) : null}
      {renderBlocks(reportBlocks, "root")}
    </div>
  );
}
