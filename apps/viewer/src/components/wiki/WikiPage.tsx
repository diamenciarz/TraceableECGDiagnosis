import { useEffect, useMemo, useState, type ReactNode } from "react";

import {
  fetchWikiPage,
  type WikiBlock,
  type WikiChangeItem,
  type WikiFactItem,
  type WikiLinkItem,
  type WikiPagePayload,
} from "../../services/api";
import type { TrendPoint } from "../../types";
import { NodeAttributeList, renderAttributeValue } from "../details/NodeAttributeList";
import { formatFeatureLeadStats, humanizeRuleStatus } from "../../utils/displayFormat";
import { SubtypeLinks } from "../details/SubtypeLinks";
import { AiText } from "../kit/AiText";
import { PatientContextDocuments } from "../patient/PatientContextDocuments";
import { patientEvidenceDocumentsFromUnknown } from "../patient/patientEvidence";
import { FeatureTrend } from "../report/FeatureTrend";
import { wikiTargetFromRef as wikiTargetFromCitation } from "../../utils/citationGrammar";
import type { WikiTarget } from "./wikiTabs";

type WikiPageProps = {
  pageType: string;
  nodeId: string;
  graphPath?: string;
  runPath?: string;
  sessionId?: string;
  page?: WikiPagePayload | null;
  wikiTarget?: WikiTarget | null;
  showAiMarker?: boolean;
  highlightMetrics?: readonly string[];
  onOpenTarget?: (target: WikiTarget) => void;
};

function isFactItems(items: WikiBlock["items"]): items is WikiFactItem[] {
  return Array.isArray(items) && items.every((item) => item != null && "key" in item);
}

function isLinkItems(items: WikiBlock["items"]): items is WikiLinkItem[] {
  return Array.isArray(items) && items.every((item) => item != null && "id" in item && "type" in item);
}

function isChangeItems(items: WikiBlock["items"]): items is WikiChangeItem[] {
  return Array.isArray(items) && items.every((item) => item != null && "id" in item && "kind" in item && "target" in item);
}

const CHANGE_KIND_ORDER = ["fiducial", "feature", "rule", "qualifier"] as const;
const CHANGE_KIND_LABEL: Record<(typeof CHANGE_KIND_ORDER)[number], string> = {
  fiducial: "Fiducial",
  feature: "Feature",
  rule: "Rule",
  qualifier: "Qualifier",
};

const NOTHING_CHANGED_YET = "Nothing has been changed yet.";

export function scrollWikiBlockIntoPanel(host: HTMLElement): void {
  const scroller = host.closest(".wiki-dock-panel-shell") as HTMLElement | null
    ?? host.closest(".wiki-page")?.parentElement as HTMLElement | null;
  if (!scroller) {
    return;
  }
  const hostTop = host.getBoundingClientRect().top;
  const scrollerTop = scroller.getBoundingClientRect().top;
  scroller.scrollTop += hostTop - scrollerTop;
}

export function WikiPage({
  pageType,
  nodeId,
  graphPath = "",
  runPath = "",
  sessionId = "",
  page: pageProp,
  wikiTarget,
  showAiMarker = false,
  highlightMetrics,
  onOpenTarget,
}: WikiPageProps) {
  const [fetched, setFetched] = useState<WikiPagePayload | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "error">(pageProp ? "ready" : "idle");

  useEffect(() => {
    if (pageProp) {
      setFetched(null);
      setStatus("ready");
      return;
    }
    if (!graphPath) {
      setFetched(null);
      setStatus("idle");
      return;
    }
    let cancelled = false;
    setStatus("loading");
    const session = sessionId.trim();
    void fetchWikiPage(pageType, nodeId, {
      graph: graphPath,
      run: runPath || undefined,
      audience: showAiMarker ? "clinician" : "developer",
      ...(session ? { session } : {}),
    })
      .then((payload) => {
        if (cancelled) {
          return;
        }
        setFetched(payload);
        setStatus("ready");
      })
      .catch(() => {
        if (cancelled) {
          return;
        }
        setFetched(null);
        setStatus("error");
      });
    return () => {
      cancelled = true;
    };
  }, [pageProp, pageType, nodeId, graphPath, runPath, sessionId, showAiMarker]);

  const page = pageProp ?? fetched;
  const blocks = page?.blocks ?? [];
  const highlightedEntryIds = wikiTarget?.entryIds ?? [];
  const highlightKey = highlightedEntryIds.join("\0");

  useEffect(() => {
    const blockId = wikiTarget?.block?.trim();
    if (!blockId) {
      return;
    }
    const host = document.querySelector(`[data-testid="wiki-page"][data-page-id="${nodeId}"] [data-block-id="${blockId}"]`);
    if (host instanceof HTMLElement) {
      scrollWikiBlockIntoPanel(host);
    }
  }, [blocks, nodeId, wikiTarget?.block]);

  useEffect(() => {
    const firstId = highlightedEntryIds[0]?.trim();
    if (!firstId) {
      return;
    }
    const host = document.querySelector(
      `[data-testid="wiki-page"][data-page-id="${nodeId}"] [data-entry-id="${firstId}"]`,
    );
    if (host instanceof HTMLElement) {
      scrollWikiBlockIntoPanel(host);
    }
  }, [blocks, highlightedEntryIds, highlightKey, nodeId]);

  return (
    <article className="wiki-page" data-testid="wiki-page" data-page-type={pageType} data-page-id={nodeId}>
      {page ? <h2 className="wiki-page-title">{page.title || page.id}</h2> : null}
      {status === "loading" ? <p className="kb-builder-progress-note">Loading wiki page…</p> : null}
      {status === "error" ? (
        <p className="kb-builder-progress-note">Wiki page not found for {pageType}:{nodeId}.</p>
      ) : null}
      {status === "idle" && !page ? (
        <p className="kb-builder-progress-note">Wiki page for {pageType}:{nodeId}.</p>
      ) : null}
      {blocks.map((block, index) => (
        <WikiBlockView
          key={`${block.kind}:${block.id}:${index}`}
          block={block}
          extraHighlights={wikiTarget?.highlights}
          showAiMarker={showAiMarker}
          highlightMetrics={highlightMetrics}
          highlightedEntryIds={highlightedEntryIds}
          onOpenTarget={onOpenTarget}
        />
      ))}
    </article>
  );
}

function WikiBlockView({
  block,
  extraHighlights,
  showAiMarker,
  highlightMetrics,
  highlightedEntryIds,
  onOpenTarget,
}: {
  block: WikiBlock;
  extraHighlights?: WikiTarget["highlights"];
  showAiMarker?: boolean;
  highlightMetrics?: readonly string[];
  highlightedEntryIds?: readonly string[];
  onOpenTarget?: (target: WikiTarget) => void;
}) {
  const metric = stringField(block, "metric");
  const highlighted = Boolean(metric && highlightMetrics?.includes(metric));
  const className = [
    "wiki-block",
    `wiki-block-${block.kind}`,
    highlighted ? "is-candidate-linked" : "",
  ].filter(Boolean).join(" ");
  return (
    <section
      className={className}
      data-block-id={block.id}
      data-metric={metric || undefined}
      data-highlighted={highlighted ? "true" : undefined}
      data-testid={`wiki-block-${block.kind}`}
    >
      <WikiBlockBody
        block={block}
        extraHighlights={extraHighlights}
        showAiMarker={showAiMarker}
        highlightedEntryIds={highlightedEntryIds}
        onOpenTarget={onOpenTarget}
      />
    </section>
  );
}

function formatWikiValueBody(value: unknown, unit?: unknown): string {
  if (value != null && typeof value === "object" && !Array.isArray(value)) {
    const row = value as Record<string, unknown>;
    if ("min" in row || "mean" in row || "median" in row || "max" in row) {
      const text = formatFeatureLeadStats({
        min: typeof row.min === "number" ? row.min : undefined,
        max: typeof row.max === "number" ? row.max : undefined,
        mean: typeof row.mean === "number" ? row.mean : undefined,
        median: typeof row.median === "number" ? row.median : undefined,
        n: typeof row.n === "number" ? row.n : undefined,
        unit: String(row.unit ?? unit ?? ""),
        lead: typeof row.lead === "string" ? row.lead : undefined,
      });
      if (text) {
        return text;
      }
    }
  }
  return renderAttributeValue(value);
}

function WikiBlockBody({
  block,
  extraHighlights,
  showAiMarker,
  highlightedEntryIds,
  onOpenTarget,
}: {
  block: WikiBlock;
  extraHighlights?: WikiTarget["highlights"];
  showAiMarker?: boolean;
  highlightedEntryIds?: readonly string[];
  onOpenTarget?: (target: WikiTarget) => void;
}) {
  if (block.kind === "facts" && isFactItems(block.items)) {
    return <NodeAttributeList attributes={block.items.map((item) => [item.key, item.value])} />;
  }
  if (block.kind === "links" && isLinkItems(block.items)) {
    return <WikiLinksBlock block={block} items={block.items} onOpenTarget={onOpenTarget} />;
  }
  if (block.kind === "value") {
    const formatted = formatWikiValueBody(block.value, block.unit);
    return (
      <div className="wiki-value">
        <span className="wiki-value-label">{block.id}</span>
        <span className="wiki-value-body">{formatted}</span>
        {block.unit && !formatted.includes(String(block.unit)) ? (
          <span className="wiki-value-unit">{String(block.unit)}</span>
        ) : null}
      </div>
    );
  }
  if (block.kind === "rule_result") {
    return (
      <dl className="wiki-rule-result">
        {block.formula != null ? (
          <div className="kv-row">
            <dt>formula</dt>
            <dd>{String(block.formula)}</dd>
          </div>
        ) : null}
        {block.status != null ? (
          <div className="kv-row">
            <dt>status</dt>
            <dd>{humanizeRuleStatus(String(block.status)) || String(block.status)}</dd>
          </div>
        ) : null}
        {block.scope != null ? (
          <div className="kv-row">
            <dt>scope</dt>
            <dd>{String(block.scope)}</dd>
          </div>
        ) : null}
        {block.output_runs != null ? (
          <div className="kv-row">
            <dt>output</dt>
            <dd>{String(block.output_runs)}</dd>
          </div>
        ) : null}
      </dl>
    );
  }
  if (block.kind === "document_span") {
    const merged = mergeHighlights(block.highlights, extraHighlights);
    return (
      <div className="wiki-document-span">
        <pre className="wiki-document-text">{renderHighlightedText(String(block.text || ""), merged)}</pre>
      </div>
    );
  }
  if (block.kind === "widget") {
    return (
      <div className="wiki-widget" data-widget={String(block.widget || "")} data-testid={`wiki-widget-${String(block.widget || "unknown")}`}>
        {String(block.widget || "widget")}
      </div>
    );
  }
  if (block.kind === "table") {
    return <WikiTableBlock block={block} />;
  }
  if (block.kind === "trend") {
    return (
      <FeatureTrend
        block={{
          type: "trend",
          feature: stringField(block, "metric") || stringField(block, "feature"),
          range: stringField(block, "range"),
          unit: stringField(block, "unit") || undefined,
          points: trendPointsFromBlock(block),
          events: trendEventsFromBlock(block),
        }}
      />
    );
  }
  if (block.kind === "med_timeline") {
    return <WikiMedTimelineBlock block={block} />;
  }
  if (block.kind === "quotes") {
    return <WikiQuotesBlock block={block} />;
  }
  if (block.kind === "patient_evidence") {
    return (
      <PatientContextDocuments
        documents={patientEvidenceDocumentsFromUnknown(block.documents)}
        extraHighlights={extraHighlights}
      />
    );
  }
  if (block.kind === "changes") {
    const items = isChangeItems(block.items) ? block.items : [];
    return (
      <WikiChangesBlock
        items={items}
        highlightedEntryIds={highlightedEntryIds}
        onOpenTarget={onOpenTarget}
      />
    );
  }
  if (block.kind === "text") {
    return <p className="wiki-text">{String(block.text || "")}</p>;
  }
  if (block.kind === "generated_text") {
    if (block.withheld) {
      return (
        <p className="wiki-generated-withheld" data-testid="wiki-generated-withheld">
          {String(block.note || "Generated text withheld.")}
        </p>
      );
    }
    const body = (
      <>
        <p className="wiki-text">{String(block.text || "")}</p>
        {Array.isArray(block.check_errors) && block.check_errors.length ? (
          <ul className="wiki-generated-errors" data-testid="wiki-generated-errors">
            {block.check_errors.map((item) => (
              <li key={String(item)}>{String(item)}</li>
            ))}
          </ul>
        ) : null}
      </>
    );
    if (showAiMarker && !(block.check_errors && block.check_errors.length)) {
      return <AiText marked>{body}</AiText>;
    }
    return body;
  }
  return null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function stringField(row: Record<string, unknown>, key: string): string {
  const value = row[key];
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  return "";
}

function recordList(value: unknown): Record<string, unknown>[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.filter(isRecord);
}

function trendPointsFromBlock(block: WikiBlock): TrendPoint[] {
  const points: TrendPoint[] = [];
  for (const item of recordList(block.points)) {
    const value = item.value;
    if (typeof value !== "number" || !Number.isFinite(value)) {
      continue;
    }
    const ordinal = typeof item.ordinal === "number" ? item.ordinal : points.length;
    const point: TrendPoint = { ordinal, value };
    if (typeof item.window === "number" || item.window === null) {
      point.window = item.window;
    }
    if (typeof item.at === "string") {
      point.at = item.at;
    }
    points.push(point);
  }
  return points;
}

function trendEventsFromBlock(block: WikiBlock): Array<{ at?: string; label?: string }> {
  const events: Array<{ at?: string; label?: string }> = [];
  for (const item of recordList(block.events)) {
    events.push({
      at: typeof item.at === "string" ? item.at : undefined,
      label: typeof item.label === "string" ? item.label : undefined,
    });
  }
  return events;
}

function WikiTableBlock({ block }: { block: WikiBlock }) {
  const columns = Array.isArray(block.columns)
    ? block.columns.filter((item): item is string => typeof item === "string")
    : ["date", "value", "unit"];
  const rows = recordList(block.rows);
  return (
    <table className="wiki-context-table" data-testid="wiki-context-table">
      <thead>
        <tr>
          {columns.map((column) => (
            <th key={column}>{column}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row, index) => (
          <tr key={stringField(row, "record_id") || String(index)}>
            {columns.map((column) => (
              <td key={column}>{stringField(row, column)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function WikiMedTimelineBlock({ block }: { block: WikiBlock }) {
  const items = recordList(block.items);
  return (
    <div className="wiki-med-timeline" data-testid="wiki-med-timeline">
      {items.map((item, index) => {
        const drug = stringField(item, "drug");
        const dose = stringField(item, "dose");
        const start = stringField(item, "start");
        const stop = stringField(item, "stop");
        return (
          <div key={stringField(item, "record_id") || `${drug}-${index}`} className="wiki-med-row">
            <span className="wiki-med-drug">{drug}</span>
            {dose ? <span className="wiki-med-dose">{dose}</span> : null}
            <span className="wiki-med-dates">
              {start}
              {stop ? ` – ${stop}` : ""}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function WikiQuotesBlock({ block }: { block: WikiBlock }) {
  const items = recordList(block.items);
  return (
    <ul className="wiki-context-quotes" data-testid="wiki-context-quotes">
      {items.map((item, index) => (
        <li key={stringField(item, "record_id") || String(index)} className="wiki-quote">
          <blockquote>{stringField(item, "quote")}</blockquote>
        </li>
      ))}
    </ul>
  );
}

type TextHighlight = { start: number; end: number };

function normalizeHighlights(
  raw: WikiBlock["highlights"] | WikiLinkItem["highlights"] | WikiTarget["highlights"],
): TextHighlight[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const out: TextHighlight[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") {
      continue;
    }
    const start = item.start;
    const end = item.end;
    if (typeof start !== "number" || typeof end !== "number" || end <= start) {
      continue;
    }
    out.push({ start, end });
  }
  return out;
}

function mergeHighlights(
  blockHighlights: WikiBlock["highlights"],
  extra?: WikiTarget["highlights"],
): TextHighlight[] {
  const merged = [...normalizeHighlights(blockHighlights), ...normalizeHighlights(extra)];
  merged.sort((left, right) => left.start - right.start);
  return merged;
}

function renderHighlightedText(text: string, highlights: TextHighlight[]) {
  if (!highlights.length) {
    return text;
  }
  const parts: ReactNode[] = [];
  let cursor = 0;
  highlights.forEach((span, index) => {
    const start = Math.max(0, Math.min(text.length, span.start));
    const end = Math.max(start, Math.min(text.length, span.end));
    if (start > cursor) {
      parts.push(text.slice(cursor, start));
    }
    if (end > start) {
      parts.push(
        <mark key={`hl-${index}`} className="wiki-document-highlight" data-testid="wiki-document-highlight">
          {text.slice(start, end)}
        </mark>,
      );
    }
    cursor = Math.max(cursor, end);
  });
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
}

function formatChangeValue(value: unknown): string {
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (value === null || value === undefined) {
    return "none";
  }
  if (typeof value === "object") {
    return "{...}";
  }
  return String(value);
}

function changeKindLabel(kind: string): string {
  if (kind === "fiducial" || kind === "feature" || kind === "rule" || kind === "qualifier") {
    return CHANGE_KIND_LABEL[kind];
  }
  return kind || "Change";
}

function wikiTargetFromRef(
  target: { type: string; id: string; label?: string },
): WikiTarget {
  return wikiTargetFromCitation(target);
}

function WikiChangesBlock({
  items,
  highlightedEntryIds,
  onOpenTarget,
}: {
  items: WikiChangeItem[];
  highlightedEntryIds?: readonly string[];
  onOpenTarget?: (target: WikiTarget) => void;
}) {
  const [kindFilter, setKindFilter] = useState<string>("all");
  const highlighted = useMemo(() => new Set(highlightedEntryIds ?? []), [highlightedEntryIds]);
  const grouped = useMemo(() => {
    const buckets = new Map<string, WikiChangeItem[]>();
    for (const item of items) {
      const kind = String(item.kind || "change");
      const bucket = buckets.get(kind);
      if (bucket) {
        bucket.push(item);
      } else {
        buckets.set(kind, [item]);
      }
    }
    const known = CHANGE_KIND_ORDER.filter((kind) => buckets.has(kind));
    const extra = [...buckets.keys()].filter((kind) => !CHANGE_KIND_ORDER.includes(kind as (typeof CHANGE_KIND_ORDER)[number]));
    return [...known, ...extra].map((kind) => ({ kind, items: buckets.get(kind) ?? [] }));
  }, [items]);
  const visible = kindFilter === "all" ? grouped : grouped.filter((group) => group.kind === kindFilter);

  if (items.length === 0) {
    return (
      <p className="wiki-changes-empty" data-testid="wiki-change-empty">
        {NOTHING_CHANGED_YET}
      </p>
    );
  }

  return (
    <div className="wiki-changes" data-testid="wiki-changes">
      <div className="wiki-changes-filter" data-testid="wiki-change-kind-filter" role="group" aria-label="Filter by kind">
        <button
          type="button"
          className={`wiki-changes-filter-btn${kindFilter === "all" ? " is-active" : ""}`}
          aria-pressed={kindFilter === "all"}
          data-testid="wiki-change-kind-filter-all"
          onClick={() => setKindFilter("all")}
        >
          All
        </button>
        {grouped.map((group) => (
          <button
            key={group.kind}
            type="button"
            className={`wiki-changes-filter-btn${kindFilter === group.kind ? " is-active" : ""}`}
            aria-pressed={kindFilter === group.kind}
            data-testid={`wiki-change-kind-filter-${group.kind}`}
            onClick={() => setKindFilter(group.kind)}
          >
            {changeKindLabel(group.kind)}
          </button>
        ))}
      </div>
      {visible.map((group) => (
        <section key={group.kind} className="wiki-changes-group" data-testid={`wiki-changes-group-${group.kind}`}>
          <h3 className="wiki-changes-group-title">{changeKindLabel(group.kind)}</h3>
          <ul className="wiki-changes-list">
            {group.items.map((item) => {
              const isHighlighted = highlighted.has(item.id);
              const wiki = item.wiki;
              const signal = item.signal;
              return (
                <li
                  key={item.id}
                  className={`wiki-change-row${isHighlighted ? " is-highlighted" : ""}`}
                  data-entry-id={item.id}
                  data-highlighted={isHighlighted ? "true" : undefined}
                  data-testid={`wiki-change-row-${item.id}`}
                >
                  <span className="wiki-change-kind">{changeKindLabel(String(item.kind))}</span>
                  {wiki ? (
                    <button
                      type="button"
                      className="wiki-change-target"
                      data-testid={`wiki-change-target-${item.id}`}
                      onClick={() => onOpenTarget?.(wikiTargetFromRef(wiki))}
                    >
                      {item.target || wiki.id}
                    </button>
                  ) : (
                    <span className="wiki-change-target">{item.target}</span>
                  )}
                  <span className="wiki-change-values">
                    {formatChangeValue(item.old)} → {formatChangeValue(item.new)}
                  </span>
                  {item.reason ? <span className="wiki-change-reason">{item.reason}</span> : null}
                  {(item.affected ?? []).length ? (
                    <span className="wiki-change-affected">
                      {(item.affected ?? []).map((node) => {
                        const match = (item.wiki_targets ?? []).find((target) => target.id === node);
                        if (!match) {
                          return (
                            <span key={node} className="wiki-change-affected-item">
                              {node}
                            </span>
                          );
                        }
                        return (
                          <button
                            key={node}
                            type="button"
                            className="wiki-change-affected-item"
                            onClick={() => onOpenTarget?.(wikiTargetFromRef(match))}
                          >
                            {node}
                          </button>
                        );
                      })}
                    </span>
                  ) : null}
                  {signal ? (
                    <button
                      type="button"
                      className="wiki-change-signal"
                      data-testid={`wiki-change-signal-${item.id}`}
                      onClick={() => {
                        const target: WikiTarget = {
                          type: signal.type || "signal",
                          id: signal.id || "signal",
                          label: "Signal",
                        };
                        if (signal.lead) {
                          target.lead = signal.lead;
                        }
                        if (typeof signal.beat === "number") {
                          target.beat = signal.beat;
                        }
                        if (signal.beats !== undefined) {
                          target.beats = signal.beats;
                        }
                        onOpenTarget?.(target);
                      }}
                    >
                      Signal
                    </button>
                  ) : null}
                </li>
              );
            })}
          </ul>
        </section>
      ))}
    </div>
  );
}

function WikiLinksBlock({
  block,
  items,
  onOpenTarget,
}: {
  block: WikiBlock;
  items: WikiLinkItem[];
  onOpenTarget?: (target: WikiTarget) => void;
}) {
  if (block.relation === "subtype_of") {
    const parents = items.filter((item) => item.direction === "parent");
    const children = items.filter((item) => item.direction === "child");
    return (
      <SubtypeLinks
        parents={parents}
        children={children}
        onOpen={(id) => {
          const match = items.find((item) => item.id === id);
          onOpenTarget?.({ type: match?.type || "diagnosis", id, label: match?.label });
        }}
      />
    );
  }
  return (
    <div className="wiki-links">
      {block.relation ? <h4>{block.relation.replace(/_/g, " ")}</h4> : null}
      <div className="subtype-link-row">
        {items.map((item) => (
          <button
            key={`${item.type}:${item.id}`}
            type="button"
            className="node-history-target-button"
            onClick={() =>
              onOpenTarget?.({
                type: item.type,
                id: item.id,
                label: item.label,
                highlights: normalizeHighlights(item.highlights),
              })
            }
          >
            <span className="node-history-target-name">{item.label || item.id}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
