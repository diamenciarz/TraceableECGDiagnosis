import type { ReasoningReportWidget, ReasoningWikiTarget } from "../../services/api";
import type { ReportBlock } from "../../types";
import type { ReportLink } from "../../utils/reportLinks";
import { wikiTargetToReportLink } from "../../utils/citationGrammar";

const EMBED_RE = /\{\{([a-z]+)((?:\s+[a-z_]+=[^\s}]+)*)\}\}/g;
const KV_RE = /([a-z_]+)=([^\s}]+)/g;
const EVIDENCE_RE = /\[E(\d+)(?::[^\]]*)?\]/g;
const DIAG_LINK_RE = /\[\[([^\]]+)\]\]/g;
const NOT_MEASURED_SUFFIX = /\s*\(not measured\)/i;

export type InlineSegment =
  | { kind: "text"; text: string }
  | { kind: "evidence"; id: string; label: string }
  | { kind: "diagnosis"; id: string; label: string }
  | { kind: "value"; raw: string; feature?: string; lead?: string; rule?: string; text: string }
  | { kind: "embed"; raw: string; notMeasured: boolean; block: ReportBlock };

function parseAttrs(chunk: string): Record<string, string> {
  const attrs: Record<string, string> = {};
  for (const match of chunk.matchAll(KV_RE)) {
    attrs[match[1]] = match[2];
  }
  return attrs;
}

function splitList(value: string | undefined): string[] {
  return (value || "")
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

export function embedTokenToBlock(name: string, attrs: Record<string, string>): ReportBlock {
  switch (name) {
    case "figure":
      return {
        type: "figure",
        lead: attrs.lead,
        overlays: attrs.overlays,
        beats: splitList(attrs.beats).map((item) => Number(item)).filter((n) => Number.isFinite(n)),
      };
    case "quote":
      return { type: "quote", id: attrs.id, source: attrs.id };
    case "table":
      return { type: "table", features: splitList(attrs.features), beats: splitList(attrs.beats).map(Number) };
    case "evidence":
      return {
        type: "evidence",
        diagnosis: attrs.diagnosis,
        rule: attrs.rule,
        beats: splitList(attrs.beats).map(Number),
      };
    case "trend":
      return { type: "trend", feature: attrs.feature, range: attrs.range };
    case "impression":
      return { type: "impression", diagnosis: attrs.diagnosis };
    case "strip":
      return { type: "strip", lead: attrs.lead, beats: splitList(attrs.beats).map(Number) };
    case "leads":
      return {
        type: "leads",
        met: splitList(attrs.met),
        rule: attrs.rule,
        groups: [{ leads: splitList(attrs.leads) }],
      };
    case "gauge":
      return { type: "gauge", feature: attrs.feature, rule: attrs.rule, group: attrs.lead };
    case "changed":
      return { type: "changed", comment: attrs.range };
    case "confidence":
      return { type: "confidence", node: attrs.node, source: attrs.source };
    case "missing":
      return {
        type: "missing",
        entries: attrs.diagnosis ? [{ diagnosis: attrs.diagnosis, fields: [] }] : [],
      };
    default:
      return { type: "text", markdown: `{{${name}}}` };
  }
}

export function splitReasoningInline(
  text: string,
  filledWidgets?: ReasoningReportWidget[],
): InlineSegment[] {
  const source = String(text || "");
  if (!source) {
    return [];
  }
  const queued = [...(filledWidgets ?? [])];
  const pattern = new RegExp(
    `${EMBED_RE.source}|${EVIDENCE_RE.source}|${DIAG_LINK_RE.source}`,
    "g",
  );
  const segments: InlineSegment[] = [];
  let last = 0;
  for (const match of source.matchAll(pattern)) {
    const index = match.index ?? 0;
    if (index > last) {
      segments.push({ kind: "text", text: source.slice(last, index) });
    }
    const full = match[0];
    if (full.startsWith("{{")) {
      const name = match[1];
      const attrs = parseAttrs(match[2] || "");
      const tail = source.slice(index + full.length);
      if (name === "value") {
        segments.push({
          kind: "value",
          raw: full,
          feature: attrs.feature,
          lead: attrs.lead,
          rule: attrs.rule,
          text: full,
        });
        last = index + full.length;
        continue;
      }
      const filled = queued.shift();
      const suffixMeasured = NOT_MEASURED_SUFFIX.test(tail.slice(0, 20));
      const notMeasured = filled?.not_measured ?? suffixMeasured;
      segments.push({
        kind: "embed",
        raw: full,
        notMeasured,
        block: filled?.block ?? embedTokenToBlock(name, attrs),
      });
      last = index + full.length;
      if (suffixMeasured) {
        const suffix = tail.match(NOT_MEASURED_SUFFIX);
        if (suffix) {
          last += suffix[0].length;
        }
      }
      continue;
    }
    if (full.startsWith("[E")) {
      const id = `E${match[3]}`; // groups 1-2 belong to EMBED_RE
      segments.push({ kind: "evidence", id, label: full });
      last = index + full.length;
      continue;
    }
    if (full.startsWith("[[")) {
      const id = match[4];
      segments.push({ kind: "diagnosis", id, label: id });
      last = index + full.length;
      continue;
    }
    last = index + full.length;
  }
  if (last < source.length) {
    segments.push({ kind: "text", text: source.slice(last) });
  }
  return segments;
}

type FoldLike = { id?: string; open?: boolean; folds?: FoldLike[] };

function walkFolds(folds: FoldLike[] | undefined, visit: (fold: FoldLike) => void): void {
  for (const fold of folds ?? []) {
    visit(fold);
    if (fold.folds?.length) {
      walkFolds(fold.folds, visit);
    }
  }
}

export function collectSectionFoldIds(sections: Array<{ folds?: FoldLike[] }>): string[] {
  const ids: string[] = [];
  for (const section of sections) {
    walkFolds(section.folds, (fold) => {
      if (fold.id) {
        ids.push(fold.id);
      }
    });
  }
  return ids;
}

export function initialExpandedFolds(
  sections: Array<{ folds?: FoldLike[] }>,
): Set<string> {
  const open = new Set<string>();
  for (const section of sections) {
    walkFolds(section.folds, (fold) => {
      if (fold.id && fold.open) {
        open.add(fold.id);
      }
    });
  }
  return open;
}

export function wikiTargetReportLink(target: ReasoningWikiTarget, label?: string): ReportLink | null {
  const link = wikiTargetToReportLink(target, label);
  if (!link) {
    return null;
  }
  return {
    scheme: link.scheme,
    id: link.id,
    href: link.href,
    query: link.query,
    label: link.label || label || link.id,
  };
}

export function wikiTargetsFromRow(row: {
  wiki?: ReasoningWikiTarget;
  wiki_targets?: ReasoningWikiTarget[];
}): ReasoningWikiTarget[] {
  const seen = new Set<string>();
  const out: ReasoningWikiTarget[] = [];
  const push = (target: ReasoningWikiTarget | undefined) => {
    if (!target?.type || !target.id) {
      return;
    }
    const key = `${target.type}:${target.id}`;
    if (seen.has(key)) {
      return;
    }
    seen.add(key);
    out.push(target);
  };
  push(row.wiki);
  for (const target of row.wiki_targets ?? []) {
    push(target);
  }
  return out;
}

export function legacyReportMarkdownFromLog(
  log: { report?: ReportBlock[] } | null | undefined,
): string {
  if (!log?.report?.length) {
    return "";
  }
  return log.report
    .map((block) => {
      if (block && typeof block === "object" && "markdown" in block) {
        return String((block as { markdown?: string }).markdown || "");
      }
      return "";
    })
    .filter(Boolean)
    .join("\n\n");
}
