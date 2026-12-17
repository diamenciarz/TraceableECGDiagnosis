import type { WikiTarget } from "../components/wiki/wikiTabs";
import type { ReportBlock, RuleVisualization, SignalTraceNode } from "../types";
import { parseInline, type Inline } from "./markdownTokens";
import {
  formatBeats,
  parseBeatsSpec,
  parseHref,
  reportLinkToWikiTarget as reportLinkToWikiTargetFromGrammar,
  type ReportLinkNavigation as GrammarNavigation,
} from "./citationGrammar";

export {
  ALLOWED_SCHEMES,
  EMPTY_BEATS,
  compactOrdinals,
  formatBeats,
  formatCitation,
  formatHref,
  parseBeatsSpec,
  parseBeatSpec,
  parseCitation,
  parseHref,
  parseQuery,
  schemeForWikiType,
  wikiTargetForScheme,
  wikiTargetFromHref,
  wikiTargetFromRef,
  wikiTargetToReportLink,
  wikiTypeForScheme,
} from "./citationGrammar";

export type ReportLink = {
  scheme: string;
  id: string;
  href: string;
  query: Record<string, string>;
  label: string;
};

export type ReportLinkNavigation =
  | { kind: "wiki"; target: WikiTarget }
  | { kind: "signal"; link: ReportLink };

export type ReportLinkSignalFocus = {
  lead?: string;
  range: { start: number; end: number } | null;
};

export function reportLinkToWikiTarget(link: ReportLink): ReportLinkNavigation | null {
  const navigation = reportLinkToWikiTargetFromGrammar(link);
  if (!navigation) {
    return null;
  }
  if (navigation.kind === "signal") {
    return { kind: "signal", link };
  }
  return navigation as GrammarNavigation as ReportLinkNavigation;
}

function rangeFromBeatsSpec(
  spec: string | undefined,
  heartbeatIntervals: ReadonlyArray<readonly [number, number]>,
): { start: number; end: number } | null {
  if (!spec) {
    return null;
  }
  const parsed = parseBeatsSpec(spec);
  if (parsed.error || !parsed.ordinals) {
    return null;
  }
  let start = Number.POSITIVE_INFINITY;
  let end = Number.NEGATIVE_INFINITY;
  for (const ordinal of parsed.ordinals) {
    const interval = heartbeatIntervals[ordinal];
    if (!interval) {
      continue;
    }
    start = Math.min(start, interval[0]);
    end = Math.max(end, interval[1]);
  }
  if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
    return null;
  }
  return { start, end };
}

function rangeFromTimeSpec(spec: string | undefined, samplingRate: number): { start: number; end: number } | null {
  const text = String(spec || "").trim();
  if (!text || !(samplingRate > 0)) {
    return null;
  }
  let startS: number;
  let endS: number;
  if (text.includes("-")) {
    const splitAt = text.indexOf("-");
    startS = Number(text.slice(0, splitAt).trim());
    endS = Number(text.slice(splitAt + 1).trim());
    if (endS < startS) {
      const swap = startS;
      startS = endS;
      endS = swap;
    }
  } else {
    startS = Number(text);
    endS = startS;
  }
  if (!Number.isFinite(startS) || !Number.isFinite(endS)) {
    return null;
  }
  const start = startS * samplingRate;
  const end = endS * samplingRate;
  return { start, end: end === start ? end + 1 : end };
}

export function resolveReportLinkSignalFocus(
  link: ReportLink,
  heartbeatIntervals: ReadonlyArray<readonly [number, number]>,
  samplingRate: number,
): ReportLinkSignalFocus | null {
  const scheme = String(link.scheme || "").trim().toLowerCase();
  const ident = String(link.id || "").trim();
  const query = link.query || {};
  if (scheme === "ecg") {
    const lead = String(query.lead || ident || "").trim() || undefined;
    const range = rangeFromBeatsSpec(query.beats, heartbeatIntervals) ?? rangeFromTimeSpec(query.t, samplingRate);
    return { lead, range };
  }
  if (scheme === "beat") {
    const ordinal = Number(ident || query.ordinal || query.beat);
    const interval = Number.isInteger(ordinal) ? heartbeatIntervals[ordinal] : null;
    const range = interval
      ? { start: interval[0], end: interval[1] }
      : rangeFromBeatsSpec(query.beats, heartbeatIntervals);
    const lead = String(query.lead || "").trim() || undefined;
    return { lead, range };
  }
  return null;
}

export function reportSignalLinkFromBlock(block: ReportBlock): ReportLink | null {
  if (block.type === "strip" || block.type === "figure") {
    const lead = String(block.lead || "").trim();
    const beats = (block.beats ?? []).filter((value) => Number.isInteger(value));
    if (!beats.length && !lead) {
      return null;
    }
    const query: Record<string, string> = {};
    if (lead) {
      query.lead = lead;
    }
    if (beats.length) {
      query.beats = formatBeats(beats);
    }
    const href = lead
      ? `ecg:lead=${encodeURIComponent(lead)}${query.beats ? `&beats=${encodeURIComponent(query.beats)}` : ""}`
      : `ecg:beats=${encodeURIComponent(query.beats ?? "")}`;
    return { scheme: "ecg", id: "", href, query, label: "Signal" };
  }
  if (block.type === "gauge") {
    const lead = String(block.group || "").trim();
    if (!lead) {
      return null;
    }
    return {
      scheme: "ecg",
      id: "",
      href: `ecg:lead=${encodeURIComponent(lead)}`,
      query: { lead },
      label: "Signal",
    };
  }
  if (block.type === "table" || block.type === "evidence") {
    const beats = (block.beats ?? []).filter((value) => Number.isInteger(value));
    if (!beats.length) {
      return null;
    }
    const beatsSpec = formatBeats(beats);
    return {
      scheme: "ecg",
      id: "",
      href: `ecg:beats=${encodeURIComponent(beatsSpec)}`,
      query: { beats: beatsSpec },
      label: "Signal",
    };
  }
  return null;
}

export type { ReportBlock };

function collectStrings(value: unknown, out: string[]) {
  if (typeof value === "string") {
    out.push(value);
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      collectStrings(item, out);
    }
    return;
  }
  if (value && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      if (key === "type") {
        continue;
      }
      collectStrings(item, out);
    }
  }
}

function linkLabel(raw: string, href: string): string {
  const tail = href.length + 3;
  if (raw.endsWith(")") && raw.length > tail) {
    return raw.slice(1, raw.length - tail);
  }
  return raw;
}

function pushInlineLinks(nodes: Inline[], links: ReportLink[]) {
  for (const node of nodes) {
    if (node.kind === "link") {
      links.push({ ...parseHref(node.href), label: linkLabel(node.raw, node.href) });
      pushInlineLinks(node.label, links);
      continue;
    }
    if (node.kind === "strong" || node.kind === "em") {
      pushInlineLinks(node.children, links);
    }
  }
}

export function collectReportLinks(blocks: ReportBlock[]): ReportLink[] {
  const texts: string[] = [];
  collectStrings(blocks, texts);
  const links: ReportLink[] = [];
  for (const text of texts) {
    pushInlineLinks(parseInline(text), links);
  }
  return links;
}

export function collectFoldIds(blocks: ReportBlock[]): string[] {
  const ids: string[] = [];
  function walk(nodes: ReportBlock[]) {
    for (const node of nodes) {
      if (node.type !== "fold") {
        if (node.type === "choice") {
          walk(node.blocks ?? []);
        }
        continue;
      }
      if (node.id) {
        ids.push(node.id);
      }
      walk(node.blocks ?? []);
    }
  }
  walk(blocks);
  return ids;
}

export function foldDescendantIds(blocks: ReportBlock[], targetId: string): string[] {
  function find(nodes: ReportBlock[]): ReportBlock | null {
    for (const node of nodes) {
      if (node.type === "fold" && node.id === targetId) {
        return node;
      }
      const nested = node.type === "fold" || node.type === "choice" ? node.blocks : undefined;
      if (nested?.length) {
        const found = find(nested);
        if (found) {
          return found;
        }
      }
    }
    return null;
  }
  const node = find(blocks);
  if (!node || node.type !== "fold") {
    return [];
  }
  return collectFoldIds(node.blocks ?? []);
}

export function foldAncestorIds(blocks: ReportBlock[], targetId: string): string[] {
  const path: string[] = [];
  function walk(nodes: ReportBlock[], ancestors: string[]): boolean {
    for (const node of nodes) {
      if (node.type !== "fold" && node.type !== "choice") {
        continue;
      }
      if (node.id === targetId) {
        path.push(...ancestors);
        return true;
      }
      const next = node.id ? [...ancestors, node.id] : ancestors;
      if (walk(node.blocks ?? [], next)) {
        return true;
      }
    }
    return false;
  }
  walk(blocks, []);
  return path;
}

export function parseBraceHref(token: string): Omit<ReportLink, "label"> {
  const raw = String(token || "").trim();
  if (raw.includes(":")) {
    return parseHref(raw);
  }
  return { scheme: "node", id: raw, href: `node:${raw}`, query: {} };
}

export function findTraceNodeByName(
  ruleViews: RuleVisualization[] | null | undefined,
  nodeName: string,
): { ruleName: string; node: SignalTraceNode } | null {
  const needle = nodeName.trim();
  if (!needle) {
    return null;
  }
  function walk(node: SignalTraceNode): SignalTraceNode | null {
    if (node.node_name === needle) {
      return node;
    }
    for (const child of node.components ?? []) {
      const found = walk(child);
      if (found) {
        return found;
      }
    }
    return null;
  }
  for (const rule of ruleViews ?? []) {
    for (const symptom of rule.triggered_symptoms ?? []) {
      const found = walk(symptom);
      if (found) {
        return { ruleName: rule.rule_name, node: found };
      }
    }
  }
  return null;
}


