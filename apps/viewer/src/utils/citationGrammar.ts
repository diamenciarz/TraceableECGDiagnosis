import citationGrammarJson from "@shared-fixtures/citation_grammar.json";

export type CitationBeats = number[] | "all";

export type Citation = {
  scheme: string;
  id: string;
  beats: CitationBeats;
  leads: string[];
};

export type CitationWikiTarget = {
  type: string;
  id: string;
  label?: string;
  block?: string;
};

export type ReportLinkLike = {
  scheme: string;
  id: string;
  href: string;
  query: Record<string, string>;
  label?: string;
};

export type ReportLinkNavigation =
  | { kind: "wiki"; target: CitationWikiTarget }
  | { kind: "signal"; link: ReportLinkLike };

type CitationGrammarFixture = {
  allowed_schemes: string[];
  empty_beats: string;
  signal_schemes: string[];
  identity_ref_schemes: string[];
  scheme_to_wiki_type: Record<string, string>;
  wiki_type_to_scheme: Record<string, string>;
};

const fixture = citationGrammarJson as CitationGrammarFixture;

export const ALLOWED_SCHEMES = new Set(fixture.allowed_schemes);
export const EMPTY_BEATS: "all" = fixture.empty_beats as "all";
export const SIGNAL_SCHEMES = new Set(fixture.signal_schemes);
export const IDENTITY_REF_SCHEMES = new Set(fixture.identity_ref_schemes);
export const SCHEME_TO_WIKI_TYPE: Readonly<Record<string, string>> = fixture.scheme_to_wiki_type;
export const WIKI_TYPE_TO_SCHEME: Readonly<Record<string, string>> = fixture.wiki_type_to_scheme;

const INT_TOKEN = /^[+-]?\d+$/;

function unquote(value: string): string {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

export function parseQuery(raw: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const part of String(raw || "").split("&")) {
    if (!part) {
      continue;
    }
    const eq = part.indexOf("=");
    const key = eq >= 0 ? part.slice(0, eq) : part;
    const value = eq >= 0 ? part.slice(eq + 1) : "";
    out[unquote(key)] = unquote(value);
  }
  return out;
}

export function parseHref(href: string): Omit<ReportLinkLike, "label"> {
  const raw = String(href || "").trim();
  if (!raw.includes(":")) {
    return { scheme: "", id: raw, href: raw, query: {} };
  }
  const colon = raw.indexOf(":");
  const scheme = raw.slice(0, colon).trim();
  const rest = raw.slice(colon + 1);
  let ident = rest;
  let query: Record<string, string> = {};
  if (scheme === "ecg" && rest.includes("=") && !rest.includes("?")) {
    ident = "";
    query = parseQuery(rest);
  } else if (rest.includes("?")) {
    const q = rest.indexOf("?");
    ident = rest.slice(0, q);
    query = parseQuery(rest.slice(q + 1));
  }
  return { scheme, id: ident, href: raw, query };
}

export function parseBeatsSpec(spec: string): { ordinals: Set<number> | null; error: string | null } {
  let text = String(spec || "").trim();
  if (text.startsWith("[") && text.endsWith("]")) {
    text = text.slice(1, -1).trim();
  }
  if (!text) {
    return { ordinals: null, error: "Empty beats specification" };
  }
  const ordinals = new Set<number>();
  for (const chunk of text.split(",")) {
    const part = chunk.trim();
    if (!part) {
      continue;
    }
    if (part.includes("-")) {
      const bits = part.split("-").map((bit) => bit.trim()).filter((bit) => bit !== "");
      if (bits.length !== 2 || !INT_TOKEN.test(bits[0]) || !INT_TOKEN.test(bits[1])) {
        return { ordinals: null, error: `Invalid beats range '${part}'` };
      }
      let start = Number(bits[0]);
      let end = Number(bits[1]);
      if (end < start) {
        const swap = start;
        start = end;
        end = swap;
      }
      for (let value = start; value <= end; value += 1) {
        ordinals.add(value);
      }
      continue;
    }
    if (!INT_TOKEN.test(part)) {
      return { ordinals: null, error: `Invalid beat ordinal '${part}'` };
    }
    ordinals.add(Number(part));
  }
  return { ordinals, error: null };
}

export function compactOrdinals(ordinals: Iterable<number>): string {
  const nums = [...new Set([...ordinals].filter((item) => Number.isInteger(item)))].sort((left, right) => left - right);
  if (!nums.length) {
    return EMPTY_BEATS;
  }
  const parts: string[] = [];
  let start = nums[0];
  let previous = nums[0];
  for (let index = 1; index <= nums.length; index += 1) {
    const value = nums[index];
    if (value === previous + 1) {
      previous = value;
      continue;
    }
    parts.push(start === previous ? String(start) : `${start}-${previous}`);
    start = value;
    previous = value;
  }
  return parts.join(",");
}

export function formatBeats(ordinals: number[]): string {
  return compactOrdinals(ordinals);
}

export function parseBeatSpec(spec: string | null | undefined): { token: string | null; error: string | null } {
  if (spec == null) {
    return { token: EMPTY_BEATS, error: null };
  }
  const text = String(spec).trim();
  if (!text || text.toLowerCase() === EMPTY_BEATS) {
    return { token: EMPTY_BEATS, error: null };
  }
  const parsed = parseBeatsSpec(text);
  if (parsed.error || !parsed.ordinals) {
    return { token: null, error: parsed.error || "invalid beat range" };
  }
  return { token: compactOrdinals(parsed.ordinals), error: null };
}

function beatsFromQuery(query: Record<string, string>): CitationBeats {
  if (!Object.prototype.hasOwnProperty.call(query, "beats")) {
    return EMPTY_BEATS;
  }
  const parsed = parseBeatSpec(query.beats);
  if (parsed.error || parsed.token == null || parsed.token === EMPTY_BEATS) {
    return EMPTY_BEATS;
  }
  const ordinals = parseBeatsSpec(parsed.token);
  if (ordinals.error || !ordinals.ordinals) {
    return EMPTY_BEATS;
  }
  return [...ordinals.ordinals].sort((left, right) => left - right);
}

function leadsFromQuery(query: Record<string, string>): string[] {
  const lead = String(query.lead || "").trim();
  return lead ? [lead] : [];
}

export function parseCitation(href: string): Citation {
  const parsed = parseHref(href);
  return {
    scheme: parsed.scheme,
    id: parsed.id,
    beats: beatsFromQuery(parsed.query),
    leads: leadsFromQuery(parsed.query),
  };
}

function queryPairs(
  scheme: string,
  beatsToken: string | null,
  leads: string[],
  extra: Record<string, string>,
): Array<[string, string]> {
  const pairs: Array<[string, string]> = [];
  if (scheme === "ecg") {
    if (leads.length) {
      pairs.push(["lead", leads[0]]);
    }
    if (beatsToken) {
      pairs.push(["beats", beatsToken]);
    }
  } else {
    if (beatsToken) {
      pairs.push(["beats", beatsToken]);
    }
    if (leads.length) {
      pairs.push(["lead", leads[0]]);
    }
  }
  for (const key of Object.keys(extra).sort()) {
    if (key === "beats" || key === "lead") {
      continue;
    }
    const value = String(extra[key] || "").trim();
    if (value) {
      pairs.push([key, value]);
    }
  }
  return pairs;
}

export function formatCitation(
  scheme: string,
  ident: string,
  beats: CitationBeats = EMPTY_BEATS,
  leads: Iterable<string> = [],
  query: Record<string, string> = {},
): string {
  const kind = String(scheme || "").trim();
  const name = String(ident || "");
  const leadList = [...leads].map((item) => String(item || "").trim()).filter(Boolean);
  const extras = { ...query };
  if (!leadList.length) {
    leadList.push(...leadsFromQuery(extras));
  }
  let beatToken: string | null = null;
  if (Array.isArray(beats)) {
    const compacted = compactOrdinals(beats);
    beatToken = compacted === EMPTY_BEATS ? null : compacted;
  } else {
    const parsed = parseBeatSpec(beats);
    beatToken = parsed.error || parsed.token == null || parsed.token === EMPTY_BEATS ? null : parsed.token;
  }
  const pairs = queryPairs(kind, beatToken, leadList, extras);
  if (kind === "ecg") {
    const encoded = pairs.map(([key, value]) => `${key}=${value}`).join("&");
    return encoded ? `ecg:${encoded}` : "ecg:";
  }
  if (!pairs.length) {
    return `${kind}:${name}`;
  }
  return `${kind}:${name}?${pairs.map(([key, value]) => `${key}=${value}`).join("&")}`;
}

export function formatHref(href: string): string {
  const parsed = parseHref(href);
  const citation = parseCitation(href);
  return formatCitation(citation.scheme, citation.id, citation.beats, citation.leads, parsed.query);
}

export function wikiTypeForScheme(scheme: string): string | null {
  const key = String(scheme || "").trim().toLowerCase();
  if (SIGNAL_SCHEMES.has(key)) {
    return null;
  }
  return SCHEME_TO_WIKI_TYPE[key] ?? null;
}

export function schemeForWikiType(wikiType: string): string | null {
  const key = String(wikiType || "").trim().toLowerCase();
  return WIKI_TYPE_TO_SCHEME[key] ?? null;
}

export function wikiTargetForScheme(
  scheme: string,
  ident: string,
  label?: string,
  block?: string,
): CitationWikiTarget | null {
  const wikiType = wikiTypeForScheme(scheme);
  const id = String(ident || "").trim();
  if (!wikiType || !id) {
    return null;
  }
  const text = String(label || "").trim() || id;
  const blockId = String(block || "").trim();
  return blockId
    ? { type: wikiType, id, label: text, block: blockId }
    : { type: wikiType, id, label: text };
}

export function reportLinkToWikiTarget(link: ReportLinkLike): ReportLinkNavigation | null {
  const scheme = String(link.scheme || "").trim().toLowerCase();
  const ident = String(link.id || "").trim();
  const query = link.query || {};
  const label = String(link.label || ident || "").trim();
  const tabLabel = String(query.block || "").trim() ? ident : label;
  if (SIGNAL_SCHEMES.has(scheme)) {
    return { kind: "signal", link };
  }
  const target = wikiTargetForScheme(scheme, ident || String(query.id || "").trim(), tabLabel || ident, query.block);
  if (!target) {
    return null;
  }
  return { kind: "wiki", target };
}

export function wikiTargetToReportLink(
  target: { type?: string; id?: string },
  label?: string,
): ReportLinkLike | null {
  const id = String(target.id || "").trim();
  if (!id) {
    return null;
  }
  const scheme = schemeForWikiType(String(target.type || ""));
  if (!scheme) {
    return null;
  }
  return {
    scheme,
    id,
    href: `${scheme}:${id}`,
    query: {},
    label: label || id,
  };
}

export function wikiTargetFromHref(href: string): CitationWikiTarget | null {
  const parsed = parseHref(href);
  const target = wikiTargetForScheme(parsed.scheme, parsed.id);
  if (!target) {
    return null;
  }
  return { type: target.type, id: target.id };
}

export function wikiTargetFromRef(target: { type: string; id: string; label?: string }): CitationWikiTarget {
  const rawType = String(target.type || "").trim();
  const id = String(target.id || "").trim();
  const mapped = wikiTypeForScheme(rawType);
  const out: CitationWikiTarget = { type: mapped || rawType, id };
  if (target.label) {
    out.label = target.label;
  }
  return out;
}
