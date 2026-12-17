import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import {
  ALLOWED_SCHEMES,
  EMPTY_BEATS,
  IDENTITY_REF_SCHEMES,
  SCHEME_TO_WIKI_TYPE,
  SIGNAL_SCHEMES,
  WIKI_TYPE_TO_SCHEME,
  compactOrdinals,
  formatBeats,
  formatHref,
  parseBeatsSpec,
  parseCitation,
  parseHref,
  schemeForWikiType,
  wikiTargetFromRef,
  wikiTargetToReportLink,
  wikiTypeForScheme,
  wikiTargetFromHref,
} from "../src/utils/citationGrammar";

function findRepoRoot(start: string): string {
  let dir = start;
  for (let step = 0; step < 8; step += 1) {
    if (existsSync(path.join(dir, "pyproject.toml")) && existsSync(path.join(dir, "fixtures"))) {
      return dir;
    }
    dir = path.dirname(dir);
  }
  return path.resolve(start, "../../..");
}

const repoRoot = findRepoRoot(path.dirname(fileURLToPath(import.meta.url)));
const fixture = JSON.parse(
  readFileSync(path.join(repoRoot, "fixtures/citation_grammar.json"), "utf8"),
) as {
  allowed_schemes: string[];
  empty_beats: string;
  signal_schemes: string[];
  identity_ref_schemes: string[];
  scheme_to_wiki_type: Record<string, string>;
  wiki_type_to_scheme: Record<string, string>;
  cases: Array<{
    name: string;
    href: string;
    parsed: { scheme: string; id: string; beats: number[] | "all"; leads: string[] };
    formatted: string;
    wiki: { type: string; id: string } | null;
  }>;
};

describe("citation grammar tables", () => {
  it("match the shared fixture used by Python", () => {
    expect([...ALLOWED_SCHEMES].sort()).toEqual([...fixture.allowed_schemes].sort());
    expect(EMPTY_BEATS).toBe(fixture.empty_beats);
    expect(EMPTY_BEATS).toBe("all");
    expect([...SIGNAL_SCHEMES].sort()).toEqual([...fixture.signal_schemes].sort());
    expect([...IDENTITY_REF_SCHEMES].sort()).toEqual([...fixture.identity_ref_schemes].sort());
    expect(SCHEME_TO_WIKI_TYPE).toEqual(fixture.scheme_to_wiki_type);
    expect(WIKI_TYPE_TO_SCHEME).toEqual(fixture.wiki_type_to_scheme);
  });
});

describe("shared href cases", () => {
  it("parse, format, and map every fixture row", () => {
    for (const row of fixture.cases) {
      const parsed = parseCitation(row.href);
      expect(parsed.scheme, row.name).toBe(row.parsed.scheme);
      expect(parsed.id, row.name).toBe(row.parsed.id);
      expect(parsed.beats, row.name).toEqual(row.parsed.beats);
      expect(parsed.leads, row.name).toEqual(row.parsed.leads);
      expect(formatHref(row.href), row.name).toBe(row.formatted);
      expect(wikiTargetFromHref(row.href), row.name).toEqual(row.wiki);
    }
  });
});

describe("beat compact and expand", () => {
  it("compacts an empty list to all, not a blank string", () => {
    expect(compactOrdinals([])).toBe(EMPTY_BEATS);
    expect(formatBeats([])).toBe("all");
    expect(compactOrdinals([8, 2, 3, 4, 5, 6, 7, 2])).toBe("2-8");
    expect(compactOrdinals([0, 2])).toBe("0,2");
  });

  it("rejects an empty explicit list and a decimal token", () => {
    expect(parseBeatsSpec("").error).toMatch(/empty/i);
    expect(parseBeatsSpec("2.0").error).toMatch(/ordinal/i);
    const reversed = parseBeatsSpec("8-2");
    expect(reversed.error).toBeNull();
    expect([...reversed.ordinals ?? []].sort((left, right) => left - right)).toEqual([2, 3, 4, 5, 6, 7, 8]);
  });
});

describe("wiki type map", () => {
  it("maps report schemes onto wiki page types and back", () => {
    expect(wikiTypeForScheme("node")).toBe("diagnosis");
    expect(wikiTypeForScheme("quote")).toBe("document");
    expect(wikiTypeForScheme("ecg")).toBeNull();
    expect(wikiTypeForScheme("beat")).toBeNull();
    expect(schemeForWikiType("diagnosis")).toBe("node");
    expect(schemeForWikiType("document")).toBe("quote");
    expect(schemeForWikiType("source")).toBe("source");
  });

  it("normalizes a report scheme stored as a wiki ref type", () => {
    expect(wikiTargetFromRef({ type: "node", id: "STEMI" })).toEqual({ type: "diagnosis", id: "STEMI" });
    expect(wikiTargetFromRef({ type: "quote", id: "note" })).toEqual({ type: "document", id: "note" });
    expect(wikiTargetFromRef({ type: "diagnosis", id: "STEMI" })).toEqual({ type: "diagnosis", id: "STEMI" });
    expect(wikiTargetFromRef({ type: "node", id: "STEMI", label: "anterior STEMI" })).toEqual({
      type: "diagnosis",
      id: "STEMI",
      label: "anterior STEMI",
    });
  });

  it("builds a report link from a wiki page type", () => {
    expect(wikiTargetToReportLink({ type: "diagnosis", id: "STEMI" })?.href).toBe("node:STEMI");
    expect(wikiTargetToReportLink({ type: "document", id: "note" })?.scheme).toBe("quote");
    expect(wikiTargetToReportLink({ type: "source", id: "Book/V1/1" })?.scheme).toBe("source");
  });
});

describe("parseHref", () => {
  it("parses a feature query and an ecg empty-id href", () => {
    const feature = parseHref("feature:ST_deviation_J_point_lead_V3?beats=2-8");
    expect(feature.scheme).toBe("feature");
    expect(feature.id).toBe("ST_deviation_J_point_lead_V3");
    expect(feature.query).toEqual({ beats: "2-8" });
    const ecg = parseHref("ecg:lead=V3&beats=2-8");
    expect(ecg.scheme).toBe("ecg");
    expect(ecg.id).toBe("");
    expect(ecg.query.lead).toBe("V3");
  });
});
