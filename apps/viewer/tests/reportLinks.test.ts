import { describe, expect, it } from "vitest";

import type { ReportBlock } from "../src/types";
import { ALLOWED_SCHEMES } from "../src/utils/reportLinks";
import {
  collectFoldIds,
  collectReportLinks,
  foldAncestorIds,
  foldDescendantIds,
  formatBeats,
  parseBeatsSpec,
  parseHref,
  reportLinkToWikiTarget,
  reportSignalLinkFromBlock,
  resolveReportLinkSignalFocus,
  type ReportLink,
} from "../src/utils/reportLinks";

describe("reportLinkToWikiTarget", () => {
  const link = (scheme: string, id: string, query: Record<string, string> = {}): ReportLink => ({
    scheme,
    id,
    href: `${scheme}:${id}`,
    query,
    label: id || scheme,
  });

  it("maps every allowed scheme", () => {
    const node = reportLinkToWikiTarget(link("node", "STEMI"));
    expect(node).toEqual({ kind: "wiki", target: { type: "diagnosis", id: "STEMI", label: "STEMI" } });

    const evidence = reportLinkToWikiTarget({
      ...link("node", "STEMI", { block: "STEMI" }),
      label: "Evidence",
    });
    expect(evidence).toEqual({
      kind: "wiki",
      target: { type: "diagnosis", id: "STEMI", label: "STEMI", block: "STEMI" },
    });

    const evidencePlain = reportLinkToWikiTarget(link("node", "STEMI", { block: "STEMI" }));
    expect(evidencePlain).toEqual({
      kind: "wiki",
      target: { type: "diagnosis", id: "STEMI", label: "STEMI", block: "STEMI" },
    });

    const rule = reportLinkToWikiTarget(link("rule", "stemi_rule"));
    expect(rule).toEqual({ kind: "wiki", target: { type: "rule", id: "stemi_rule", label: "stemi_rule" } });

    const feature = reportLinkToWikiTarget(link("feature", "qrs_duration"));
    expect(feature).toEqual({ kind: "wiki", target: { type: "feature", id: "qrs_duration", label: "qrs_duration" } });

    const ecg = reportLinkToWikiTarget(link("ecg", "", { lead: "V3", beats: "2-3" }));
    expect(ecg).toEqual({ kind: "signal", link: ecg?.kind === "signal" ? ecg.link : null });

    const source = reportLinkToWikiTarget(link("source", "Book/V2/8"));
    expect(source).toEqual({ kind: "wiki", target: { type: "source", id: "Book/V2/8", label: "Book/V2/8" } });

    const quote = reportLinkToWikiTarget(link("quote", "referral_note"));
    expect(quote).toEqual({ kind: "wiki", target: { type: "document", id: "referral_note", label: "referral_note" } });

    const patient = reportLinkToWikiTarget(link("patient", "age"));
    expect(patient).toEqual({ kind: "wiki", target: { type: "patient", id: "age", label: "age" } });

    const beat = reportLinkToWikiTarget(link("beat", "2"));
    expect(beat).toEqual({ kind: "signal", link: beat?.kind === "signal" ? beat.link : null });

    for (const scheme of ALLOWED_SCHEMES) {
      const mapped = reportLinkToWikiTarget(link(scheme, "demo"));
      expect(mapped).not.toBeNull();
    }
  });

  it("drops unknown schemes and empty ids", () => {
    expect(reportLinkToWikiTarget(link("widget", "x"))).toBeNull();
    expect(reportLinkToWikiTarget(link("node", ""))).toBeNull();
    expect(reportLinkToWikiTarget(link("quote", ""))).toBeNull();
  });

  it("keeps doc outside the grammar schemes a report href may use", () => {
    expect(ALLOWED_SCHEMES.has("doc")).toBe(false);
    expect(ALLOWED_SCHEMES.has("node")).toBe(true);
    expect(ALLOWED_SCHEMES.has("rule")).toBe(true);
  });
});

describe("resolveReportLinkSignalFocus", () => {
  const intervals: Array<[number, number]> = [[10, 20], [30, 40], [50, 60]];

  it("derives beat intervals and ecg lead focus", () => {
    expect(
      resolveReportLinkSignalFocus(
        { scheme: "beat", id: "1", href: "beat:1", query: {}, label: "1" },
        intervals,
        500,
      ),
    ).toEqual({ range: { start: 30, end: 40 } });

    expect(
      resolveReportLinkSignalFocus(
        { scheme: "ecg", id: "", href: "ecg:lead=V1&beats=0,2", query: { lead: "V1", beats: "0,2" }, label: "V1" },
        intervals,
        500,
      ),
    ).toEqual({ lead: "V1", range: { start: 10, end: 60 } });
  });
});

describe("reportSignalLinkFromBlock", () => {
  it("builds ecg links from strip and gauge widgets", () => {
    const strip: ReportBlock = { type: "strip", lead: "V1", beats: [0, 1] };
    expect(reportSignalLinkFromBlock(strip)).toMatchObject({
      scheme: "ecg",
      query: { lead: "V1", beats: "0-1" },
    });

    const gauge: ReportBlock = { type: "gauge", feature: "qrs_duration", group: "V2" };
    expect(reportSignalLinkFromBlock(gauge)).toMatchObject({
      scheme: "ecg",
      query: { lead: "V2" },
    });

    expect(reportSignalLinkFromBlock({ type: "impression", diagnosis: "STEMI" })).toBeNull();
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
    expect(ecg.query.beats).toBe("2-8");
  });
});

describe("parseBeatsSpec", () => {
  it("parses ranges and lists", () => {
    const parsed = parseBeatsSpec("2-8,0");
    expect(parsed.error).toBeNull();
    expect([...parsed.ordinals ?? []].sort((left, right) => left - right)).toEqual([0, 2, 3, 4, 5, 6, 7, 8]);
  });

  it("parses bracket lists", () => {
    const parsed = parseBeatsSpec("[2,4,5]");
    expect(parsed.error).toBeNull();
    expect([...parsed.ordinals ?? []].sort((left, right) => left - right)).toEqual([2, 4, 5]);
  });

  it("rejects an empty spec", () => {
    expect(parseBeatsSpec("").error).toMatch(/empty/i);
  });

  it("swaps a reversed range and rejects a broken range or non-integer", () => {
    const reversed = parseBeatsSpec("8-2");
    expect(reversed.error).toBeNull();
    expect([...reversed.ordinals ?? []].sort((left, right) => left - right)).toEqual([2, 3, 4, 5, 6, 7, 8]);
    expect(parseBeatsSpec("1-2-3").error).toMatch(/range/i);
    expect(parseBeatsSpec("1.5").error).toMatch(/ordinal/i);
  });
});

describe("formatBeats", () => {
  it("compacts a contiguous list and keeps a gap", () => {
    expect(formatBeats([8, 2, 3, 4, 5, 6, 7])).toBe("2-8");
    expect(formatBeats([0, 2])).toBe("0,2");
    expect(formatBeats([])).toBe("all");
    expect(formatBeats([1.5, Number.NaN])).toBe("all");
  });
});

const NESTED: ReportBlock[] = [
  {
    type: "fold",
    title: "outer",
    id: "dx:STEMI",
    blocks: [
      { type: "text", markdown: "See [anterior STEMI](node:STEMI)." },
      {
        type: "fold",
        title: "inner",
        id: "dx:inner",
        blocks: [
          { type: "quote", source: "Book/V2/8", node: "STEMI" },
          { type: "text", markdown: "Inner [V3](feature:ST_deviation_J_point_lead_V3?beats=2-8)." },
        ],
      },
    ],
  },
];

describe("report block links", () => {
  it("names fold ancestors from the block tree", () => {
    expect(foldAncestorIds(NESTED, "dx:inner")).toEqual(["dx:STEMI"]);
    expect(foldAncestorIds(NESTED, "dx:STEMI")).toEqual([]);
    expect(foldAncestorIds(NESTED, "missing")).toEqual([]);
  });

  it("collects fold ids and descendants", () => {
    expect(collectFoldIds(NESTED)).toEqual(["dx:STEMI", "dx:inner"]);
    expect(foldDescendantIds(NESTED, "dx:STEMI")).toEqual(["dx:inner"]);
    expect(foldDescendantIds(NESTED, "dx:inner")).toEqual([]);
  });

  it("collects markdown links from text blocks at any depth", () => {
    const links = collectReportLinks(NESTED);
    expect(links.map((link) => link.href)).toEqual([
      "node:STEMI",
      "feature:ST_deviation_J_point_lead_V3?beats=2-8",
    ]);
    expect(links[1]).toMatchObject({
      scheme: "feature",
      id: "ST_deviation_J_point_lead_V3",
      query: { beats: "2-8" },
      label: "V3",
    });
  });

  it("collects a link whose href contains one pair of parentheses", () => {
    const links = collectReportLinks([
      { type: "text", markdown: "See [age](rule:a(b))." },
    ]);
    expect(links).toEqual([
      expect.objectContaining({
        scheme: "rule",
        id: "a(b)",
        href: "rule:a(b)",
        label: "age",
      }),
    ]);
  });
});
