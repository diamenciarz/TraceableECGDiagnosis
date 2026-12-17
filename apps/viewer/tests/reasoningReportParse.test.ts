import { describe, expect, it } from "vitest";

import {
  collectSectionFoldIds,
  embedTokenToBlock,
  initialExpandedFolds,
  legacyReportMarkdownFromLog,
  splitReasoningInline,
  wikiTargetReportLink,
  wikiTargetsFromRow,
} from "../src/components/reasoning/reasoningReportParse";

describe("wikiTargetReportLink", () => {
  it("maps wiki page types onto report schemes and drops unknown types", () => {
    expect(wikiTargetReportLink({ type: "diagnosis", id: "STEMI" }, "STEMI label")).toEqual({
      scheme: "node",
      id: "STEMI",
      href: "node:STEMI",
      query: {},
      label: "STEMI label",
    });
    expect(wikiTargetReportLink({ type: "rule", id: "wide_qrs" })).toEqual({
      scheme: "rule",
      id: "wide_qrs",
      href: "rule:wide_qrs",
      query: {},
      label: "wide_qrs",
    });
    expect(wikiTargetReportLink({ type: "feature", id: "qrs" })?.scheme).toBe("feature");
    expect(wikiTargetReportLink({ type: "patient", id: "age" })?.scheme).toBe("patient");
    expect(wikiTargetReportLink({ type: "beat", id: "2" })?.scheme).toBe("beat");
    expect(wikiTargetReportLink({ type: "source", id: "Book/V1/1" })).toEqual({
      scheme: "source",
      id: "Book/V1/1",
      href: "source:Book/V1/1",
      query: {},
      label: "Book/V1/1",
    });
    expect(wikiTargetReportLink({ type: "document", id: "note" })?.scheme).toBe("quote");
    expect(wikiTargetReportLink({ type: "diagnosis", id: "  " })).toBeNull();
    expect(wikiTargetReportLink({ type: "Diagnosis", id: "STEMI" })?.scheme).toBe("node");
  });
});

describe("wikiTargetsFromRow", () => {
  it("dedupes wiki plus wiki_targets by type:id", () => {
    const targets = wikiTargetsFromRow({
      wiki: { type: "rule", id: "wide_qrs" },
      wiki_targets: [
        { type: "rule", id: "wide_qrs" },
        { type: "feature", id: "qrs" },
        { type: "", id: "skip" },
      ],
    });
    expect(targets).toEqual([
      { type: "rule", id: "wide_qrs" },
      { type: "feature", id: "qrs" },
    ]);
    expect(
      wikiTargetsFromRow({
        wiki_targets: [{ type: "patient", id: "age" }],
      }),
    ).toEqual([{ type: "patient", id: "age" }]);
  });
});

describe("embedTokenToBlock", () => {
  it("maps each closed embed name onto the report block shape from attrs", () => {
    expect(embedTokenToBlock("figure", { lead: "II", beats: "2,4", overlays: "qrs_duration" })).toEqual({
      type: "figure",
      lead: "II",
      overlays: "qrs_duration",
      beats: [2, 4],
    });
    expect(embedTokenToBlock("quote", { id: "Book/V1/1" })).toEqual({
      type: "quote",
      id: "Book/V1/1",
      source: "Book/V1/1",
    });
    expect(embedTokenToBlock("table", { features: "qrs_duration,pr_interval", beats: "0,1" })).toEqual({
      type: "table",
      features: ["qrs_duration", "pr_interval"],
      beats: [0, 1],
    });
    expect(embedTokenToBlock("evidence", { diagnosis: "STEMI", rule: "st_elevation", beats: "2,3" })).toEqual({
      type: "evidence",
      diagnosis: "STEMI",
      rule: "st_elevation",
      beats: [2, 3],
    });
    expect(embedTokenToBlock("trend", { feature: "qt_interval", range: "all" })).toEqual({
      type: "trend",
      feature: "qt_interval",
      range: "all",
    });
    expect(embedTokenToBlock("impression", { diagnosis: "STEMI" })).toEqual({
      type: "impression",
      diagnosis: "STEMI",
    });
    expect(embedTokenToBlock("strip", { lead: "V1", beats: "0,1,2" })).toEqual({
      type: "strip",
      lead: "V1",
      beats: [0, 1, 2],
    });
    expect(embedTokenToBlock("leads", { leads: "V1,V2", met: "V1", rule: "wide_qrs" })).toEqual({
      type: "leads",
      met: ["V1"],
      rule: "wide_qrs",
      groups: [{ leads: ["V1", "V2"] }],
    });
    expect(embedTokenToBlock("gauge", { feature: "qrs_duration", lead: "V1" })).toEqual({
      type: "gauge",
      feature: "qrs_duration",
      rule: undefined,
      group: "V1",
    });
    expect(embedTokenToBlock("changed", { range: "all" })).toEqual({
      type: "changed",
      comment: "all",
    });
    expect(embedTokenToBlock("confidence", { node: "STEMI", source: "guideline" })).toEqual({
      type: "confidence",
      node: "STEMI",
      source: "guideline",
    });
    expect(embedTokenToBlock("missing", { diagnosis: "Long_QT" })).toEqual({
      type: "missing",
      entries: [{ diagnosis: "Long_QT", fields: [] }],
    });
    expect(embedTokenToBlock("missing", {})).toEqual({
      type: "missing",
      entries: [],
    });
    expect(embedTokenToBlock("unknown_widget", {})).toEqual({
      type: "text",
      markdown: "{{unknown_widget}}",
    });
  });
});

describe("splitReasoningInline", () => {
  it("returns no segments for empty markdown", () => {
    expect(splitReasoningInline("")).toEqual([]);
    expect(splitReasoningInline("   ")).toEqual([{ kind: "text", text: "   " }]);
  });

  it("splits evidence refs, diagnosis links, value embeds, and filled widgets", () => {
    const segments = splitReasoningInline("See [[STEMI]] and [E2: preview]. QRS {{value feature=qrs lead=V1}}.");
    expect(segments).toEqual([
      { kind: "text", text: "See " },
      { kind: "diagnosis", id: "STEMI", label: "STEMI" },
      { kind: "text", text: " and " },
      { kind: "evidence", id: "E2", label: "[E2: preview]" },
      { kind: "text", text: ". QRS " },
      {
        kind: "value",
        raw: "{{value feature=qrs lead=V1}}",
        feature: "qrs",
        lead: "V1",
        rule: undefined,
        text: "{{value feature=qrs lead=V1}}",
      },
      { kind: "text", text: "." },
    ]);
  });

  it("builds embed segments from attrs when widgets are absent and skips (not measured) tail", () => {
    const segments = splitReasoningInline("QT {{gauge feature=qt_interval lead=V2}} (not measured)");
    expect(segments).toHaveLength(2);
    expect(segments[0]).toEqual({ kind: "text", text: "QT " });
    expect(segments[1]).toMatchObject({
      kind: "embed",
      raw: "{{gauge feature=qt_interval lead=V2}}",
      notMeasured: true,
      block: {
        type: "gauge",
        feature: "qt_interval",
        group: "V2",
      },
    });
  });

  it("consumes filled widget blocks in order and honours not_measured on the payload", () => {
    const segments = splitReasoningInline("{{strip lead=V1 beats=0}}", [
      {
        raw: "{{strip lead=V1 beats=0}}",
        not_measured: true,
        block: { type: "strip", lead: "V1", beats: [0] },
      },
    ]);
    expect(segments[0]).toMatchObject({
      kind: "embed",
      notMeasured: true,
      block: { type: "strip", lead: "V1", beats: [0] },
    });
  });
});

describe("report fold helpers", () => {
  it("collects every nested fold id and seeds open folds", () => {
    const sections = [
      {
        folds: [
          { id: "outer", open: true, folds: [{ id: "inner", open: false }] },
          { id: "solo", open: false },
        ],
      },
    ];
    expect(collectSectionFoldIds(sections)).toEqual(["outer", "inner", "solo"]);
    expect(initialExpandedFolds(sections)).toEqual(new Set(["outer"]));
  });
});

describe("legacyReportMarkdownFromLog", () => {
  it("joins markdown blocks from a stored report log", () => {
    expect(legacyReportMarkdownFromLog(null)).toBe("");
    expect(
      legacyReportMarkdownFromLog({
        report: [
          { type: "text", markdown: "First" },
          { type: "figure", lead: "V1", beats: [0] },
          { type: "text", markdown: "Second" },
        ],
      }),
    ).toBe("First\n\nSecond");
    expect(
      legacyReportMarkdownFromLog({
        report: [{ type: "text", markdown: "" }, { type: "text", markdown: "Only" }],
      }),
    ).toBe("Only");
  });

  it("parses comma lists in embed attrs with empty tokens dropped", () => {
    expect(embedTokenToBlock("table", { features: "a,,b", beats: "1, x" })).toEqual({
      type: "table",
      features: ["a", "b"],
      beats: [1, NaN],
    });
  });

  it("leaves trailing text after the last inline token", () => {
    const segments = splitReasoningInline("Before [[STEMI]] after");
    expect(segments[segments.length - 1]).toEqual({ kind: "text", text: " after" });
  });

  it("parses embeds with no attribute chunk and empty comma lists", () => {
    expect(embedTokenToBlock("table", {})).toEqual({ type: "table", features: [], beats: [] });
    const segments = splitReasoningInline("Value {{gauge}} end");
    expect(segments.some((seg) => seg.kind === "embed")).toBe(true);
  });
});
