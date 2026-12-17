import { describe, expect, it } from "vitest";

import {
  applyWikiIndexStages,
  mergeWikiPanelIndexEntries,
  wikiEntryReady,
  wikiIndexCategories,
  wikiIndexEntryKey,
  wikiIndexEntryTarget,
  wikiIndexMatchesQuery,
  wikiIndexQuery,
  wikiIndexTypeLabel,
  wikiIndexVisibleEntries,
  WIKI_INDEX_PANELS_CHIP_TYPE,
  type WikiIndexEntry,
} from "../src/utils/wikiIndex";
import type { WikiPanelKind } from "../src/components/wiki/wikiTabs";

const SAMPLE: WikiIndexEntry[] = [
  {
    type: "feature",
    id: "qrs_duration_lead_V1",
    title: "QRS duration V1",
    aliases: ["ecg feature", "qrs_duration_lead_V1"],
    status: "ready",
  },
  {
    type: "patient",
    id: "age",
    title: "age",
    aliases: [],
    status: "pending",
    stage: "mapping",
  },
];

describe("wikiIndex helpers", () => {
  it("matches aliases case-insensitively", () => {
    expect(wikiIndexMatchesQuery(SAMPLE[0], "ECG FEATURE")).toBe(true);
    expect(wikiIndexMatchesQuery(SAMPLE[0], "missing")).toBe(false);
  });

  it("counts categories from the filtered query", () => {
    const chips = wikiIndexCategories(SAMPLE, "");
    const feature = chips.find((row) => row.type === "feature");
    expect(feature?.count).toBe(1);
  });

  it("opens individual context-tab index rows as entity targets", () => {
    expect(wikiIndexEntryTarget({
      type: "patient_context",
      id: "labs",
      title: "Labs",
      aliases: [],
      status: "ready",
    })).toEqual({ type: "patient_context", id: "labs", label: "Labs" });
    expect(wikiIndexEntryTarget({
      type: "signal_context",
      id: "mapped",
      title: "Mapped",
      aliases: [],
      status: "ready",
    })).toEqual({ type: "signal_context", id: "mapped", label: "Mapped" });
    expect(wikiIndexEntryTarget({
      type: "patient_context",
      id: "index",
      title: "Patient context",
      aliases: [],
      status: "ready",
    }).id).toBe("index");
  });

  it("labels patient and signal context categories", () => {
    const chips = wikiIndexCategories(
      [
        ...SAMPLE,
        {
          type: "patient_context",
          id: "labs",
          title: "Labs",
          aliases: [],
          status: "ready",
        },
        {
          type: "signal_context",
          id: "mapped",
          title: "Mapped",
          aliases: [],
          status: "pending",
          stage: "context",
        },
      ],
      "",
    );
    expect(chips.find((row) => row.type === "patient_context")?.label).toBe("Patient context");
    expect(chips.find((row) => row.type === "signal_context")?.label).toBe("Signal context");
  });

  it("marks entries ready when the mapped stage completes", () => {
    const next = applyWikiIndexStages(SAMPLE, { mapping: { state: "done" } });
    const patient = next.find((row) => row.type === "patient");
    expect(patient?.status).toBe("ready");
    expect(patient?.stage).toBeUndefined();
  });

  it("keeps a pending entry pending until its stage is done or error", () => {
    expect(applyWikiIndexStages(SAMPLE, undefined)).toBe(SAMPLE);
    const still = applyWikiIndexStages(SAMPLE, { mapping: { state: "running" } });
    expect(still.find((row) => row.type === "patient")?.status).toBe("pending");
    const errored = applyWikiIndexStages(SAMPLE, { mapping: { state: "error" } });
    expect(errored.find((row) => row.type === "patient")?.status).toBe("ready");
    expect(wikiIndexMatchesQuery(SAMPLE[0], "   ")).toBe(true);
  });

  it("treats a missing stage as ready even when status is still pending", () => {
    const pendingNoStage: WikiIndexEntry = {
      type: "source",
      id: "Book/V1/1",
      title: "Book",
      aliases: [],
      status: "pending",
    };
    expect(wikiEntryReady(pendingNoStage, undefined)).toBe(true);
    expect(wikiEntryReady(SAMPLE[1], undefined)).toBe(false);
    expect(wikiEntryReady(SAMPLE[1], { mapping: { state: "queued" } })).toBe(false);
    expect(wikiEntryReady(SAMPLE[0], { mapping: { state: "queued" } })).toBe(true);
  });

  it("labels known types and turns underscores into spaces", () => {
    expect(wikiIndexTypeLabel("feature")).toBe("Feature");
    expect(wikiIndexTypeLabel("patient_context")).toBe("Patient context");
    expect(wikiIndexTypeLabel("custom_kind")).toBe("custom kind");
  });

  it("dedupes server graph rows when the graph panel is offered", () => {
    const serverGraph: WikiIndexEntry = {
      type: "graph",
      id: "graph",
      title: "Graph",
      aliases: ["graph"],
      status: "ready",
    };
    const offered = new Set<WikiPanelKind>(["graph", "report"]);
    const merged = mergeWikiPanelIndexEntries([serverGraph], offered);
    const graphRows = merged.filter((entry) => entry.type === "graph" && entry.id === "graph");
    expect(graphRows).toHaveLength(1);
    expect(graphRows[0]?.title).toBe("Graph");
    const keys = merged.map(wikiIndexEntryKey);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it("groups offered panels under one Panels chip", () => {
    const offered = new Set<WikiPanelKind>(["graph", "report", "rule_cards"]);
    const merged = mergeWikiPanelIndexEntries(SAMPLE, offered);
    const chips = wikiIndexCategories(merged, "");
    const panels = chips.find((row) => row.type === WIKI_INDEX_PANELS_CHIP_TYPE);
    expect(panels?.label).toBe("Panels");
    expect(panels?.count).toBe(3);
    expect(chips.some((row) => row.type === "graph")).toBe(false);
    expect(chips.some((row) => row.type === "report")).toBe(false);
  });

  it("returns the same visible entries from wikiIndexQuery as wikiIndexVisibleEntries", () => {
    const offered = new Set<WikiPanelKind>(["graph", "report"]);
    const merged = mergeWikiPanelIndexEntries(SAMPLE, offered);
    const query = "graph";
    for (const chipType of [null, WIKI_INDEX_PANELS_CHIP_TYPE, "feature"] as const) {
      const fromQuery = wikiIndexQuery(merged, query, chipType).visible;
      const direct = wikiIndexVisibleEntries(merged, query, chipType);
      expect(fromQuery).toEqual(direct);
    }
  });
});
