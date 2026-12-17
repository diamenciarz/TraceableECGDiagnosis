import { describe, expect, it } from "vitest";

import type { RuleVisualization } from "../src/types";
import {
  broadcastScalarToCount,
  buildOrderedDiagnosisGroups,
  buildTraceTreesByRule,
  collectDiagnosisTraceOverlays,
  collectRuleTraceOverlays,
  collectTraceOverlays,
  findTraceAncestorIds,
  isScalarTraceValue,
  buildAlignedBeatSlots,
  buildAlignedIndexSlots,
  collectHeartRateGuideOverlays,
  collectHeartbeatGuideOverlays,
  collectStickyGuideOverlays,
  releaseInheritedAreas,
  toggleStickyTraceGuide,
  collectRPeakSamples,
  collectIndexSamples,
  formatHeartRateBpm,
  formatRrLengthComparison,
  heartRateToRrSamples,
  intervalHeartRateBpm,
  rrBracketColor,
  rrMismatchRatio,
  slotDisplayLabel,
  mapBeatIdsToFills,
  normalizeIndexes,
  normalizeTraceNode,
  resolveTracePresentation,
  ruleAsTraceNode,
} from "../src/utils/signalTrace";

const steJMetricV2 = {
  node_name: "ST_deviation_J_point_lead_V2",
  source: "metric",
  formula: null,
  lead: "V2",
  metric_name: "ST_deviation_J_point",
  delineation_features: ["P_offsets", "R_onsets", "R_offsets"],
  value: [0.12],
  indexes: { kind: "points" as const, points: [10], ranges: [] },
  components: [],
};

const steJMetricII = {
  node_name: "ST_deviation_J_point_lead_II",
  source: "metric",
  formula: null,
  lead: "II",
  metric_name: "ST_deviation_J_point",
  delineation_features: ["P_offsets", "R_onsets", "R_offsets"],
  value: [0.8],
  indexes: { kind: "points" as const, points: [12], ranges: [] },
  components: [],
};

const formulaParent = {
  node_name: "STE_J_combined",
  source: "formula",
  formula: "ST_deviation_J_point_lead_V2 + ST_deviation_J_point_lead_II",
  lead: "derived",
  metric_name: null,
  value: [true],
  indexes: { kind: "points" as const, points: [10], ranges: [] },
  components: [steJMetricV2, steJMetricII],
};

const rAmpRule: RuleVisualization = {
  rule_name: "R_amp_rule",
  resulting_diagnoses: ["STEMI"],
  aggregated: [],
  per_hit: [],
  triggered_symptoms: [
    {
      node_name: "r_amp_ii",
      source: "metric",
      formula: null,
      lead: "II",
      metric_name: "r_amplitude",
      delineation_features: ["R_peaks"],
      value: [1],
      indexes: { kind: "points", points: [20], ranges: [] },
      components: [],
    },
  ],
};

const steRule: RuleVisualization = {
  rule_name: "STEMI_rule",
  resulting_diagnoses: ["STEMI"],
  aggregated: [],
  per_hit: [],
  triggered_symptoms: [formulaParent],
};

describe("trace overlay collection", () => {
  it("does not copy child delineation features onto a multi-lead parent", () => {
    const overlays = collectTraceOverlays(formulaParent);
    const byLead = Object.fromEntries(overlays.map((overlay) => [overlay.lead, overlay.delineation_features ?? []]));
    expect(byLead.V2).toEqual([]);
    expect(byLead.II).toEqual([]);
  });

  it("keeps delineation features on a single-lead card, including a one-child formula", () => {
    const overlays = collectTraceOverlays(steJMetricII);
    expect(overlays[0]?.delineation_features).toEqual(["P_offsets", "R_onsets", "R_offsets"]);

    const singleLeadFormula = {
      ...formulaParent,
      node_name: "STE_II_ok",
      components: [steJMetricII],
    };
    const inherited = collectTraceOverlays(singleLeadFormula);
    expect(inherited[0]?.lead).toBe("II");
    expect(inherited[0]?.delineation_features).toEqual(["P_offsets", "R_onsets", "R_offsets"]);
  });

  it("unions every child rule when collecting diagnosis overlays", () => {
    const overlays = collectDiagnosisTraceOverlays([steRule, rAmpRule]);
    const byLead = Object.fromEntries(overlays.map((overlay) => [overlay.lead, overlay.delineation_features ?? []]));
    expect(byLead.V2).toEqual([]);
    expect(byLead.II).toEqual(["R_peaks"]);
  });

  it("attaches STE arrows from STE metric values and sample indexes", () => {
    const overlays = collectTraceOverlays(steJMetricII);
    expect(overlays[0]?.ste_arrows).toEqual([{ sample: 12, value: 0.08 }]);
  });

  it("keeps rule overlays scoped to that rule tree", () => {
    const overlays = collectRuleTraceOverlays(rAmpRule);
    expect(overlays).toHaveLength(1);
    expect(overlays[0]?.lead).toBe("II");
    expect(overlays[0]?.delineation_features).toEqual(["R_peaks"]);
  });

  it("places inactive rules after active siblings under a diagnosis", () => {
    const inactive = { ...rAmpRule, rule_name: "Quiet_rule", satisfied: false as const, resulting_diagnoses: ["STEMI"] };
    const groups = buildOrderedDiagnosisGroups([inactive, steRule]);
    expect(groups).toHaveLength(1);
    expect(groups[0]?.rules.map((rule) => rule.rule_name)).toEqual(["STEMI_rule", "Quiet_rule"]);
  });

  it("places diagnoses with no active rules after active diagnoses", () => {
    const inactive = { ...rAmpRule, rule_name: "Quiet_rule", satisfied: false as const, resulting_diagnoses: ["NSTEMI"] };
    const groups = buildOrderedDiagnosisGroups([inactive, steRule]);
    expect(groups.map((group) => group.diagnosisName)).toEqual(["STEMI", "NSTEMI"]);
  });

  it("includes graph diagnosis names that have no rules", () => {
    const groups = buildOrderedDiagnosisGroups([], null, ["RCA_occlusion", "STEMI"]);
    expect(groups.map((group) => group.diagnosisName)).toEqual(["RCA_occlusion", "STEMI"]);
    expect(groups.every((group) => group.rules.length === 0)).toBe(true);
  });

  it("returns ancestor ids needed to reveal a nested trace node", () => {
    const trees = buildTraceTreesByRule([steRule])["STEMI_rule"] ?? [];
    expect(findTraceAncestorIds(trees, "STEMI_rule:0")).toEqual([]);
    expect(findTraceAncestorIds(trees, "STEMI_rule:0.0")).toEqual(["STEMI_rule:0"]);
    expect(findTraceAncestorIds(trees, "STEMI_rule:0.1")).toEqual(["STEMI_rule:0"]);
  });
});

describe("resolveTracePresentation", () => {
  it("inherits lead and indexes from a single child symptom", () => {
    const node = {
      node_name: "STE_I_isoelectric_or_elevated",
      source: "formula",
      formula: "ST_deviation_J_point_lead_I >= -0.05",
      lead: "derived",
      metric_name: null,
      value: [true, true],
      indexes: { kind: "points" as const, points: [], ranges: [] },
      components: [steJMetricV2],
    };
    const presentation = resolveTracePresentation(node);
    expect(presentation.lead).toBe("V2");
    expect(presentation.indexes).toEqual(steJMetricV2.indexes);
    expect(presentation.showIndexes).toBe(true);
    expect(presentation.showHeartbeats).toBe(false);
  });

  it("builds a bounding range when several children share a lead", () => {
    const left = { ...steJMetricII, node_name: "a", indexes: { kind: "points" as const, points: [10], ranges: [] } };
    const right = { ...steJMetricII, node_name: "b", indexes: { kind: "points" as const, points: [40], ranges: [] } };
    const presentation = resolveTracePresentation({
      node_name: "both",
      source: "formula",
      formula: "a > 0 and b > 0",
      lead: "derived",
      metric_name: null,
      value: [true],
      indexes: { kind: "points" as const, points: [], ranges: [] },
      components: [left, right],
    });
    expect(presentation.lead).toBe("II");
    expect(presentation.indexes).toEqual({ kind: "ranges", points: [], ranges: [[10, 40]] });
    expect(presentation.showIndexes).toBe(true);
  });

  it("keeps derived lead and heartbeats for boolean multi-lead formulas", () => {
    const presentation = resolveTracePresentation({
      ...formulaParent,
      value: [true, false],
      beat_ids: [0, 1],
      indexes: { kind: "points" as const, points: [], ranges: [] },
    });
    expect(presentation.lead).toBe("derived");
    expect(presentation.showIndexes).toBe(false);
    expect(presentation.showHeartbeats).toBe(true);
    expect(presentation.beatIds).toEqual([0, 1]);
  });

  it("hides indexes and heartbeats for non-boolean multi-lead formulas", () => {
    const presentation = resolveTracePresentation({
      ...formulaParent,
      value: [0.2, 0.1],
      beat_ids: [0, 1],
    });
    expect(presentation.lead).toBe("derived");
    expect(presentation.showIndexes).toBe(false);
    expect(presentation.showHeartbeats).toBe(false);
  });

  it("maps beat ordinals onto heartbeat intervals", () => {
    const fills = mapBeatIdsToFills([0, 1], [true, false], [[0, 100], [100, 200]]);
    expect(fills).toEqual([
      { start: 0, end: 100, present: true, status: "used" },
      { start: 100, end: 200, present: false, status: "unused" },
    ]);
  });

  it("aligns used, unused, and missing beats to the expected window", () => {
    const slots = buildAlignedBeatSlots({
      beatIds: [0, 1, 4, 6],
      value: [true, false, true, false],
      indexes: { kind: "points", points: [664, 1106, 2446, 3332], ranges: [] },
      expectedCount: 7,
    });
    expect(slots.map((slot) => slot.label)).toEqual(["664", "1106", "-", "-", "2446", "-", "3332"]);
    expect(slots.map((slot) => slot.status)).toEqual([
      "used",
      "unused",
      "missing",
      "missing",
      "used",
      "missing",
      "unused",
    ]);
  });

  it("paints child leads when hovering a parent heartbeat guide", () => {
    const overlays = collectHeartbeatGuideOverlays({
      node_name: "STE_I_and_II",
      source: "formula",
      formula: "STE_I and STE_II",
      lead: "derived",
      metric_name: null,
      value: [true, false],
      beat_ids: [0, 1],
      indexes: { kind: "points", points: [], ranges: [] },
      components: [
        {
          node_name: "STE_I",
          source: "metric",
          formula: null,
          lead: "I",
          metric_name: "ST_deviation_J_point",
          value: [0.1, null, 0.2],
          beat_ids: [0, 1, 2],
          indexes: { kind: "points", points: [10, 40, 70], ranges: [] },
          components: [],
        },
        {
          node_name: "STE_II",
          source: "metric",
          formula: null,
          lead: "II",
          metric_name: "ST_deviation_J_point",
          value: [0.1, 0.05, 0.2],
          beat_ids: [0, 1, 2],
          indexes: { kind: "points", points: [12, 42, 72], ranges: [] },
          components: [],
        },
      ],
    }, [[0, 30], [30, 60], [60, 90]]);

    const byLead = Object.fromEntries(overlays.map((overlay) => [overlay.lead, overlay]));
    expect(byLead.I?.heartbeat_fills?.map((fill) => fill.status)).toEqual(["used", "missing", "unused"]);
    expect(byLead.II?.heartbeat_fills?.map((fill) => fill.status)).toEqual(["used", "unused", "unused"]);
    expect(byLead.I?.index_guides ?? []).toEqual([]);
    expect(byLead.II?.index_guides ?? []).toEqual([]);

    const indexLines = collectHeartbeatGuideOverlays({
      node_name: "STE_I",
      source: "metric",
      formula: null,
      lead: "I",
      metric_name: "ST_deviation_J_point",
      delineation_features: ["R_onsets"],
      value: [0.1, 0.0, 0.2],
      beat_ids: [0, 1, 2],
      indexes: { kind: "points", points: [10, 40, 70], ranges: [] },
      components: [],
    }, [[0, 30], [30, 60], [60, 90]], "indexes", new Set([0, 2]));
    expect(indexLines[0]?.heartbeat_fills ?? []).toEqual([]);
    expect(indexLines[0]?.delineation_features).toEqual(["R_onsets"]);
    expect(indexLines[0]?.index_guides).toEqual([
      { sample: 10, status: "used" },
      { sample: 40, status: "unused" },
      { sample: 70, status: "used" },
    ]);
  });

  it("splits an inherited areas selection onto the other children", () => {
    const node = {
      node_name: "n",
      source: "metric",
      formula: null,
      lead: "I",
      metric_name: null,
      value: true,
      indexes: { kind: "points" as const, points: [], ranges: [] },
      components: [],
    };
    const guide = (id: string, ancestorAreaIds: string[]) => ({
      id,
      kind: "areas" as const,
      ancestorAreaIds,
      node,
    });
    const parent = guide("parent", []);
    const mid = guide("mid", ["parent"]);
    const leafA = guide("a", ["parent", "mid"]);
    const leafB = guide("b", ["parent", "mid"]);
    const sibling = guide("sibling", ["parent"]);
    const catalog = [parent, mid, leafA, leafB, sibling];
    const selected = new Set(["parent"]);

    expect(releaseInheritedAreas(leafA, selected, catalog).map((item) => item.id)).toEqual(["b", "sibling"]);
    expect(releaseInheritedAreas(sibling, selected, catalog).map((item) => item.id)).toEqual(["mid"]);
    expect(releaseInheritedAreas(mid, selected, catalog).map((item) => item.id)).toEqual(["sibling"]);

    expect(toggleStickyTraceGuide([parent], leafA, [guide("b", ["parent", "mid"]), sibling]).map((item) => item.id)).toEqual([
      "b",
      "sibling",
    ]);
    expect(toggleStickyTraceGuide([sibling], parent).map((item) => item.id)).toEqual(["parent"]);
    expect(toggleStickyTraceGuide([parent], parent)).toEqual([]);
    expect(toggleStickyTraceGuide(
      [{ ...leafB, id: "b-index", kind: "indexes" }],
      parent,
    ).map((item) => item.id)).toEqual(["b-index", "parent"]);
  });

  it("omits a child area overlay when an ancestor area guide is selected", () => {
    const child = {
      node_name: "STE_I",
      source: "metric",
      formula: null,
      lead: "I",
      metric_name: "ST_deviation_J_point",
      value: [0.1, null, 0.2],
      beat_ids: [0, 1, 2],
      indexes: { kind: "points" as const, points: [10, 40, 70], ranges: [] },
      components: [],
    };
    const parent = {
      node_name: "STE_I_and_II",
      source: "formula",
      formula: "STE_I and STE_II",
      lead: "derived",
      metric_name: null,
      value: [true, false],
      beat_ids: [0, 1],
      indexes: { kind: "points" as const, points: [], ranges: [] },
      components: [child],
    };
    const intervals: Array<[number, number]> = [[0, 30], [30, 60], [60, 90]];
    const parentOnly = collectStickyGuideOverlays([
      { id: "parent", kind: "areas", ancestorAreaIds: [], node: parent },
    ], intervals);
    const withChild = collectStickyGuideOverlays([
      { id: "parent", kind: "areas", ancestorAreaIds: [], node: parent },
      { id: "child", kind: "areas", ancestorAreaIds: ["parent"], node: child },
    ], intervals);
    expect(withChild).toEqual(parentOnly);

    const withIndex = collectStickyGuideOverlays([
      { id: "parent", kind: "areas", ancestorAreaIds: [], node: parent },
      {
        id: "child-index",
        kind: "indexes",
        ancestorAreaIds: ["parent"],
        node: child,
        usedBeatIds: [0, 2],
      },
    ], intervals);
    expect(withIndex.some((overlay) => (overlay.index_guides?.length ?? 0) > 0)).toBe(true);
  });

  it("paints present leads red when a multi-lead formula is missing a variable", () => {
    const overlays = collectHeartbeatGuideOverlays({
      node_name: "STE_I_and_II",
      source: "formula",
      formula: "STE_I and STE_II",
      lead: "derived",
      metric_name: null,
      value: [true],
      beat_ids: [0],
      indexes: { kind: "points", points: [], ranges: [] },
      components: [
        {
          node_name: "STE_I",
          source: "metric",
          formula: null,
          lead: "I",
          metric_name: "ST_deviation_J_point",
          value: [0.1, 0.2],
          beat_ids: [0, 1],
          indexes: { kind: "points", points: [10, 40], ranges: [] },
          components: [],
        },
        {
          node_name: "STE_II",
          source: "metric",
          formula: null,
          lead: "II",
          metric_name: "ST_deviation_J_point",
          value: [0.1],
          beat_ids: [0],
          indexes: { kind: "points", points: [12], ranges: [] },
          components: [],
        },
      ],
    }, [[0, 30], [30, 60], [60, 90]]);

    const byLead = Object.fromEntries(overlays.map((overlay) => [overlay.lead, overlay]));
    expect(byLead.I?.heartbeat_fills?.map((fill) => fill.status)).toEqual(["used", "unused", "missing"]);
    expect(byLead.II?.heartbeat_fills?.map((fill) => fill.status)).toEqual(["used", "missing", "missing"]);
  });

  it("keeps a single-lead child's own used and missing colors", () => {
    const overlays = collectHeartbeatGuideOverlays({
      node_name: "STE_I",
      source: "metric",
      formula: null,
      lead: "I",
      metric_name: "ST_deviation_J_point",
      value: [0.1, null, 0.2],
      beat_ids: [0, 1, 2],
      indexes: { kind: "points", points: [10, 40, 70], ranges: [] },
      components: [],
    }, [[0, 30], [30, 60], [60, 90]]);

    expect(overlays[0]?.lead).toBe("I");
    expect(overlays[0]?.heartbeat_fills?.map((fill) => fill.status)).toEqual(["used", "missing", "used"]);
  });

  it("repaints a leaf from an inherited verdict and keeps a missing beat missing", () => {
    const overlays = collectHeartbeatGuideOverlays({
      node_name: "STE_I",
      source: "metric",
      formula: null,
      lead: "I",
      metric_name: "ST_deviation_J_point",
      value: [0.1, null, 0.2],
      beat_ids: [0, 1, 2],
      indexes: { kind: "points", points: [10, 40, 70], ranges: [] },
      components: [],
    }, [[0, 30], [30, 60], [60, 90]], "areas", null, [
      { beatId: 0, status: "used" },
      { beatId: 1, status: "unused" },
      { beatId: 2, status: "unused" },
    ]);

    expect(overlays[0]?.heartbeat_fills?.map((fill) => fill.status)).toEqual(["used", "missing", "unused"]);
  });

  it("carries a parent rejection through a nested formula onto the grandchild lead", () => {
    const overlays = collectHeartbeatGuideOverlays({
      node_name: "outer",
      source: "formula",
      formula: "inner",
      lead: "derived",
      metric_name: null,
      value: [true, false],
      beat_ids: [0, 1],
      indexes: { kind: "points", points: [], ranges: [] },
      components: [
        {
          node_name: "inner",
          source: "formula",
          formula: "STE_I > 0",
          lead: "derived",
          metric_name: null,
          value: [true, true],
          beat_ids: [0, 1],
          indexes: { kind: "points", points: [], ranges: [] },
          components: [
            {
              node_name: "STE_I",
              source: "metric",
              formula: null,
              lead: "I",
              metric_name: "ST_deviation_J_point",
              value: [0.1, 0.2],
              beat_ids: [0, 1],
              indexes: { kind: "points", points: [10, 40], ranges: [] },
              components: [],
            },
          ],
        },
      ],
    }, [[0, 30], [30, 60]]);

    expect(overlays[0]?.lead).toBe("I");
    expect(overlays[0]?.heartbeat_fills?.map((fill) => fill.status)).toEqual(["used", "unused"]);
  });

  it("reads a single bounding range as index samples even when the node has children", () => {
    const slots = buildAlignedIndexSlots({
      indexes: { kind: "ranges", points: [], ranges: [[10, 40]] },
      beatIds: [0],
      value: [true],
      expectedCount: 3,
    });
    expect(slots.map((slot) => slotDisplayLabel(slot, "index"))).toEqual(["10", "-", "-"]);
  });

  it("pads values to the same window length as indexes", () => {
    const slots = buildAlignedIndexSlots({
      indexes: { kind: "points", points: [10, 30, 50], ranges: [] },
      beatIds: [0, 1, 2],
      value: [-0.01, 0.02, 0.03],
      expectedCount: 5,
    });
    expect(slots.map((slot) => slotDisplayLabel(slot, "value"))).toEqual([
      "-0.010",
      "0.020",
      "0.030",
      "-",
      "-",
    ]);
    expect(slots.map((slot) => slotDisplayLabel(slot, "index"))).toEqual(["10", "30", "50", "-", "-"]);
  });

  it("zips backend heartbeat lists: indexes[i] belongs to beat_ids[i]", () => {
    const slots = buildAlignedIndexSlots({
      indexes: { kind: "points", points: [664, 1106, 2446], ranges: [] },
      beatIds: [0, 1, 4],
      value: [0.12, 0.08, 0.15],
      expectedCount: 7,
      intervals: [[0, 800], [800, 1600], [1600, 2000], [2000, 2300], [2300, 2800], [2800, 3100], [3100, 4000]],
      usedBeatIds: new Set([0, 4]),
    });
    expect(slots.map((slot) => slot.label)).toEqual(["664", "1106", "-", "-", "2446", "-", "-"]);
    expect(slots.map((slot) => slot.status)).toEqual([
      "used",
      "unused",
      "missing",
      "missing",
      "used",
      "missing",
      "missing",
    ]);
  });

  it("reads per-beat range indexes in parallel with six values across an 11-beat window", () => {
    const slots = buildAlignedIndexSlots({
      indexes: {
        kind: "ranges",
        points: [],
        ranges: [[10, 20], [30, 40], [50, 60], [70, 80], [90, 100], [110, 120]],
      },
      beatIds: [0, 2, 4, 7, 8, 10],
      value: [true, false, true, true, false, true],
      expectedCount: 11,
      intervals: Array.from({ length: 11 }, (_, index) => [index * 100, (index + 1) * 100] as [number, number]),
    });
    expect(slots.map((slot) => slot.label)).toEqual([
      "10", "-", "30", "-", "50", "-", "-", "70", "90", "-", "110",
    ]);
    expect(slots.filter((slot) => slot.status === "missing")).toHaveLength(5);
  });

  it("collects child index samples when a single-lead parent has no points of its own", () => {
    expect(collectIndexSamples({
      ...formulaParent,
      indexes: { kind: "ranges", points: [], ranges: [[10, 40]] },
      components: [steJMetricV2],
    })).toEqual(steJMetricV2.indexes.points);
  });

  it("does not pin a scalar rule value to heartbeat 0", () => {
    const intervals = Array.from({ length: 8 }, (_, index) => [index * 100, (index + 1) * 100] as [number, number]);
    const slots = buildAlignedBeatSlots({
      beatIds: [],
      value: true,
      indexes: { kind: "points", points: [], ranges: [] },
      expectedCount: 8,
      intervals,
    });
    expect(slots).toEqual([]);
    const node = ruleAsTraceNode({
      rule_name: "rule_acute_myocardial_injury",
      formula: "acute_mi_biomarkers",
      value: true,
      beat_ids: [],
      resulting_diagnoses: ["acute_myocardial_injury"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [],
    });
    expect(collectHeartbeatGuideOverlays(node, intervals)).toEqual([]);
  });

  it("paints ECG children of a rule that has no beat ids of its own", () => {
    const intervals = Array.from({ length: 3 }, (_, index) => [index * 100, (index + 1) * 100] as [number, number]);
    const node = ruleAsTraceNode({
      rule_name: "STEMI_rule",
      formula: "ST_deviation_J_point_lead_V2_above_0",
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [
        {
          node_name: "ST_deviation_J_point_lead_V2_above_0",
          source: "formula",
          formula: null,
          lead: "V2",
          metric_name: null,
          value: [true, false, true],
          beat_ids: [0, 1, 2],
          indexes: { kind: "points", points: [10, 30, 50], ranges: [] },
          components: [],
        },
      ],
    });
    const overlays = collectHeartbeatGuideOverlays(node, intervals);
    expect(overlays).toHaveLength(1);
    expect(overlays[0]?.lead).toBe("V2");
    expect(overlays[0]?.heartbeat_fills?.map((fill) => fill.status)).toEqual(["used", "unused", "used"]);
  });

  it("turns a rule visualization into a trace node for value and heartbeat display", () => {
    const node = ruleAsTraceNode({
      rule_name: "STEMI_rule",
      formula: "STE_I and STE_II",
      value: [true, false],
      beat_ids: [0, 1],
      resulting_diagnoses: ["STEMI"],
      aggregated: [],
      per_hit: [],
      triggered_symptoms: [],
    });
    expect(node.node_name).toBe("STEMI_rule");
    expect(node.value).toEqual([true, false]);
    expect(node.beat_ids).toEqual([0, 1]);
  });

  it("treats missing, empty, and backend-empty indexes as no overlay points", () => {
    expect(normalizeIndexes(undefined)).toEqual({ kind: "points", points: [], ranges: [] });
    expect(normalizeIndexes([])).toEqual({ kind: "points", points: [], ranges: [] });
    expect(normalizeIndexes({ kind: "empty", points: [], ranges: [] })).toEqual({
      kind: "points",
      points: [],
      ranges: [],
    });
    expect(normalizeIndexes({ kind: "points" })).toEqual({ kind: "points", points: [], ranges: [] });
    expect(normalizeIndexes([10, 30, 50])).toEqual({ kind: "points", points: [10, 30, 50], ranges: [] });
    expect(normalizeIndexes([[10], [30], [50]])).toEqual({
      kind: "points",
      points: [10, 30, 50],
      ranges: [],
    });
    expect(normalizeIndexes({ kind: "matrix", values: [[10], [30], [50]] })).toEqual({
      kind: "points",
      points: [10, 30, 50],
      ranges: [],
    });

    const heartRate = {
      node_name: "heart_rate",
      source: "metric",
      formula: null,
      lead: "II",
      metric_name: "heart_rate",
      value: 64,
      indexes: { kind: "empty" as const, points: [], ranges: [] },
      components: [],
    };
    const presentation = resolveTracePresentation(heartRate as never);
    expect(presentation.showIndexes).toBe(false);
    expect(collectTraceOverlays(heartRate as never)).toEqual([
      expect.objectContaining({ lead: "II", points: [], ranges: [] }),
    ]);

    const patient = {
      node_name: "age",
      source: "patient",
      formula: null,
      lead: null,
      metric_name: null,
      value: 78,
      indexes: [],
      components: [],
    };
    expect(collectTraceOverlays(patient as never)).toEqual([]);
  });

  it("broadcasts a scalar onto sibling index count without inventing samples", () => {
    expect(isScalarTraceValue(64)).toBe(true);
    expect(isScalarTraceValue([64])).toBe(false);
    expect(broadcastScalarToCount(64, 3)).toEqual([64, 64, 64]);
    expect(broadcastScalarToCount([64], 3)).toEqual([64]);
    expect(broadcastScalarToCount(64, 0)).toBe(64);
  });

  it("builds equal-width RR brackets for scalar heart_rate and skips area fills", () => {
    const node = {
      node_name: "heart_rate",
      source: "metric",
      formula: null,
      lead: "II",
      metric_name: "heart_rate",
      value: 60,
      indexes: { kind: "empty" as const, points: [], ranges: [] },
      components: [],
    };
    expect(heartRateToRrSamples(60, 100)).toBe(100);
    expect(rrMismatchRatio(100, 100)).toBe(0);
    expect(rrMismatchRatio(105, 100)).toBeCloseTo(0.05);
    expect(rrBracketColor(0)).toBe("#2ecc71");
    expect(rrBracketColor(0.05)).toBe("#ff9800");
    expect(rrBracketColor(0.1)).toBe("#e74c3c");
    expect(rrBracketColor(0.2)).toBe("#e74c3c");

    expect(collectHeartbeatGuideOverlays(node as never, [[0, 100], [100, 200]])).toEqual([]);

    const overlays = collectHeartRateGuideOverlays(node as never, {
      samplingRate: 100,
      rPeaks: [0, 100, 195],
    });
    expect(overlays[0]?.lead).toBe("*");
    expect(overlays[0]?.heartbeat_fills ?? []).toEqual([]);
    expect(intervalHeartRateBpm(95, 100)).toBeCloseTo(63.16, 2);
    expect(formatHeartRateBpm(60)).toBe("60");
    expect(formatHeartRateBpm(63.157)).toBe("63.2");
    expect(formatRrLengthComparison(0)).toBe("same as average");
    expect(formatRrLengthComparison(-0.05)).toBe("5% shorter");
    expect(formatRrLengthComparison(0.12)).toBe("12% longer");
    expect(overlays[0]?.rr_brackets).toEqual([
      { start: 0, end: 100, mismatch: 0, delta: 0, bpm: 60, lane: 0, color: "#2ecc71" },
      {
        start: 100,
        end: 200,
        mismatch: 0.05,
        delta: -0.05,
        bpm: intervalHeartRateBpm(95, 100),
        lane: 1,
        color: "#ff9800",
      },
    ]);

    expect(collectRPeakSamples({
      I: { R_peaks: [1] },
      II: { R_peaks: [0, 100, 195] },
    }, "II")).toEqual([0, 100, 195]);
  });
});

describe("normalizeTraceNode", () => {
  it("keeps patient value_quote on trace nodes", () => {
    const node = normalizeTraceNode({
      node_name: "demo_patient_field",
      source: "patient",
      value: true,
      value_quote: "Synthetic assignment quote for tests.",
      components: [],
    });
    expect(node?.value_quote).toBe("Synthetic assignment quote for tests.");
  });
});
