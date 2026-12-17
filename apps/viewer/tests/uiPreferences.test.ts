import { describe, expect, it } from "vitest";

import {
  clampGraphPaneHeightRatio,
  DEFAULT_GRAPH_PANE_HEIGHT_RATIO,
  DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
  graphSignalGridTemplate,
  contextTickIndex,
  contextTokenTicks,
  normalizeCaseSessionReasoningAgent,
  normalizeUiPreferences,
  type CaseSessionReasoningAgent,
  parseContextTokens,
  readLocalUiPreferences,
  snapColumnLayout,
  snapGraphPaneHeightRatio,
  snapSearchResultsHeightRatio,
  threePaneColumnTemplate,
  diagnosePaneRatios,
  DEFAULT_DIAGNOSE_KB_RATIO,
  DEFAULT_DIAGNOSE_SIGNAL_RATIO,
  type UiPreferences,
  UI_PREFERENCES_STORAGE_KEY,
  writeLocalUiPreferences,
} from "../src/utils/uiPreferences";

describe("clampGraphPaneHeightRatio", () => {
  it("keeps values inside the allowed range", () => {
    expect(clampGraphPaneHeightRatio(0.5)).toBe(0.5);
    expect(clampGraphPaneHeightRatio(0)).toBe(0);
    expect(clampGraphPaneHeightRatio(1)).toBe(1);
    expect(clampGraphPaneHeightRatio(-1)).toBe(0);
    expect(clampGraphPaneHeightRatio(2)).toBe(1);
    expect(clampGraphPaneHeightRatio(Number.NaN)).toBe(DEFAULT_GRAPH_PANE_HEIGHT_RATIO);
  });
});

describe("snapGraphPaneHeightRatio", () => {
  it("collapses to plots-only or graph-only at the edges", () => {
    expect(snapGraphPaneHeightRatio(0.04)).toBe(0);
    expect(snapGraphPaneHeightRatio(0.96)).toBe(1);
    expect(snapGraphPaneHeightRatio(0.33)).toBeCloseTo(0.33);
  });
});

describe("snapSearchResultsHeightRatio", () => {
  it("collapses the search list at the edges", () => {
    expect(snapSearchResultsHeightRatio(0.04)).toBe(0);
    expect(snapSearchResultsHeightRatio(0.96)).toBe(1);
    expect(snapSearchResultsHeightRatio(0.25)).toBeCloseTo(0.25);
  });

  it("keeps an explicit height and does not treat null as collapsed", () => {
    expect(snapSearchResultsHeightRatio(0.7)).toBeCloseTo(0.7);
    expect(snapSearchResultsHeightRatio(null)).toBe(DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO);
    expect(snapSearchResultsHeightRatio(undefined)).toBe(DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO);
  });
});

describe("normalizeCaseSessionReasoningAgent", () => {
  it("keeps a listed V package and maps anything else to V10", () => {
    expect(normalizeCaseSessionReasoningAgent(undefined)).toBe("");
    expect(normalizeCaseSessionReasoningAgent("")).toBe("");
    expect(normalizeCaseSessionReasoningAgent("V8")).toBe("V8");
    expect(normalizeCaseSessionReasoningAgent("V10")).toBe("V10");
    expect(normalizeCaseSessionReasoningAgent("rules_only")).toBe("V10");
    expect(normalizeCaseSessionReasoningAgent("V7")).toBe("V7");
    expect(normalizeCaseSessionReasoningAgent("v7")).toBe("V10");
    expect(normalizeCaseSessionReasoningAgent("nope")).toBe("V10");
  });

  it("round-trips through normalizeUiPreferences", () => {
    expect(normalizeUiPreferences({ case_session_reasoning_agent: "V8" }).case_session_reasoning_agent).toBe("V8");
    expect(normalizeUiPreferences({
      case_session_reasoning_agent: "nope" as unknown as CaseSessionReasoningAgent,
    }).case_session_reasoning_agent).toBe("V10");
    expect(normalizeUiPreferences({}).case_session_reasoning_agent).toBe("");
    expect(normalizeUiPreferences({
      case_session_reasoning_agent_chosen: true,
    }).case_session_reasoning_agent_chosen).toBe(true);
    expect(normalizeUiPreferences({}).case_session_reasoning_agent_chosen).toBe(false);
  });
});

describe("normalizeUiPreferences", () => {
  it("drops a stored evaluate_after_build preference", () => {
    const prefs = normalizeUiPreferences({
      evaluate_after_build: { enabled: true, tests: ["a1"], patients: ["b", "a"] },
    } as never);
    expect(prefs).not.toHaveProperty("evaluate_after_build");
  });

  it("keeps evaluation_splits and drops unknown keys", () => {
    const prefs = normalizeUiPreferences({
      evaluation_splits: { tiny: "sp1-abc", " ": "x", staff: null, bad: 1 },
      not_a_pref: true,
    } as never);
    expect(prefs.evaluation_splits).toEqual({ tiny: "sp1-abc", staff: null });
    expect(prefs).not.toHaveProperty("not_a_pref");
  });

  it("migrates wiki_tab_stores and node_details dock layouts into screen_states", () => {
    const prefs = normalizeUiPreferences({
      wiki_tab_stores: {
        "pt\0sig": {
          activeTabId: "node_details",
          tabs: [{
            id: "node_details",
            kind: "node_details",
            cursor: 0,
            history: [{ type: "node_details", id: "node_details" }],
          }],
          recentlyClosed: [],
        } as never,
      },
      wiki_dock_layouts: {
        "pt\0sig": {
          grid: { root: { data: { activeView: "node_details", views: ["node_details"] } } },
          panels: { node_details: { id: "node_details" } },
        },
      },
    });
    const screen = prefs.screen_states?.["pt\0sig"];
    expect(screen?.v).toBe(2);
    expect(screen?.wiki.focusedTabId).toBe("details");
    expect(screen?.wiki.tabs[0]?.kind).toBe("details");
    expect(Object.keys(screen?.wiki.dock?.panels as object)).toEqual(["details"]);
  });

  it("ignores a legacy my_read_first key without error", () => {
    expect(normalizeUiPreferences({ my_read_first: true } as Partial<UiPreferences> & { my_read_first?: boolean }).search_results_height_ratio).toBeDefined();
    expect(normalizeUiPreferences({})).not.toHaveProperty("my_read_first");
  });

  it("keeps a stored search results height", () => {
    expect(normalizeUiPreferences({
      search_results_height_ratio: 0.7,
    }).search_results_height_ratio).toBeCloseTo(0.7);
    expect(normalizeUiPreferences({
      search_results_height_ratio: 0.7,
    }).search_results_open_height_ratio).toBeCloseTo(0.7);
  });

  it("keeps the last open search height when the chrome is collapsed", () => {
    expect(normalizeUiPreferences({
      search_results_height_ratio: 0,
      search_results_open_height_ratio: 0.55,
    }).search_results_height_ratio).toBe(0);
    expect(normalizeUiPreferences({
      search_results_height_ratio: 0,
      search_results_open_height_ratio: 0.55,
    }).search_results_open_height_ratio).toBeCloseTo(0.55);
  });

  it("keeps Build Knowledge Base pane ratios", () => {
    const prefs = normalizeUiPreferences({
      builder_left_ratio: 0.31,
      builder_right_ratio: 0.27,
      builder_compare_left_ratio: 0.19,
      builder_compare_right_ratio: 0.21,
    });
    expect(prefs.builder_left_ratio).toBeCloseTo(0.31);
    expect(prefs.builder_right_ratio).toBeCloseTo(0.27);
    expect(prefs.builder_compare_left_ratio).toBeCloseTo(0.19);
    expect(prefs.builder_compare_right_ratio).toBeCloseTo(0.21);
  });

  it("keeps Build Knowledge Base source selection prefs", () => {
    const prefs = normalizeUiPreferences({
      builder_source_ratio: 0.44,
      builder_source_list_ratio: 0.3,
      builder_selected_source: "Fourth_Definition_of_MI_2018",
      builder_selected_versions: {
        Fourth_Definition_of_MI_2018: "V2",
        ECG_Emergency_Decision_Making: " V1 ",
        "": "V9",
        Skip: "",
      },
      builder_enabled_sources: ["Fourth_Definition_of_MI_2018", " ", "Fourth_Definition_of_MI_2018"],
    });
    expect(prefs.builder_source_ratio).toBeCloseTo(0.44);
    expect(prefs.builder_source_list_ratio).toBeCloseTo(0.3);
    expect(prefs.builder_source_notes_ratio).toBeCloseTo(0.28);
    expect(prefs.builder_selected_source).toBe("Fourth_Definition_of_MI_2018");
    expect(prefs.builder_selected_versions).toEqual({
      Fourth_Definition_of_MI_2018: "V2",
      ECG_Emergency_Decision_Making: "V1",
    });
    expect(prefs.builder_enabled_sources).toEqual(["Fourth_Definition_of_MI_2018"]);
    expect(prefs.builder_user_prompt).toBe("");
    expect(prefs.builder_source_notes).toEqual({});
  });

  it("keeps Build Knowledge Base operator instructions", () => {
    const prefs = normalizeUiPreferences({
      builder_source_notes_ratio: 0.31,
      builder_user_prompt: "Prefer BookA over inherited nodes.",
      builder_source_notes: {
        BookA: { V1: "first edition", V2: "ex. 2023 update", "": "skip" },
        " ": { V1: "skip" },
        BookB: { V1: "   " },
      },
    });
    expect(prefs.builder_source_notes_ratio).toBeCloseTo(0.31);
    expect(prefs.builder_user_prompt).toBe("Prefer BookA over inherited nodes.");
    expect(prefs.builder_context_tokens).toBeNull();
    expect(prefs.builder_source_notes).toEqual({
      BookA: { V1: "first edition", V2: "ex. 2023 update" },
    });
  });

  it("keeps a token cap and treats anything else as the full window", () => {
    expect(parseContextTokens(524_288)).toBe(524_288);
    expect(parseContextTokens("786432")).toBe(786_432);
    expect(parseContextTokens("200,000")).toBeNull();
    expect(parseContextTokens(0)).toBeNull();
    expect(parseContextTokens(-1)).toBeNull();
    expect(parseContextTokens(1.5)).toBeNull();
    expect(parseContextTokens(true)).toBeNull();
    expect(parseContextTokens("nope")).toBeNull();
    expect(parseContextTokens(null)).toBeNull();
    expect(normalizeUiPreferences({ builder_context_tokens: 524_288 }).builder_context_tokens).toBe(524_288);
    expect(normalizeUiPreferences({ builder_context_tokens: 9_000_000 }).builder_context_tokens).toBe(9_000_000);
    expect(normalizeUiPreferences({ builder_context_tokens: 0 }).builder_context_tokens).toBeNull();
    expect(normalizeUiPreferences({}).builder_context_tokens).toBeNull();
    expect(normalizeUiPreferences({ reasoning_context_tokens: 524_288 }).reasoning_context_tokens).toBe(524_288);
    expect(normalizeUiPreferences({ reasoning_context_tokens: 9_000_000 }).reasoning_context_tokens).toBe(9_000_000);
    expect(normalizeUiPreferences({ reasoning_context_tokens: 0 }).reasoning_context_tokens).toBeNull();
    expect(normalizeUiPreferences({}).reasoning_context_tokens).toBeNull();
    expect(normalizeUiPreferences({ builder_context_tokens: 524_288 }).reasoning_context_tokens).toBeNull();
  });

  it("builds 256k ticks and hides the slider at or below one step", () => {
    // 128k, 200k, and 256k windows (both decimal and ×1024 readings) have no ticks.
    expect(contextTokenTicks(128_000)).toEqual([]);
    expect(contextTokenTicks(131_072)).toEqual([]);
    expect(contextTokenTicks(200_000)).toEqual([]);
    expect(contextTokenTicks(204_800)).toEqual([]);
    expect(contextTokenTicks(262_144)).toEqual([]);
    expect(contextTokenTicks(null)).toEqual([]);
    expect(contextTokenTicks(1_000_000)).toEqual([262_144, 524_288, 786_432, 1_000_000]);
    expect(contextTokenTicks(1_048_576)).toEqual([262_144, 524_288, 786_432, 1_048_576]);
    expect(contextTokenTicks(262_145)).toEqual([262_144, 262_145]);
    const million = contextTokenTicks(1_048_576);
    expect(contextTickIndex(million, null)).toBe(3);
    expect(contextTickIndex(million, 524_288)).toBe(1);
    expect(contextTickIndex(million, 9_000_000)).toBe(3);
    expect(contextTickIndex(contextTokenTicks(1_000_000), 300_000)).toBe(0);
  });

  it("keeps the Diagnose Patient picks ratio", () => {
    expect(normalizeUiPreferences({
      diagnose_picks_ratio: 0.37,
    }).diagnose_picks_ratio).toBeCloseTo(0.37);
  });

  it("keeps the Diagnose Patient column ratios", () => {
    const prefs = normalizeUiPreferences({
      diagnose_kb_ratio: 0.41,
      diagnose_signal_ratio: 0.29,
    });
    expect(prefs.diagnose_kb_ratio).toBeCloseTo(0.41);
    expect(prefs.diagnose_signal_ratio).toBeCloseTo(0.29);
  });

  it("loads diagnose_ontology_ratio into diagnose_kb_ratio", () => {
    const prefs = normalizeUiPreferences({
      diagnose_ontology_ratio: 0.41,
    });
    expect(prefs.diagnose_kb_ratio).toBeCloseTo(0.41);
    expect(prefs).not.toHaveProperty("diagnose_ontology_ratio");
  });

  it("ignores unknown Diagnose split keys and falls back to defaults", () => {
    expect(diagnosePaneRatios({ picks: 0, other: 0.9 })).toEqual({
      kb: DEFAULT_DIAGNOSE_KB_RATIO,
      signal: DEFAULT_DIAGNOSE_SIGNAL_RATIO,
    });
    expect(diagnosePaneRatios({ kb: 0.41, signal: 0.29, picks: 0 })).toEqual({
      kb: 0.41,
      signal: 0.29,
    });
    expect(diagnosePaneRatios({ left: 0.2, right: 0.3 })).toEqual({
      kb: 0.2,
      signal: 0.3,
    });
  });

  it("keeps the Diagnose Patient knowledge base, patient, and signal", () => {
    const prefs = normalizeUiPreferences({
      diagnose_graph_path: " run_x/Graph.graphml ",
      diagnose_patient_id: " demo ",
      diagnose_signal_id: " uploaded:demo/rec ",
    });
    expect(prefs.diagnose_graph_path).toBe("run_x/Graph.graphml");
    expect(prefs.diagnose_patient_id).toBe("demo");
    expect(prefs.diagnose_signal_id).toBe("uploaded:demo/rec");
    expect(normalizeUiPreferences({
      diagnose_graph_path: "  ",
      diagnose_patient_id: "  ",
      diagnose_signal_id: "  ",
    }).diagnose_graph_path).toBeUndefined();
  });

  it("keeps the extractor prompt pane ratio", () => {
    expect(normalizeUiPreferences({
      extractor_prompt_ratio: 0.42,
    }).extractor_prompt_ratio).toBeCloseTo(0.42);
  });

  it("keeps the last extractor source and version map", () => {
    const prefs = normalizeUiPreferences({
      extractor_selected_source: "Fourth_Definition_of_MI_2018",
      extractor_selected_versions: {
        Fourth_Definition_of_MI_2018: "V2",
        ECG_Emergency_Decision_Making: " V2 ",
        "": "V1",
        Skip: "",
      },
    });
    expect(prefs.extractor_selected_source).toBe("Fourth_Definition_of_MI_2018");
    expect(prefs.extractor_selected_versions).toEqual({
      Fourth_Definition_of_MI_2018: "V2",
      ECG_Emergency_Decision_Making: "V2",
    });
  });

  it("drops empty or invalid extractor version maps", () => {
    expect(normalizeUiPreferences({
      extractor_selected_source: "  ",
      extractor_selected_versions: "V2" as unknown as Record<string, string>,
    }).extractor_selected_source).toBeUndefined();
    expect(normalizeUiPreferences({
      extractor_selected_versions: "V2" as unknown as Record<string, string>,
    }).extractor_selected_versions).toBeUndefined();
  });
});

describe("graphSignalGridTemplate", () => {
  it("uses a zero row for the hidden pane", () => {
    expect(graphSignalGridTemplate(0)).toBe("0px 6px minmax(0, 1fr)");
    expect(graphSignalGridTemplate(1)).toBe("minmax(0, 1fr) 6px 0px");
  });
});

describe("snapColumnLayout", () => {
  it("hides the pane being squished when a split is dragged to an edge", () => {
    expect(snapColumnLayout(0.03, 0.2, "left")).toEqual({ left: 0, right: 0.2 });
    expect(snapColumnLayout(0.2, 0.03, "right")).toEqual({ left: 0.2, right: 0 });
    expect(snapColumnLayout(0.9, 0.2, "left")).toEqual({ left: 0.8, right: 0.2 });
  });

  it("snaps the dragged split onto the other split when the pane between them is within 8%", () => {
    expect(snapColumnLayout(0.74, 0.2, "left")).toEqual({ left: 0.8, right: 0.2 });
    expect(snapColumnLayout(0.2, 0.74, "right")).toEqual({ left: 0.2, right: 0.8 });
    expect(snapColumnLayout(0.7, 0.2, "left")).toEqual({ left: 0.7, right: 0.2 });
  });
});

describe("threePaneColumnTemplate", () => {
  it("keeps split tracks when a side pane is collapsed", () => {
    expect(threePaneColumnTemplate(0, 0.2)).toBe("0px 6px minmax(0, 0.8fr) 6px minmax(0, 0.2fr)");
    expect(threePaneColumnTemplate(0.2, 0)).toBe("minmax(0, 0.2fr) 6px minmax(0, 0.8fr) 6px 0px");
  });
});

describe("local UI preferences", () => {
  it("round-trips through localStorage", () => {
    window.localStorage.removeItem(UI_PREFERENCES_STORAGE_KEY);
    writeLocalUiPreferences(normalizeUiPreferences({
      graph_pane_height_ratio: 0.4,
      left_pane_width_ratio: 0.15,
      right_pane_width_ratio: 0.25,
      search_results_height_ratio: DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
      search_results_open_height_ratio: DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
      builder_context_tokens: null,
      reasoning_context_tokens: null,
    }));
    expect(readLocalUiPreferences()).toMatchObject({
      graph_pane_height_ratio: 0.4,
      left_pane_width_ratio: 0.15,
      right_pane_width_ratio: 0.25,
      search_results_height_ratio: 0.25,
      search_results_open_height_ratio: 0.25,
      reasoning_agent: false,
    });
  });

  it("round-trips last graph, signal, and delineation strategy", () => {
    window.localStorage.removeItem(UI_PREFERENCES_STORAGE_KEY);
    writeLocalUiPreferences(normalizeUiPreferences({
      graph_pane_height_ratio: 0.4,
      left_pane_width_ratio: 0.15,
      right_pane_width_ratio: 0.25,
      search_results_height_ratio: DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
      search_results_open_height_ratio: DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
      last_graph_path: "run_x/Graph.graphml",
      last_signal_id: "builtin:ptb_xl/00400_hr",
      last_delineation_strategy: "NeurokitDwt",
      builder_context_tokens: null,
      reasoning_context_tokens: null,
    }));
    expect(readLocalUiPreferences()).toMatchObject({
      last_graph_path: "run_x/Graph.graphml",
      last_signal_id: "builtin:ptb_xl/00400_hr",
      last_delineation_strategy: "NeurokitDwt",
      builder_left_ratio: 0.22,
    });
  });
});
