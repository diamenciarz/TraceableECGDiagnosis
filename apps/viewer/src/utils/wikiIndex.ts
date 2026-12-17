import type { CaseSessionStageName, CaseStageRow } from "../utils/caseSession";
import { stageIsReady } from "../utils/caseSession";
import {
  isWikiPanelKind,
  WIKI_PANEL_CATEGORY,
  wikiPanelRootTarget,
  wikiPanelSpec,
  type WikiPanelKind,
  type WikiTarget,
} from "../components/wiki/wikiTabs";

export type WikiIndexEntry = {
  type: string;
  id: string;
  title: string;
  aliases: string[];
  status: "ready" | "pending";
  stage?: string;
};

export type WikiIndexCategory = {
  type: string;
  label: string;
  count: number;
};

/** Chip/filter key for offered wiki panels grouped under one category. */
export const WIKI_INDEX_PANELS_CHIP_TYPE = "panels";

export const WIKI_INDEX_TYPE_LABEL: Record<string, string> = {
  diagnosis: "Diagnosis",
  rule: "Rule",
  feature: "Feature",
  patient: "Patient",
  document: "Document",
  source: "Source",
  signal: "Signal",
  graph: "Graph",
  section: "Section",
  panels: "Panels",
  patient_context: "Patient context",
  mapping_review: "Mapping review",
  signal_context: "Signal context",
};

/** Interface wiki index categories appear first on the Index tab. */
export const WIKI_INDEX_INTERFACE_CATEGORY_ORDER: readonly string[] = [
  WIKI_INDEX_TYPE_LABEL.panels,
  WIKI_INDEX_TYPE_LABEL.patient_context,
  WIKI_INDEX_TYPE_LABEL.signal_context,
];

export function wikiIndexEntryKey(entry: WikiIndexEntry): string {
  return `${entry.type}:${entry.id}`;
}

export function wikiIndexTypeLabel(pageType: string): string {
  const key = String(pageType || "").trim();
  return WIKI_INDEX_TYPE_LABEL[key] ?? key.replace(/_/g, " ");
}

export function wikiIndexChipLabel(chipType: string): string {
  if (chipType === WIKI_INDEX_PANELS_CHIP_TYPE) {
    return WIKI_PANEL_CATEGORY;
  }
  return wikiIndexTypeLabel(chipType);
}

export function wikiIndexEntryChipType(entry: WikiIndexEntry): string {
  if (isWikiPanelKind(entry.type)) {
    const root = wikiPanelRootTarget(entry.type);
    if (entry.id === root.id) {
      return WIKI_INDEX_PANELS_CHIP_TYPE;
    }
  }
  return entry.type;
}

export function wikiEntryReady(
  entry: WikiIndexEntry,
  stages: Record<string, CaseStageRow> | undefined,
): boolean {
  if (entry.status === "ready" || !entry.stage) {
    return true;
  }
  if (!stages) {
    return false;
  }
  return stageIsReady(stages, entry.stage as CaseSessionStageName);
}

export function applyWikiIndexStages(
  entries: WikiIndexEntry[],
  stages: Record<string, CaseStageRow> | undefined,
): WikiIndexEntry[] {
  if (!stages) {
    return entries;
  }
  return entries.map((entry) => {
    if (!entry.stage) {
      return entry;
    }
    if (wikiEntryReady(entry, stages)) {
      return { ...entry, status: "ready", stage: undefined };
    }
    return { ...entry, status: "pending", stage: entry.stage };
  });
}

export function wikiIndexMatchesQuery(entry: WikiIndexEntry, query: string): boolean {
  const needle = query.trim().toLowerCase();
  if (!needle) {
    return true;
  }
  const fields = [entry.title, entry.id, ...entry.aliases];
  return fields.some((field) => field.toLowerCase().includes(needle));
}

function wikiIndexChipSortKey(chipType: string): [number, string] {
  return wikiIndexCategorySortKey(wikiIndexChipLabel(chipType));
}

export function wikiIndexCategories(
  entries: WikiIndexEntry[],
  query: string,
): WikiIndexCategory[] {
  const filtered = entries.filter((entry) => wikiIndexMatchesQuery(entry, query));
  const counts = new Map<string, number>();
  for (const entry of filtered) {
    const chipType = wikiIndexEntryChipType(entry);
    counts.set(chipType, (counts.get(chipType) ?? 0) + 1);
  }
  const chipTypes = [...new Set(entries.map((entry) => wikiIndexEntryChipType(entry)))].sort(
    (left, right) => {
      const [leftRank, leftLabel] = wikiIndexChipSortKey(left);
      const [rightRank, rightLabel] = wikiIndexChipSortKey(right);
      if (leftRank !== rightRank) {
        return leftRank - rightRank;
      }
      return leftLabel.localeCompare(rightLabel);
    },
  );
  return chipTypes.map((type) => ({
    type,
    label: wikiIndexChipLabel(type),
    count: counts.get(type) ?? 0,
  }));
}

export function wikiIndexVisibleEntries(
  entries: WikiIndexEntry[],
  query: string,
  activeChipType: string | null,
): WikiIndexEntry[] {
  return entries
    .filter((entry) => wikiIndexMatchesQuery(entry, query))
    .filter((entry) => !activeChipType || wikiIndexEntryChipType(entry) === activeChipType)
    .sort((left, right) => left.title.localeCompare(right.title, undefined, { sensitivity: "base" }));
}

/** Entries under one index category after applying the filter box (not the active category chip). */
export function categoryChildren(
  category: WikiIndexCategory,
  entries: WikiIndexEntry[],
  query: string,
): WikiIndexEntry[] {
  return entries
    .filter((entry) => wikiIndexMatchesQuery(entry, query))
    .filter((entry) => wikiIndexEntryChipType(entry) === category.type)
    .sort((left, right) => left.title.localeCompare(right.title, undefined, { sensitivity: "base" }));
}

export type WikiIndexQueryResult = {
  visible: WikiIndexEntry[];
  categories: WikiIndexCategory[];
  matchCount: number;
  grouped: Array<{ category: string; entries: WikiIndexEntry[] }>;
};

/** Single search/filter path for the header search box and Index panel. */
export function wikiIndexQuery(
  entries: WikiIndexEntry[],
  query: string,
  activeChipType: string | null,
): WikiIndexQueryResult {
  const matchCount = entries.filter((entry) => wikiIndexMatchesQuery(entry, query)).length;
  const visible = wikiIndexVisibleEntries(entries, query, activeChipType);
  const categories = wikiIndexCategories(entries, query);
  const grouped = wikiIndexGroupedByCategory(entries, query, activeChipType);
  return { visible, categories, matchCount, grouped };
}

export function wikiIndexEntryCategory(entry: WikiIndexEntry): string {
  if (isWikiPanelKind(entry.type)) {
    const root = wikiPanelRootTarget(entry.type);
    if (entry.id === root.id) {
      return WIKI_PANEL_CATEGORY;
    }
  }
  return wikiIndexTypeLabel(entry.type);
}

export function wikiIndexCategorySortKey(category: string): [number, string] {
  const order = WIKI_INDEX_INTERFACE_CATEGORY_ORDER.indexOf(category);
  const rank = order >= 0 ? order : WIKI_INDEX_INTERFACE_CATEGORY_ORDER.length;
  return [rank, category.toLowerCase()];
}

export function wikiIndexGroupedByCategory(
  entries: WikiIndexEntry[],
  query: string,
  activeChipType: string | null,
): Array<{ category: string; entries: WikiIndexEntry[] }> {
  const visible = wikiIndexVisibleEntries(entries, query, activeChipType);
  const groups = new Map<string, WikiIndexEntry[]>();
  for (const entry of visible) {
    const category = wikiIndexEntryCategory(entry);
    const bucket = groups.get(category);
    if (bucket) {
      bucket.push(entry);
    } else {
      groups.set(category, [entry]);
    }
  }
  return [...groups.entries()]
    .sort(([left], [right]) => {
      const [leftRank, leftLabel] = wikiIndexCategorySortKey(left);
      const [rightRank, rightLabel] = wikiIndexCategorySortKey(right);
      if (leftRank !== rightRank) {
        return leftRank - rightRank;
      }
      return leftLabel.localeCompare(rightLabel);
    })
    .map(([category, groupedEntries]) => ({ category, entries: groupedEntries }));
}

export function wikiPanelIndexAliases(kind: WikiPanelKind): string[] {
  const spec = wikiPanelSpec(kind);
  const raw = [kind.replace(/_/g, " "), spec.title.toLowerCase()];
  const seen = new Set<string>();
  const aliases: string[] = [];
  for (const item of raw) {
    const trimmed = item.trim();
    if (!trimmed) {
      continue;
    }
    const key = trimmed.toLowerCase();
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    aliases.push(trimmed);
  }
  return aliases;
}

export function wikiPanelIndexEntry(kind: WikiPanelKind): WikiIndexEntry {
  const spec = wikiPanelSpec(kind);
  const root = wikiPanelRootTarget(kind);
  return {
    type: kind,
    id: root.id,
    title: spec.title,
    aliases: wikiPanelIndexAliases(kind),
    status: "ready",
    stage: spec.requiredStage,
  };
}

export function mergeWikiPanelIndexEntries(
  entries: WikiIndexEntry[],
  offered: ReadonlySet<WikiPanelKind>,
): WikiIndexEntry[] {
  const serverByKey = new Map(entries.map((entry) => [wikiIndexEntryKey(entry), entry]));
  const panelEntries = [...offered]
    .sort((left, right) => wikiPanelSpec(left).title.localeCompare(wikiPanelSpec(right).title))
    .map((kind) => {
      const panel = wikiPanelIndexEntry(kind);
      const server = serverByKey.get(wikiIndexEntryKey(panel));
      if (!server) {
        return panel;
      }
      return {
        ...panel,
        status: server.status,
        ...(server.stage ? { stage: server.stage } : {}),
      };
    });
  const panelKeys = new Set(panelEntries.map((entry) => wikiIndexEntryKey(entry)));
  const serverRows = entries.filter((entry) => !panelKeys.has(wikiIndexEntryKey(entry)));
  return [...panelEntries, ...serverRows];
}

export function wikiIndexEntryTarget(entry: WikiIndexEntry): WikiTarget {
  if (isWikiPanelKind(entry.type)) {
    const root = wikiPanelRootTarget(entry.type);
    if (entry.id === root.id) {
      return root;
    }
  }
  return { type: entry.type, id: entry.id, label: entry.title };
}

export function wikiIndexOpenIndexTarget(): WikiTarget {
  return wikiPanelRootTarget("index");
}
