import type { BuilderCacheHit, BuilderWorker, SectionLedgerPayload, SectionVisit } from "../services/api";
import { parseSourceId } from "./sourceId";
import { compareWorkerIds } from "./workerSort";

export type ReadVisitSection = {
  index: number;
  title: string;
  source_id: string;
  write_count: number;
  writes: unknown[];
  read_count?: number;
};

export type ReadVisitFile = {
  file_name: string;
  version: string;
  sections: ReadVisitSection[];
};

export type WorkerSectionGroup = {
  section_id: string;
  file_name: string;
  version: string;
  index: number;
  title: string;
  workers: BuilderWorker[];
  cache_hits: BuilderCacheHit[];
  visits: SectionVisit[];
  revisit_count: number;
  ask_count: number;
};

const ASK_VISIT_KINDS = new Set(["first_ask", "re_ask", "revisit", "reopen"]);

export function workerSectionId(worker: BuilderWorker): string {
  return String(worker.section_id || worker.inputs?.section_id || "").trim();
}

export function sectionReadCount(group: WorkerSectionGroup | undefined): number {
  if (!group) {
    return 0;
  }
  const asks = group.ask_count || group.visits.filter((visit) => ASK_VISIT_KINDS.has(visit.kind)).length;
  if (asks > 0) {
    return asks;
  }
  return group.workers.length + group.cache_hits.length;
}

function groupKey(sectionId: string, parsed: ReturnType<typeof parseSourceId>): string {
  if (parsed) {
    return `${parsed.fileName}/${parsed.version}/${parsed.index}`;
  }
  return sectionId;
}

function emptyGroup(sectionId: string, parsed: ReturnType<typeof parseSourceId>, title = ""): WorkerSectionGroup {
  return {
    section_id: sectionId,
    file_name: parsed?.fileName || "",
    version: parsed?.version || "",
    index: parsed?.index ?? -1,
    title,
    workers: [],
    cache_hits: [],
    visits: [],
    revisit_count: 0,
    ask_count: 0,
  };
}

function compareSectionGroups(left: WorkerSectionGroup, right: WorkerSectionGroup): number {
  const file = left.file_name.localeCompare(right.file_name, undefined, { sensitivity: "base" });
  if (file) {
    return file;
  }
  const version = left.version.localeCompare(right.version, undefined, { sensitivity: "base" });
  if (version) {
    return version;
  }
  if (left.index !== right.index) {
    return left.index - right.index;
  }
  return left.section_id.localeCompare(right.section_id);
}

/** Group worker runs and cache hits by the source section they read. */
export function groupWorkersBySection(
  workers: BuilderWorker[],
  cacheHits: BuilderCacheHit[] = [],
  ledger?: SectionLedgerPayload | null,
): WorkerSectionGroup[] {
  const groups: WorkerSectionGroup[] = [];
  const indexFor = new Map<string, number>();

  function ensure(sectionId: string, title = ""): WorkerSectionGroup | null {
    const id = sectionId.trim();
    if (!id) {
      return null;
    }
    const parsed = parseSourceId(id);
    const key = groupKey(id, parsed);
    const existing = indexFor.get(key);
    if (existing != null) {
      const group = groups[existing];
      if (title && !group.title) {
        group.title = title;
      }
      if (!group.section_id) {
        group.section_id = id;
      }
      return group;
    }
    indexFor.set(key, groups.length);
    const group = emptyGroup(id, parsed, title);
    groups.push(group);
    return group;
  }

  for (const worker of workers) {
    const group = ensure(workerSectionId(worker), worker.inputs?.section_title || worker.label || "");
    group?.workers.push(worker);
  }
  for (const hit of cacheHits) {
    const group = ensure(String(hit.section_id || "").trim(), hit.inputs?.section_title || hit.question || "");
    group?.cache_hits.push(hit);
  }
  const ledgerSections = ledger?.sections ?? {};
  for (const [sectionId, entry] of Object.entries(ledgerSections)) {
    const visits = Array.isArray(entry?.visits) ? entry.visits : [];
    const group = ensure(sectionId);
    if (!group) {
      continue;
    }
    group.visits = visits;
    group.revisit_count = Number(entry?.revisit_count || 0);
    group.ask_count = Number(entry?.ask_count || 0);
  }

  groups.sort(compareSectionGroups);
  for (const group of groups) {
    group.workers.sort((left, right) => (
      left.checkpoint_index - right.checkpoint_index
      || left.turn - right.turn
      || compareWorkerIds(left.id, right.id)
    ));
    group.cache_hits.sort((left, right) => (
      left.checkpoint_index - right.checkpoint_index
      || left.turn - right.turn
      || left.section_id.localeCompare(right.section_id)
    ));
  }
  return groups;
}

function sectionIdentity(file: ReadVisitFile, section: ReadVisitSection): string {
  return section.source_id || `${file.file_name}/${file.version}/${section.index}`;
}

/**
 * Overlay read counts from worker/cache-hit groups onto the write-heatmap
 * catalog, adding extra sections that were read but never written.
 */
export function withReadCounts(
  files: ReadVisitFile[],
  groups: WorkerSectionGroup[],
): ReadVisitFile[] {
  const countById = new Map<string, number>();
  for (const group of groups) {
    const count = sectionReadCount(group);
    countById.set(group.section_id, count);
    const parsed = parseSourceId(group.section_id);
    if (parsed) {
      const canonical = `${parsed.fileName}/${parsed.version}/${parsed.index}`;
      if (canonical !== group.section_id) {
        countById.set(canonical, count);
      }
    }
  }

  const seen = new Set<string>();
  const result: ReadVisitFile[] = files.map((file) => ({
    ...file,
    sections: file.sections.map((section) => {
      const id = sectionIdentity(file, section);
      seen.add(id);
      const parsed = parseSourceId(id);
      if (parsed) {
        seen.add(`${parsed.fileName}/${parsed.version}/${parsed.index}`);
      }
      return {
        ...section,
        read_count: countById.get(id) ?? (parsed ? countById.get(`${parsed.fileName}/${parsed.version}/${parsed.index}`) : undefined) ?? 0,
      };
    }),
  }));

  const extras = groups.filter((group) => {
    const parsed = parseSourceId(group.section_id);
    const canonical = parsed ? `${parsed.fileName}/${parsed.version}/${parsed.index}` : group.section_id;
    return !seen.has(group.section_id) && !seen.has(canonical);
  });
  for (const group of extras) {
    const fileName = group.file_name || "unknown";
    const version = group.version || "";
    let file = result.find((row) => row.file_name === fileName && row.version === version);
    if (!file) {
      file = { file_name: fileName, version, sections: [] };
      result.push(file);
    }
    file.sections.push({
      index: group.index >= 0 ? group.index : file.sections.length,
      title: group.title,
      source_id: group.section_id,
      write_count: 0,
      writes: [],
      read_count: sectionReadCount(group),
    });
  }
  return result;
}

export function groupsBySectionId(groups: WorkerSectionGroup[]): Map<string, WorkerSectionGroup> {
  const map = new Map<string, WorkerSectionGroup>();
  for (const group of groups) {
    map.set(group.section_id, group);
    const parsed = parseSourceId(group.section_id);
    if (parsed) {
      map.set(`${parsed.fileName}/${parsed.version}/${parsed.index}`, group);
    }
  }
  return map;
}
