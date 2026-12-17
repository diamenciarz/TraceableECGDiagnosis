import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type Ref } from "react";

import { FoldAllButtons } from "../FoldAllButtons";
import { FoldTriangle } from "../FoldTriangle";
import { placePanelTooltip } from "./RunCostPanel";
import { SectionIdLink } from "../SectionIdLink";
import { useOpenSection } from "../../context/SectionLinkContext";
import type { BuilderCacheHit, BuilderSubagents, BuilderWorker, SectionLedgerPayload, SectionVisit } from "../../services/api";
import {
  groupWorkersBySection,
  groupsBySectionId,
  sectionReadCount,
  withReadCounts,
  type WorkerSectionGroup,
} from "../../utils/sectionReads";
import { sameFoldSet, useFoldState } from "../../hooks/useFoldState";
import { CacheHitMarker, WorkerCard, type FoldApi } from "./SubagentsPanel";

export type SectionWrite = {
  event_id?: string;
  op?: string;
  at?: string;
  node_name: string;
  formula?: string;
  text?: string;
  thoughts?: string;
  description?: string;
};

export type VisitSection = {
  index: number;
  title: string;
  source_id: string;
  write_count: number;
  writes: SectionWrite[];
  read_count?: number;
};

export type VisitFile = {
  file_name: string;
  version: string;
  sections: VisitSection[];
};

export type VisitSourceGroup = {
  file_name: string;
  versions: VisitFile[];
};

export function groupVisitFiles(files: VisitFile[]): VisitSourceGroup[] {
  const groups: VisitSourceGroup[] = [];
  const index = new Map<string, number>();
  for (const file of files) {
    const name = file.file_name || "";
    const existing = index.get(name);
    if (existing === undefined) {
      index.set(name, groups.length);
      groups.push({ file_name: name, versions: [file] });
    } else {
      groups[existing].versions.push(file);
    }
  }
  return groups;
}

function sectionPath(file: VisitFile, section: VisitSection): string {
  const filename = (file.file_name || "").trim();
  const version = (file.version || "").trim();
  const parts = [filename, version, String(section.index)].filter((part) => part.length > 0);
  return `path:${parts.join("/")}`;
}

function writeCount(section: VisitSection): number {
  if (section.writes?.length) {
    return section.writes.length;
  }
  return section.write_count || 0;
}

function cellColor(count: number, maxCount: number, tone: "write" | "read"): string {
  if (count <= 0) {
    return "rgba(255, 255, 255, 0.08)";
  }
  const peak = Math.max(maxCount, 1);
  const t = Math.min(1, Math.log(1 + count) / Math.log(1 + peak));
  if (tone === "read") {
    const r = Math.round(40 + t * 50);
    const g = Math.round(90 + t * 110);
    const b = Math.round(130 + t * 125);
    return `rgb(${r}, ${g}, ${b})`;
  }
  const r = Math.round(90 + t * 153);
  const g = Math.round(80 + t * 127);
  const b = Math.round(40 + t * 81);
  return `rgb(${r}, ${g}, ${b})`;
}

function sectionId(file: VisitFile, section: VisitSection): string {
  return section.source_id || `${file.file_name}/${file.version}/${section.index}`;
}

function sectionLabel(section: VisitSection): string {
  return section.title || section.source_id || `Section ${section.index}`;
}

function writeLabel(count: number): string {
  return count === 1 ? "1 write" : `${count} writes`;
}

function readCountOf(section: VisitSection): number {
  return section.read_count || 0;
}

function readLabel(count: number): string {
  return count === 1 ? "1 read" : `${count} reads`;
}

function versionKey(file: VisitFile): string {
  return `${file.file_name}/${file.version}`;
}

type PanelBox = { left: number; top: number; right: number; bottom: number };

type CellHover = {
  label: string;
  countLabel: string;
  cursorX: number;
  cursorY: number;
  x: number;
  y: number;
  panel: PanelBox;
};

function defaultRowKey(file: VisitFile): string {
  return (file.version || file.file_name || "").trim();
}

export function VisitHeatmap({
  files,
  onSelect,
  onRowSelect,
  selectedRowKey = null,
  rowKey = defaultRowKey,
  title = "Write heatmap",
  testId = "builder-visit-heatmap",
  sourceTestId = (name: string) => `builder-visit-heatmap-source-${name}`,
  cellTestId = (id: string) => `builder-visit-cell-${id}`,
  countOf = writeCount,
  formatCount = writeLabel,
  tone = "write",
  activeClass = "has-writes",
  cellClassName,
  rowLedgerStatusClass,
}: {
  files: VisitFile[] | null | undefined;
  onSelect?: (file: VisitFile, section: VisitSection) => void;
  onRowSelect?: (file: VisitFile) => void;
  selectedRowKey?: string | null;
  rowKey?: (file: VisitFile) => string;
  title?: string;
  testId?: string;
  sourceTestId?: (name: string) => string;
  cellTestId?: (id: string) => string;
  countOf?: (section: VisitSection) => number;
  formatCount?: (count: number) => string;
  tone?: "write" | "read";
  activeClass?: string;
  cellClassName?: (count: number) => string;
  rowLedgerStatusClass?: string;
}) {
  const tipRef = useRef<HTMLDivElement | null>(null);
  const [hover, setHover] = useState<CellHover | null>(null);
  const groups = groupVisitFiles(files ?? []);

  useLayoutEffect(() => {
    if (!hover || !tipRef.current) {
      return;
    }
    const tip = tipRef.current.getBoundingClientRect();
    if (tip.width <= 0 || tip.height <= 0) {
      return;
    }
    const next = placePanelTooltip(hover.cursorX, hover.cursorY, tip.width, tip.height, hover.panel);
    if (Math.abs(next.x - hover.x) > 0.5 || Math.abs(next.y - hover.y) > 0.5) {
      setHover({ ...hover, ...next });
    }
  }, [hover]);

  if (groups.length === 0) {
    return null;
  }
  const maxCount = Math.max(
    0,
    ...groups.flatMap((group) => (
      group.versions.flatMap((file) => file.sections.map((section) => countOf(section)))
    )),
  );

  function moveTip(
    section: VisitSection,
    count: number,
    event: { currentTarget: Element; clientX: number; clientY: number },
  ) {
    const box = event.currentTarget.closest(".kb-builder-right")?.getBoundingClientRect();
    const panel = box
      ? { left: box.left, top: box.top, right: box.right, bottom: box.bottom }
      : { left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight };
    const next = placePanelTooltip(event.clientX, event.clientY, 0, 0, panel);
    setHover({
      label: sectionLabel(section),
      countLabel: formatCount(count),
      cursorX: event.clientX,
      cursorY: event.clientY,
      x: next.x,
      y: next.y,
      panel,
    });
  }

  return (
    <div className="builder-visit-heatmap" data-testid={testId}>
      {title ? <strong>{title}</strong> : null}
      {groups.map((group) => (
        <div
          key={group.file_name}
          className="builder-visit-heatmap-source"
          data-testid={sourceTestId(group.file_name)}
        >
          {onRowSelect && group.versions.length === 1 ? (
            <button
              type="button"
              className={`builder-visit-heatmap-name${rowLedgerStatusClass ? ` ${rowLedgerStatusClass}` : ""}`.trim()}
              data-testid={`${testId}-row-${rowKey(group.versions[0])}`}
              onClick={() => onRowSelect(group.versions[0])}
            >
              {group.file_name}
            </button>
          ) : (
            <div className="builder-visit-heatmap-name">{group.file_name}</div>
          )}
          {group.versions.map((file) => {
            const active = Boolean(selectedRowKey && rowKey(file) === selectedRowKey);
            return (
            <div
              key={versionKey(file)}
              className={`builder-visit-heatmap-file${active ? " is-selected" : ""}`}
            >
              {file.version ? (
                onRowSelect ? (
                  <button
                    type="button"
                    className="builder-visit-heatmap-version"
                    data-testid={`${testId}-row-${rowKey(file)}`}
                    onClick={() => onRowSelect(file)}
                  >
                    {file.version}
                  </button>
                ) : (
                  <div className="builder-visit-heatmap-version">{file.version}</div>
                )
              ) : null}
              <div className="builder-visit-heatmap-cells">
                {file.sections.map((section) => {
                  const count = countOf(section);
                  const id = sectionId(file, section);
                  const levelClass = cellClassName?.(count) ?? "";
                  return (
                    <button
                      key={id}
                      type="button"
                      className={`builder-visit-heatmap-cell${count > 0 ? ` ${activeClass}` : ""}${levelClass ? ` ${levelClass}` : ""}`}
                      style={cellClassName ? undefined : { background: cellColor(count, maxCount, tone) }}
                      data-thoughts={count}
                      data-testid={cellTestId(id)}
                      aria-label={`${sectionLabel(section)}, ${formatCount(count)}`}
                      onMouseEnter={(event) => moveTip(section, count, event)}
                      onMouseMove={(event) => moveTip(section, count, event)}
                      onMouseLeave={() => setHover(null)}
                      onClick={() => {
                        onRowSelect?.(file);
                        onSelect?.(file, section);
                      }}
                    />
                  );
                })}
              </div>
            </div>
            );
          })}
        </div>
      ))}
      {hover ? (
        <div
          ref={tipRef}
          className="builder-visit-heatmap-tooltip"
          role="tooltip"
          data-testid="builder-visit-heatmap-tooltip"
          style={{
            left: hover.x,
            top: hover.y,
            maxWidth: Math.max(80, hover.panel.right - hover.panel.left - 16),
          }}
        >
          <p>{hover.label}</p>
          <p>{hover.countLabel}</p>
        </div>
      ) : null}
    </div>
  );
}

function CoverageFolder({
  label,
  meta,
  testId,
  open,
  onToggle,
  children,
}: {
  label: string;
  meta?: string;
  testId: string;
  open: boolean;
  onToggle: (shiftKey: boolean) => void;
  children: ReactNode;
}) {
  return (
    <article className="builder-section-thought">
      <button
        type="button"
        className="builder-section-thought-header"
        title="Shift+click to fold or unfold all nested children"
        onClick={(event) => onToggle(event.shiftKey)}
        aria-expanded={open}
        data-testid={testId}
      >
        <span className="fold-toggle kb-builder-event-fold" aria-hidden="true">
          <FoldTriangle expanded={open} />
        </span>
        <span className="builder-section-thought-title">{label}</span>
        {meta ? <span className="builder-section-thought-meta">{meta}</span> : null}
      </button>
      {open ? <div className="builder-coverage-children">{children}</div> : null}
    </article>
  );
}

function formulaOrText(write: SectionWrite): string {
  return (write.formula || write.text || "").trim();
}

function SectionWriteRow({
  write,
  testId,
  open,
  onToggle,
}: {
  write: SectionWrite;
  testId: string;
  open: boolean;
  onToggle: (shiftKey: boolean) => void;
}) {
  const label = write.node_name || write.op || "write";
  const value = formulaOrText(write);
  return (
    <article className="builder-section-thought">
      <button
        type="button"
        className="builder-section-thought-header"
        title="Shift+click to fold or unfold all nested children"
        onClick={(event) => onToggle(event.shiftKey)}
        aria-expanded={open}
        data-testid={testId}
      >
        <span className="fold-toggle kb-builder-event-fold" aria-hidden="true">
          <FoldTriangle expanded={open} />
        </span>
        <span className="builder-section-thought-title">{label}</span>
        {write.op ? <span className="builder-section-thought-meta">{write.op}</span> : null}
      </button>
      {open ? (
        <div className="builder-section-thought-body">
          <p className="builder-section-thought-text">
            <strong>node_name</strong>
            {" "}
            {write.node_name || "—"}
          </p>
          {value ? (
            <p className="builder-section-thought-text">
              <strong>{write.formula ? "formula" : "text"}</strong>
              {" "}
              {value}
            </p>
          ) : null}
          {write.thoughts ? (
            <p className="builder-section-thought-text">
              <strong>thoughts</strong>
              {" "}
              {write.thoughts}
            </p>
          ) : null}
          {write.description ? (
            <p className="builder-section-thought-text">
              <strong>description</strong>
              {" "}
              {write.description}
            </p>
          ) : null}
        </div>
      ) : null}
    </article>
  );
}

function writeFoldId(sectionId: string, index: number): string {
  return `write:${sectionId}:${index}`;
}

function SectionThoughtRow({
  file,
  section,
  open,
  onToggle,
  resetKey,
  buttonRef,
  writeOpen,
  onToggleWrite,
}: {
  file: VisitFile;
  section: VisitSection;
  open: boolean;
  onToggle: (shiftKey: boolean) => void;
  resetKey: number | string;
  buttonRef?: Ref<HTMLButtonElement>;
  writeOpen: (id: string) => boolean;
  onToggleWrite: (id: string, shiftKey: boolean) => void;
}) {
  const writes = section.writes ?? [];
  const label = sectionLabel(section);
  const count = writes.length || writeCount(section);
  const path = sectionPath(file, section);
  return (
    <article className="builder-section-thought">
      <button
        type="button"
        ref={buttonRef}
        className="builder-section-thought-header"
        title="Shift+click to fold or unfold all nested children"
        onClick={(event) => onToggle(event.shiftKey)}
        aria-expanded={open}
        data-testid={`builder-section-thought-${section.source_id}`}
      >
        <span className="fold-toggle kb-builder-event-fold" aria-hidden="true">
          <FoldTriangle expanded={open} />
        </span>
        <span className="builder-section-thought-title">{label}</span>
        <span className="builder-section-thought-meta">{count}</span>
      </button>
      {open ? (
        <div className="builder-section-thought-body" key={resetKey}>
          {path ? (
            <p
              className="builder-section-thought-path"
              data-testid={`builder-section-path-${section.source_id}`}
            >
              {path}
            </p>
          ) : null}
          {writes.length === 0 ? (
            <p className="kb-builder-progress-note">No details</p>
          ) : (
            writes.map((write, index) => (
              <SectionWriteRow
                key={`${section.source_id}-${write.event_id || write.node_name}-${index}`}
                write={write}
                testId={`builder-section-write-${section.source_id}-${index}`}
                open={writeOpen(writeFoldId(sectionId(file, section), index))}
                onToggle={(shiftKey) => onToggleWrite(writeFoldId(sectionId(file, section), index), shiftKey)}
              />
            ))
          )}
        </div>
      ) : null}
    </article>
  );
}

function toggleFlag(
  current: Record<string, boolean>,
  key: string,
  fallback: boolean,
): Record<string, boolean> {
  const open = Object.hasOwn(current, key) ? current[key] : fallback;
  return { ...current, [key]: !open };
}

function assignFlags(
  current: Record<string, boolean>,
  keys: Iterable<string>,
  open: boolean,
): Record<string, boolean> {
  const next = { ...current };
  for (const key of keys) {
    next[key] = open;
  }
  return next;
}

function readSourceFoldId(name: string): string {
  return `read-source:${name}`;
}

function readVersionFoldId(key: string): string {
  return `read-version:${key}`;
}

function readSectionFoldId(id: string): string {
  return `read-section:${id}`;
}

function readWorkerFoldId(id: string): string {
  return `worker:${id}`;
}

function readCacheFoldId(hit: WorkerSectionGroup["cache_hits"][number], index: number): string {
  return `cache-inputs:${hit.section_id}:${hit.turn}:${index}`;
}

function allReadFoldIds(
  groups: Array<{
    file_name: string;
    versions: Array<{ file: VisitFile; sections: VisitSection[] }>;
  }>,
  groupsById: Map<string, WorkerSectionGroup>,
): string[] {
  const ids: string[] = [];
  for (const group of groups) {
    ids.push(readSourceFoldId(group.file_name));
    for (const row of group.versions) {
      ids.push(readVersionFoldId(versionKey(row.file)));
      for (const section of row.sections) {
        const id = sectionId(row.file, section);
        ids.push(readSectionFoldId(id));
        const reads = groupsById.get(id);
        for (const worker of reads?.workers ?? []) {
          ids.push(readWorkerFoldId(worker.id));
        }
        (reads?.cache_hits ?? []).forEach((hit, index) => {
          ids.push(readCacheFoldId(hit, index));
        });
      }
    }
  }
  return ids;
}

function SectionReadsList({
  files,
  groupsById,
  focusId,
  focusToken,
}: {
  files: VisitFile[];
  groupsById: Map<string, WorkerSectionGroup>;
  focusId: string | null;
  focusToken: number;
}) {
  const visible = useMemo(() => (
    groupVisitFiles(files).map((group) => ({
      ...group,
      versions: group.versions
        .map((file) => ({
          file,
          sections: file.sections.filter((section) => (
            readCountOf(section) > 0 || sectionId(file, section) === focusId
          )),
        }))
        .filter((row) => row.sections.length > 0),
    })).filter((group) => group.versions.length > 0)
  ), [files, focusId]);
  const { isOpen, toggle, foldAll, unfoldAll, setOpenIds } = useFoldState(() => (
    visible.flatMap((group) => [
      readSourceFoldId(group.file_name),
      ...group.versions.map((row) => readVersionFoldId(versionKey(row.file))),
    ])
  ));
  const focusButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!focusId) {
      return;
    }
    let fileName = "";
    let file: VisitFile | null = null;
    for (const group of visible) {
      for (const row of group.versions) {
        if (row.sections.some((section) => sectionId(row.file, section) === focusId)) {
          fileName = group.file_name;
          file = row.file;
          break;
        }
      }
      if (file) {
        break;
      }
    }
    if (!file) {
      return;
    }
    const sourceId = readSourceFoldId(fileName);
    const versionId = readVersionFoldId(versionKey(file));
    const sectionFold = readSectionFoldId(focusId);
    setOpenIds((current) => {
      const next = new Set([sourceId, versionId, sectionFold]);
      return sameFoldSet(current, next) ? current : next;
    });
  }, [focusId, focusToken, setOpenIds, visible]);

  useEffect(() => {
    const node = focusButtonRef.current;
    if (!focusId || !node || typeof node.scrollIntoView !== "function") {
      return;
    }
    node.scrollIntoView({ block: "nearest" });
  }, [focusId, focusToken]);

  useEffect(() => {
    if (focusId) {
      return;
    }
    const defaults = visible.flatMap((group) => [
      readSourceFoldId(group.file_name),
      ...group.versions.map((row) => readVersionFoldId(versionKey(row.file))),
    ]);
    setOpenIds((current) => {
      const next = new Set(current);
      for (const id of defaults) {
        next.add(id);
      }
      return sameFoldSet(current, next) ? current : next;
    });
  }, [focusId, setOpenIds, visible]);

  const folds: FoldApi = {
    isOpen,
    toggle: (id, shiftKey) => toggle(id, { recursive: shiftKey }),
  };

  return (
    <div className="builder-section-thoughts" data-testid="builder-section-reads">
      <div className="builder-section-thoughts-heading">
        <strong>Section reads</strong>
        {visible.length > 0 ? (
          <FoldAllButtons
            onFoldAll={foldAll}
            onUnfoldAll={() => unfoldAll(allReadFoldIds(visible, groupsById))}
            foldTestId="builder-reads-fold-all"
            unfoldTestId="builder-reads-unfold-all"
          />
        ) : null}
      </div>
      {visible.length === 0 ? (
        <p className="kb-builder-progress-note">No section reads yet.</p>
      ) : (
        visible.map((group) => {
          const sourceCount = group.versions.reduce(
            (total, row) => total + row.sections.reduce((sum, section) => sum + readCountOf(section), 0),
            0,
          );
          return (
            <CoverageFolder
              key={group.file_name}
              testId={`builder-reads-source-${group.file_name}`}
              label={group.file_name}
              meta={String(sourceCount)}
              open={isOpen(readSourceFoldId(group.file_name))}
              onToggle={(shiftKey) => {
                const id = readSourceFoldId(group.file_name);
                const extras = shiftKey
                  ? allReadFoldIds([group], groupsById).filter((item) => item !== id)
                  : [];
                toggle(id, { recursive: extras.length > 0, descendants: extras });
              }}
            >
              {group.versions.map(({ file, sections }) => {
                const versionCount = sections.reduce((sum, section) => sum + readCountOf(section), 0);
                const key = versionKey(file);
                return (
                  <CoverageFolder
                    key={key}
                    testId={`builder-reads-version-${file.file_name}/${file.version}`}
                    label={file.version || "version"}
                    meta={String(versionCount)}
                    open={isOpen(readVersionFoldId(key))}
                    onToggle={(shiftKey) => {
                      const id = readVersionFoldId(key);
                      const extras = shiftKey
                        ? allReadFoldIds([{ file_name: group.file_name, versions: [{ file, sections }] }], groupsById)
                          .filter((item) => item !== readSourceFoldId(group.file_name) && item !== id)
                        : [];
                      toggle(id, { recursive: extras.length > 0, descendants: extras });
                    }}
                  >
                    {sections.map((section) => {
                      const id = sectionId(file, section);
                      const reads = groupsById.get(id);
                      const path = sectionPath(file, section);
                      return (
                        <article key={id} className="builder-section-thought">
                          <button
                            type="button"
                            ref={id === focusId ? focusButtonRef : undefined}
                            className="builder-section-thought-header"
                            title="Shift+click to fold or unfold all nested children"
                            onClick={(event) => {
                              const foldId = readSectionFoldId(id);
                              const extras = event.shiftKey
                                ? [
                                    ...(reads?.workers ?? []).map((worker) => readWorkerFoldId(worker.id)),
                                    ...(reads?.cache_hits ?? []).map((hit, index) => readCacheFoldId(hit, index)),
                                  ]
                                : [];
                              toggle(foldId, { recursive: extras.length > 0, descendants: extras });
                            }}
                            aria-expanded={isOpen(readSectionFoldId(id))}
                            data-testid={`builder-section-read-${id}`}
                          >
                            <span className="fold-toggle kb-builder-event-fold" aria-hidden="true">
                              <FoldTriangle expanded={isOpen(readSectionFoldId(id))} />
                            </span>
                            <span className="builder-section-thought-title">{sectionLabel(section)}</span>
                            <span className="builder-section-thought-meta">{readCountOf(section)}</span>
                          </button>
                          {isOpen(readSectionFoldId(id)) ? (
                            <div className="builder-section-thought-body" key={id === focusId ? focusToken : "open"}>
                              {path ? (
                                <p className="builder-section-thought-path">
                                  {path}
                                  {" · "}
                                  <SectionIdLink sectionId={id} />
                                </p>
                              ) : (
                                <p className="builder-section-thought-path">
                                  <SectionIdLink sectionId={id} />
                                </p>
                              )}
                              {!reads || sectionReadCount(reads) === 0 ? (
                                <p className="kb-builder-progress-note">No worker runs</p>
                              ) : (
                                <>
                                  <SectionVisitList visits={reads.visits} workers={reads.workers} />
                                  {reads.cache_hits.length > 0 ? (
                                    <ul className="builder-subagent-cache-hits">
                                      {reads.cache_hits.map((hit, index) => (
                                        <CacheHitMarker
                                          key={`${hit.section_id}:${hit.question}:${index}`}
                                          hit={hit}
                                          index={index}
                                          folds={folds}
                                        />
                                      ))}
                                    </ul>
                                  ) : null}
                                  {reads.workers.map((worker) => (
                                    <WorkerCard
                                      key={worker.id}
                                      worker={worker}
                                      folds={folds}
                                    />
                                  ))}
                                </>
                              )}
                            </div>
                          ) : null}
                        </article>
                      );
                    })}
                  </CoverageFolder>
                );
              })}
            </CoverageFolder>
          );
        })
      )}
    </div>
  );
}

const EMPTY_WORKERS: BuilderWorker[] = [];
const EMPTY_CACHE_HITS: BuilderCacheHit[] = [];

function visitKindLabel(kind: string): string {
  switch (kind) {
    case "first_ask":
      return "first ask";
    case "re_ask":
      return "re-ask";
    case "revisit":
      return "revisit";
    case "reopen":
      return "reopen";
    case "finish":
      return "finish";
    case "fail":
      return "fail";
    default:
      return kind || "visit";
  }
}

function SectionVisitList({
  visits,
  workers,
}: {
  visits: SectionVisit[];
  workers: BuilderWorker[];
}) {
  if (visits.length === 0) {
    return null;
  }
  const byId = new Map(workers.map((worker) => [worker.id, worker]));
  return (
    <ul className="builder-section-visits" data-testid="builder-section-visits">
      {visits.map((visit) => (
        <li
          key={visit.id || `${visit.kind}:${visit.call_id}`}
          className="builder-section-visit"
          data-testid={`builder-section-visit-${visit.id || visit.kind}`}
          data-visit-kind={visit.kind}
          data-call-id={visit.call_id || undefined}
        >
          <span className="kb-builder-chip">{visitKindLabel(visit.kind)}</span>
          {visit.call_id ? (
            <span className="builder-section-visit-call">call {visit.call_id}</span>
          ) : null}
          {(visit.worker_ids ?? []).map((workerId) => {
            const worker = byId.get(workerId);
            return (
              <span key={workerId} className="builder-section-visit-worker" data-worker-id={workerId}>
                {worker?.id || workerId}
              </span>
            );
          })}
        </li>
      ))}
    </ul>
  );
}

export function SourceCoveragePanel({
  files,
  subagents,
  sectionLedger,
}: {
  files: VisitFile[] | null | undefined;
  subagents?: BuilderSubagents | null;
  sectionLedger?: SectionLedgerPayload | null;
}) {
  const onOpenSection = useOpenSection();
  const workers = subagents?.workers ?? EMPTY_WORKERS;
  const cacheHits = subagents?.cache_hits ?? EMPTY_CACHE_HITS;
  const readGroups = useMemo(
    () => groupWorkersBySection(workers, cacheHits, sectionLedger),
    [workers, cacheHits, sectionLedger],
  );
  const readFiles = useMemo(
    () => withReadCounts(files ?? [], readGroups) as VisitFile[],
    [files, readGroups],
  );
  const readsById = useMemo(() => groupsBySectionId(readGroups), [readGroups]);
  const [exclusive, setExclusive] = useState(false);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [focusToken, setFocusToken] = useState(0);
  const [readFocusId, setReadFocusId] = useState<string | null>(null);
  const [readFocusToken, setReadFocusToken] = useState(0);
  const [openSources, setOpenSources] = useState<Record<string, boolean>>({});
  const [openVersions, setOpenVersions] = useState<Record<string, boolean>>({});
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({});
  const [openWrites, setOpenWrites] = useState<Record<string, boolean>>({});
  const focusButtonRef = useRef<HTMLButtonElement | null>(null);
  const groups = groupVisitFiles(files ?? []).map((group) => ({
    ...group,
    versions: group.versions
      .map((file) => ({
        file,
        sections: file.sections.filter((section) => (
          writeCount(section) > 0 || sectionId(file, section) === focusId
        )),
      }))
      .filter((row) => row.sections.length > 0),
  })).filter((group) => group.versions.length > 0);

  useEffect(() => {
    const node = focusButtonRef.current;
    if (!focusId || !node || typeof node.scrollIntoView !== "function") {
      return;
    }
    node.scrollIntoView({ block: "nearest" });
  }, [focusId, focusToken]);

  function sourceOpen(name: string): boolean {
    if (Object.hasOwn(openSources, name)) {
      return openSources[name];
    }
    return !exclusive;
  }

  function versionOpen(key: string): boolean {
    if (Object.hasOwn(openVersions, key)) {
      return openVersions[key];
    }
    return !exclusive;
  }

  function sectionOpen(id: string): boolean {
    if (Object.hasOwn(openSections, id)) {
      return openSections[id];
    }
    return false;
  }

  function writeOpen(id: string): boolean {
    return Object.hasOwn(openWrites, id) ? openWrites[id] : false;
  }

  function sourceDescendants(group: (typeof groups)[number]) {
    const versionKeys: string[] = [];
    const sectionKeys: string[] = [];
    const writeKeys: string[] = [];
    for (const row of group.versions) {
      versionKeys.push(versionKey(row.file));
      for (const section of row.sections) {
        const id = sectionId(row.file, section);
        sectionKeys.push(id);
        (section.writes ?? []).forEach((_, index) => {
          writeKeys.push(writeFoldId(id, index));
        });
      }
    }
    return { versionKeys, sectionKeys, writeKeys };
  }

  function versionDescendants(file: VisitFile, sections: VisitSection[]) {
    const sectionKeys: string[] = [];
    const writeKeys: string[] = [];
    for (const section of sections) {
      const id = sectionId(file, section);
      sectionKeys.push(id);
      (section.writes ?? []).forEach((_, index) => {
        writeKeys.push(writeFoldId(id, index));
      });
    }
    return { sectionKeys, writeKeys };
  }

  function sectionWriteKeys(file: VisitFile, section: VisitSection): string[] {
    const id = sectionId(file, section);
    return (section.writes ?? []).map((_, index) => writeFoldId(id, index));
  }

  function applyOpen(nextOpen: boolean, target: {
    sources?: string[];
    versions?: string[];
    sections?: string[];
    writes?: string[];
  }) {
    if (target.sources) {
      setOpenSources((current) => assignFlags(current, target.sources ?? [], nextOpen));
    }
    if (target.versions) {
      setOpenVersions((current) => assignFlags(current, target.versions ?? [], nextOpen));
    }
    if (target.sections) {
      setOpenSections((current) => assignFlags(current, target.sections ?? [], nextOpen));
    }
    if (target.writes) {
      setOpenWrites((current) => assignFlags(current, target.writes ?? [], nextOpen));
    }
  }

  function foldAll() {
    applyOpen(false, {
      sources: groups.map((group) => group.file_name),
      versions: groups.flatMap((group) => group.versions.map((row) => versionKey(row.file))),
      sections: groups.flatMap((group) => group.versions.flatMap((row) => row.sections.map((section) => sectionId(row.file, section)))),
      writes: groups.flatMap((group) => group.versions.flatMap((row) => row.sections.flatMap((section) => sectionWriteKeys(row.file, section)))),
    });
  }

  function unfoldAll() {
    applyOpen(true, {
      sources: groups.map((group) => group.file_name),
      versions: groups.flatMap((group) => group.versions.map((row) => versionKey(row.file))),
      sections: groups.flatMap((group) => group.versions.flatMap((row) => row.sections.map((section) => sectionId(row.file, section)))),
      writes: groups.flatMap((group) => group.versions.flatMap((row) => row.sections.flatMap((section) => sectionWriteKeys(row.file, section)))),
    });
  }

  function focusSection(file: VisitFile, section: VisitSection) {
    const id = sectionId(file, section);
    setExclusive(true);
    setFocusId(id);
    setFocusToken((current) => current + 1);
    setOpenSources({ [file.file_name]: true });
    setOpenVersions({ [versionKey(file)]: true });
    setOpenSections({ [id]: true });
    setOpenWrites({});
    onOpenSection?.(id);
  }

  function focusReadSection(file: VisitFile, section: VisitSection) {
    const id = sectionId(file, section);
    setReadFocusId(id);
    setReadFocusToken((current) => current + 1);
    onOpenSection?.(id);
  }

  return (
    <div className="builder-source-coverage" data-testid="builder-source-coverage">
      <VisitHeatmap
        files={readFiles}
        title="Read heatmap"
        testId="builder-read-heatmap"
        sourceTestId={(name) => `builder-read-heatmap-source-${name}`}
        cellTestId={(id) => `builder-read-cell-${id}`}
        countOf={readCountOf}
        formatCount={readLabel}
        tone="read"
        activeClass="has-reads"
        onSelect={focusReadSection}
      />
      <SectionReadsList
        files={readFiles}
        groupsById={readsById}
        focusId={readFocusId}
        focusToken={readFocusToken}
      />
      <VisitHeatmap files={files} onSelect={focusSection} />
      <div className="builder-section-thoughts" data-testid="builder-section-thoughts">
        <div className="builder-section-thoughts-heading">
          <strong>Section writes</strong>
          {groups.length > 0 ? (
            <FoldAllButtons
              onFoldAll={foldAll}
              onUnfoldAll={unfoldAll}
              foldTestId="builder-coverage-fold-all"
              unfoldTestId="builder-coverage-unfold-all"
            />
          ) : null}
        </div>
        {groups.length === 0 ? (
          <p className="kb-builder-progress-note">No graph writes yet.</p>
        ) : (
          groups.map((group) => {
            const sourceCount = group.versions.reduce(
              (total, row) => total + row.sections.reduce((sum, section) => sum + writeCount(section), 0),
              0,
            );
            return (
              <CoverageFolder
                key={group.file_name}
                testId={`builder-coverage-source-${group.file_name}`}
                label={group.file_name}
                meta={String(sourceCount)}
                open={sourceOpen(group.file_name)}
                onToggle={(shiftKey) => {
                  const nextOpen = !sourceOpen(group.file_name);
                  setOpenSources((current) => toggleFlag(current, group.file_name, !exclusive));
                  if (shiftKey) {
                    const extras = sourceDescendants(group);
                    applyOpen(nextOpen, {
                      versions: extras.versionKeys,
                      sections: extras.sectionKeys,
                      writes: extras.writeKeys,
                    });
                  }
                }}
              >
                {group.versions.map(({ file, sections }) => {
                  const versionCount = sections.reduce((sum, section) => sum + writeCount(section), 0);
                  const key = versionKey(file);
                  return (
                    <CoverageFolder
                      key={key}
                      testId={`builder-coverage-version-${file.file_name}/${file.version}`}
                      label={file.version || "version"}
                      meta={String(versionCount)}
                      open={versionOpen(key)}
                      onToggle={(shiftKey) => {
                        const nextOpen = !versionOpen(key);
                        setOpenVersions((current) => toggleFlag(current, key, !exclusive));
                        if (shiftKey) {
                          const extras = versionDescendants(file, sections);
                          applyOpen(nextOpen, {
                            sections: extras.sectionKeys,
                            writes: extras.writeKeys,
                          });
                        }
                      }}
                    >
                      {sections.map((section) => {
                        const id = sectionId(file, section);
                        return (
                          <SectionThoughtRow
                            key={id}
                            file={file}
                            section={section}
                            open={sectionOpen(id)}
                            onToggle={(shiftKey) => {
                              const nextOpen = !sectionOpen(id);
                              setOpenSections((current) => toggleFlag(current, id, false));
                              if (shiftKey) {
                                applyOpen(nextOpen, { writes: sectionWriteKeys(file, section) });
                              }
                            }}
                            resetKey={id === focusId ? focusToken : "open"}
                            buttonRef={id === focusId ? focusButtonRef : undefined}
                            writeOpen={writeOpen}
                            onToggleWrite={(writeId) => {
                              setOpenWrites((current) => toggleFlag(current, writeId, false));
                            }}
                          />
                        );
                      })}
                    </CoverageFolder>
                  );
                })}
              </CoverageFolder>
            );
          })
        )}
      </div>
    </div>
  );
}
