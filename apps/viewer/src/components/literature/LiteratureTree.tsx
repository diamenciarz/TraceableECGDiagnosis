import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent, type ReactElement, type ReactNode } from "react";

import { SearchCombobox, type SearchComboboxOption } from "../kit/SearchCombobox";
import { searchRegistry } from "../../searchRegistry";
import { fetchBookDiff } from "../../services/api";
import type { BookCitationLocation, BookDiffPayload, BookFile, BookSection } from "../../types";
import { FoldAllButtons } from "../FoldAllButtons";
import { FoldTriangle } from "../FoldTriangle";
import { SectionReasoningPanel } from "../SectionReasoningPanel";
import { articleAnchorId, referenceIndexFor } from "../../utils/bookCitations";
import { lookupAligned, mergeVersionSections, resolveComparedSides, type Presence, type UnionSection } from "../../utils/bookCompare";
import { alignKey, createSectionTree, fileRootId, sectionNodeId, type SectionTree } from "../../utils/bookTree";
import {
  buildSectionDiff,
  canCompare,
  comparePairFromBase,
  type DiffCharCounts,
  type DiffChunk,
} from "../../utils/bookDiff";
import { collectSectionSearchResults, compareSearchResults, type ReasoningSearchMode, type SearchResult } from "../../utils/bookSearch";

import { MarkdownView } from "../MarkdownView";
import { normalizeBookNewlines, markdownSearchMarks, renderBookContent, renderHighlightedText, sectionParagraphs } from "../../utils/bookText";
import { centerElementInScroller, clamp } from "../../utils/windowGeometry";
import { isUncitedVersion, versionOptionLabel, versionOptionTitle } from "../../utils/graphSources";
import { FloatingWindow } from "../FloatingWindow";
import { Icon } from "../kit/Icon";

export type ComparePair = { left: string; right: string };

export type LiteratureTreeProps = {
  isOpen: boolean;
  loading: boolean;
  error: string | null;
  sections: BookSection[];
  documents?: BookFile[];
  sourceUsageIds: Set<string>;
  targetSectionIndex: number | null;
  targetSourceId?: string | null;
  targetArticleId?: string | null;
  focusRequestToken: number;
  searchFocusRequestToken: number;
  maximizeRequestToken: number;
  topInset: number;
  maximizedLeftInset: number;
  maximizedRightInset: number;
  onIndexClick: (sourceId: string) => void;
  onGraphWriteClick?: (name: string) => void;
  onGraphWriteDoubleClick?: (name: string) => void;
  onGraphWriteMiddleClick?: (name: string) => void;
  onClose: () => void;
  embedded?: boolean;
  enableCompare?: boolean;
  compareBaseVersion?: string | null;
  enableLinkedNodes?: boolean;
  enableSectionHistory?: boolean;
  title?: string;
  searchHotkeyEnabled?: boolean;
  searchTabId?: string;
  headerLeading?: ReactNode;
  /** Shown instead of the source tree (e.g. no graph loaded). */
  emptyMessage?: string | null;
  /** When omitted, floating windows open maximized and embedded ones do not. */
  openMaximized?: boolean;
};

const MIN_WIDTH = 420;
const MIN_HEIGHT = 320;
const MINIMIZED_WIDTH = 380;
const MINIMIZED_HEIGHT = 60;
const HEADER_NON_SEARCH_RESERVED_WIDTH = 408;
const SEARCH_MIN_WIDTH = 150;
const SEARCH_MAX_WIDTH = 340;
const SEARCH_DEBOUNCE_MS = import.meta.env.MODE === "test" ? 0 : 500;
const SEARCH_CHUNK_BUDGET_MS = 8;
const SEARCH_ASYNC_ENABLED = import.meta.env.MODE !== "test";
const SEARCH_MIN_QUERY_LENGTH = 3;

function isLiteratureHeaderDragTarget(target: EventTarget | null): boolean {
  const element = target instanceof Element
    ? target
    : target instanceof Node
      ? target.parentElement
      : null;
  if (!element) {
    return false;
  }
  return !element.closest("button, input, textarea, select, a, .source-viewer-search");
}

export function LiteratureTree({
  isOpen,
  loading,
  error,
  sections,
  documents,
  sourceUsageIds,
  targetSectionIndex,
  targetSourceId = null,
  targetArticleId = null,
  focusRequestToken,
  searchFocusRequestToken,
  maximizeRequestToken,
  topInset,
  maximizedLeftInset,
  maximizedRightInset,
  onIndexClick,
  onGraphWriteClick,
  onGraphWriteDoubleClick,
  onGraphWriteMiddleClick,
  onClose,
  embedded = false,
  enableCompare = false,
  compareBaseVersion = null,
  enableLinkedNodes = true,
  enableSectionHistory = true,
  title = "Source Viewer",
  searchHotkeyEnabled = false,
  searchTabId,
  headerLeading,
  emptyMessage = null,
  openMaximized: openMaximizedProp,
}: LiteratureTreeProps) {
  const [isMinimized, setIsMinimized] = useState(false);
  const [expandedSectionIds, setExpandedSectionIds] = useState<Set<string>>(new Set<string>());
  const [activeSectionIndex, setActiveSectionIndex] = useState<string | null>(null);
  const [pendingFocusTarget, setPendingFocusTarget] = useState<string | null>(null);
  const [pendingSearch, setPendingSearch] = useState<{
    key: string;
    sectionId: string;
    needsHistory: boolean;
  } | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [debouncedSearchQuery, setDebouncedSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  const [isSearchRunning, setIsSearchRunning] = useState(false);
  const [searchCompletedQuery, setSearchCompletedQuery] = useState("");
  const [isSearchActive, setIsSearchActive] = useState(false);
  const [reasoningSearchMode, setReasoningSearchMode] = useState<ReasoningSearchMode>("exclude");
  const [expandedReasoningSections, setExpandedReasoningSections] = useState<Set<string>>(new Set<string>());
  const [compareById, setCompareById] = useState<Map<string, ComparePair>>(new Map());
  const [draftCompareById, setDraftCompareById] = useState<Map<string, ComparePair>>(new Map());
  const [diffPayloads, setDiffPayloads] = useState<Map<string, BookDiffPayload>>(new Map());
  const [articlePicker, setArticlePicker] = useState<{
    articleId: string;
    destinations: BookCitationLocation[];
    left: number;
    top: number;
  } | null>(null);
  const [pendingArticleAnchor, setPendingArticleAnchor] = useState<string | null>(null);

  useEffect(() => {
    setCompareById(new Map());
    setDraftCompareById(new Map());
  }, [compareBaseVersion]);
  const [expandRequestToken, setExpandRequestToken] = useState(0);
  const expandedSnapshotRef = useRef<Set<string>>(new Set<string>());
  const expandedBeforeSearchRef = useRef<Set<string> | null>(null);
  const initializedFileRootsRef = useRef<Set<string>>(new Set<string>());
  const lastAutoExpandedQueryRef = useRef<string>("");
  const sectionRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const bookTreeScrollRef = useRef<HTMLDivElement | null>(null);
  const pendingSearchFocusRef = useRef(false);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const headerRef = useRef<HTMLDivElement | null>(null);
  const [headerWidth, setHeaderWidth] = useState(0);
  const lastSearchFocusTokenRef = useRef(searchFocusRequestToken);
  const lastRevealedFocusTokenRef = useRef(0);
  const searchJobTokenRef = useRef(0);
  const inflightDiffKeysRef = useRef(new Set<string>());

  // Edition picked in the per-source version dropdown (graph scope). Absent = main.
  const [selectedVersionByFile, setSelectedVersionByFile] = useState<Map<string, string>>(new Map());
  useEffect(() => {
    setSelectedVersionByFile(new Map());
  }, [documents]);
  const selectFileVersion = (fileId: string, version: string) => {
    setSelectedVersionByFile((previous) => {
      const next = new Map(previous);
      next.set(fileId, version);
      return next;
    });
  };

  const files = useMemo<BookFile[]>(() => {
    if (documents && documents.length > 0) {
      return documents;
    }
    return [{ file_name: "", version: "", virtual_path: "", sections }];
  }, [documents, sections]);

  const fileViews = useMemo(() => {
    return files.map((file) => {
      const fileId = fileRootId(file.file_name || file.virtual_path || "book");
      const versions = file.versions?.length ? file.versions : file.version ? [file.version] : [];
      const byVersion = file.sections_by_version ?? (file.version ? { [file.version]: file.sections } : {});
      const pair = compareById.get(fileId) ?? file.sections
        .map((section) => compareById.get(sectionNodeId(section)))
        .find((item): item is ComparePair => Boolean(item && canCompare(item.left, item.right)))
        ?? null;
      const unionById = new Map<string, UnionSection>();
      const pickedVersion = selectedVersionByFile.get(fileId);
      const activeVersion = pickedVersion && byVersion[pickedVersion] ? pickedVersion : file.version;
      let displaySections = activeVersion !== file.version ? byVersion[activeVersion] ?? file.sections : file.sections;
      if (pair && canCompare(pair.left, pair.right)) {
        const merged = mergeVersionSections(byVersion[pair.left] ?? [], byVersion[pair.right] ?? []);
        displaySections = merged.map((item) => item.display);
        for (const item of merged) {
          unionById.set(item.id, item);
        }
      }
      const inner = createSectionTree(displaySections);
      const treesByVersion = new Map<string, SectionTree>();
      for (const [version, versionSections] of Object.entries(byVersion)) {
        treesByVersion.set(version, createSectionTree(versionSections));
      }
      const sectionById = new Map(inner.sectionById);
      const childrenById = new Map(inner.childrenById);
      const parentById = new Map(inner.parentById);
      childrenById.set(fileId, [...inner.rootIds]);
      parentById.set(fileId, null);
      for (const rootId of inner.rootIds) {
        parentById.set(rootId, fileId);
      }
      const collectDescendants = (sectionId: string): string[] => {
        if (sectionId === fileId) {
          const descendants = [...inner.rootIds];
          for (const rootId of inner.rootIds) {
            descendants.push(...inner.collectDescendants(rootId));
          }
          return descendants;
        }
        return inner.collectDescendants(sectionId);
      };
      const tree: SectionTree = {
        sectionById,
        childrenById,
        parentById,
        rootIds: [fileId],
        collectDescendants,
      };
      return { file, fileId, tree, versions, byVersion, treesByVersion, unionById, activeVersion };
    });
  }, [compareById, files, selectedVersionByFile]);

  const searchableSections = useMemo(() => {
    const displayed: BookSection[] = [];
    for (const view of fileViews) {
      displayed.push(...view.tree.sectionById.values());
    }
    return displayed;
  }, [fileViews]);

  const diffCountsBySectionId = useMemo(() => {
    const counts = new Map<string, DiffCharCounts>();
    for (const view of fileViews) {
      for (const [sectionId, section] of view.tree.sectionById) {
        const pair = compareById.get(sectionId);
        if (!pair || !canCompare(pair.left, pair.right)) {
          continue;
        }
        const cached = diffPayloads.get(`${view.file.file_name}|${pair.left}|${pair.right}`);
        const sectionDiff = cached?.sections[alignKey(section)];
        if (sectionDiff) {
          counts.set(sectionId, { added: sectionDiff.added, removed: sectionDiff.removed });
        }
      }
    }
    return counts;
  }, [compareById, diffPayloads, fileViews]);

  const treeBySectionId = useMemo(() => {
    const map = new Map<string, SectionTree>();
    for (const view of fileViews) {
      map.set(view.fileId, view.tree);
      for (const sectionId of view.tree.sectionById.keys()) {
        map.set(sectionId, view.tree);
      }
    }
    return map;
  }, [fileViews]);

  useEffect(() => {
    if (!isOpen) {
      return;
    }

    type DiffBatch = {
      fileName: string;
      left: string;
      right: string;
      keys: string[];
      sectionIds: string[];
      view: (typeof fileViews)[number];
      pair: ComparePair;
    };
    const batches = new Map<string, DiffBatch>();

    for (const view of fileViews) {
      for (const [sectionId, section] of view.tree.sectionById) {
        const pair = compareById.get(sectionId);
        if (!pair || !canCompare(pair.left, pair.right)) {
          continue;
        }
        const open = expandedSectionIds.has(sectionId)
          || expandedSectionIds.has(`align:${alignKey(section)}`);
        if (!open) {
          continue;
        }
        const align = alignKey(section);
        const cacheKey = `${view.file.file_name}|${pair.left}|${pair.right}`;
        const inflightKey = `${cacheKey}|${align}`;
        if (diffPayloads.get(cacheKey)?.sections[align]) {
          continue;
        }
        if (inflightDiffKeysRef.current.has(inflightKey)) {
          continue;
        }
        const batch = batches.get(cacheKey) ?? {
          fileName: view.file.file_name,
          left: pair.left,
          right: pair.right,
          keys: [],
          sectionIds: [],
          view,
          pair,
        };
        batch.keys.push(align);
        batch.sectionIds.push(sectionId);
        batches.set(cacheKey, batch);
      }
    }

    if (batches.size === 0) {
      return;
    }

    for (const batch of batches.values()) {
      for (const key of batch.keys) {
        inflightDiffKeysRef.current.add(`${batch.fileName}|${batch.left}|${batch.right}|${key}`);
      }

      const release = (payload: BookDiffPayload | null) => {
        for (const key of batch.keys) {
          inflightDiffKeysRef.current.delete(`${batch.fileName}|${batch.left}|${batch.right}|${key}`);
        }
        if (payload) {
          setDiffPayloads((previous) => {
            const cacheKey = `${payload.file_name}|${payload.left_version}|${payload.right_version}`;
            const next = new Map(previous);
            const existing = next.get(cacheKey);
            next.set(cacheKey, {
              ...payload,
              sections: { ...(existing?.sections ?? {}), ...payload.sections },
            });
            return next;
          });
        }
      };

      const localPayload = (): BookDiffPayload => {
        const sections: BookDiffPayload["sections"] = {};
        for (let index = 0; index < batch.keys.length; index += 1) {
          const align = batch.keys[index];
          const sectionId = batch.sectionIds[index];
          const section = batch.view.tree.sectionById.get(sectionId);
          if (!section) {
            continue;
          }
          const sides = resolveComparedSides(
            section,
            batch.view.unionById.get(sectionId),
            batch.view.byVersion[batch.pair.left],
            batch.view.byVersion[batch.pair.right],
            batch.pair.right,
          );
          sections[align] = buildSectionDiff(
            normalizeBookNewlines(sides.left?.page_content ?? ""),
            normalizeBookNewlines(sides.right?.page_content ?? ""),
          );
        }
        return {
          file_name: batch.fileName,
          left_version: batch.left,
          right_version: batch.right,
          sections,
        };
      };

      void fetchBookDiff({
        fileName: batch.fileName,
        leftVersion: batch.left,
        rightVersion: batch.right,
        sectionKeys: batch.keys,
      }).then(
        (payload) => release(payload),
        () => release(localPayload()),
      );
    }
  }, [compareById, diffPayloads, expandedSectionIds, fileViews, isOpen]);

  useEffect(() => {
    if (SEARCH_DEBOUNCE_MS === 0) {
      setDebouncedSearchQuery(searchQuery);
      return;
    }

    const timeoutId = window.setTimeout(() => {
      setDebouncedSearchQuery(searchQuery);
    }, SEARCH_DEBOUNCE_MS);

    return () => {
      window.clearTimeout(timeoutId);
    };
  }, [searchQuery]);

  useEffect(() => {
    const normalizedQuery = debouncedSearchQuery.trim().toLowerCase();
    if (!normalizedQuery || normalizedQuery.length < SEARCH_MIN_QUERY_LENGTH) {
      setSearchResults([]);
      setIsSearchRunning(false);
      setSearchCompletedQuery("");
      searchJobTokenRef.current += 1;
      return;
    }

    const includeBookText = reasoningSearchMode !== "only";
    const includeReasoning = reasoningSearchMode !== "exclude";

    if (!SEARCH_ASYNC_ENABLED) {
      const syncResults: SearchResult[] = [];
      for (const section of searchableSections) {
        syncResults.push(
          ...collectSectionSearchResults(
            section,
            normalizedQuery,
            includeBookText,
            includeReasoning,
          ),
        );
      }

      syncResults.sort(compareSearchResults);
      setSearchResults(syncResults);
      setIsSearchRunning(false);
      setSearchCompletedQuery(normalizedQuery);
      return;
    }

    const token = searchJobTokenRef.current + 1;
    searchJobTokenRef.current = token;
    let cancelled = false;
    let sectionPointer = 0;
    const aggregatedResults: SearchResult[] = [];

    setSearchResults([]);
    setIsSearchRunning(true);

    const runChunk = () => {
      if (cancelled || token !== searchJobTokenRef.current) {
        return;
      }

      const deadline = performance.now() + SEARCH_CHUNK_BUDGET_MS;
      while (sectionPointer < searchableSections.length && performance.now() < deadline) {
        aggregatedResults.push(
          ...collectSectionSearchResults(
            searchableSections[sectionPointer],
            normalizedQuery,
            includeBookText,
            includeReasoning,
          ),
        );
        sectionPointer += 1;
      }

      if (sectionPointer < searchableSections.length) {
        setSearchResults([...aggregatedResults]);
        window.setTimeout(runChunk, 0);
        return;
      }

      aggregatedResults.sort(compareSearchResults);
      setSearchResults(aggregatedResults);
      setIsSearchRunning(false);
      setSearchCompletedQuery(normalizedQuery);
    };

    window.setTimeout(runChunk, 0);

    return () => {
      cancelled = true;
    };
  }, [debouncedSearchQuery, reasoningSearchMode, searchableSections]);

  const normalizedSearchQueryRaw = debouncedSearchQuery.trim().toLowerCase();
  const normalizedSearchQuery = normalizedSearchQueryRaw.length >= SEARCH_MIN_QUERY_LENGTH
    ? normalizedSearchQueryRaw
    : "";
  const trimmedSearchQueryLength = searchQuery.trim().length;
  const showMinLengthWarning = trimmedSearchQueryLength > 0 && trimmedSearchQueryLength < SEARCH_MIN_QUERY_LENGTH;
  const hasSearchQuery = normalizedSearchQuery.length > 0;

  const matchedSectionIds = useMemo(() => {
    const matches = new Set<string>();
    for (const result of searchResults) {
      matches.add(result.sectionId);
    }
    return matches;
  }, [searchResults]);

  const hostWidth = headerWidth > 0 ? headerWidth : window.innerWidth;
  const searchReserved = embedded ? 190 : HEADER_NON_SEARCH_RESERVED_WIDTH;
  const availableSearchWidth = Math.max(0, hostWidth - searchReserved);
  const showSearchControl = !isMinimized && availableSearchWidth >= SEARCH_MIN_WIDTH;
  const searchControlWidth = clamp(availableSearchWidth, SEARCH_MIN_WIDTH, SEARCH_MAX_WIDTH);

  const ancestorsOf = (sectionId: string): string[] => {
    const tree = treeBySectionId.get(sectionId);
    if (!tree) {
      return [];
    }
    const chain: string[] = [];
    let current: string | null = sectionId;
    while (current !== null) {
      chain.push(current);
      current = tree.parentById.get(current) ?? null;
    }
    return chain;
  };

  const revealSection = (sectionId: string) => {
    if (!treeBySectionId.has(sectionId)) {
      return;
    }

    setActiveSectionIndex(sectionId);

    if (hasSearchQuery) {
      setPendingFocusTarget(sectionId);
      return;
    }

    setExpandedSectionIds(new Set(ancestorsOf(sectionId)));
    setPendingFocusTarget(sectionId);
  };

  const jumpToSection = (sectionId: string, articleAnchor?: string | null) => {
    setArticlePicker(null);
    revealSection(sectionId);
    if (articleAnchor) {
      setPendingArticleAnchor(articleAnchor);
    }
  };

  const handleCiteClick = (
    articleId: string,
    file: BookFile,
    version: string,
    fallbackSections: BookSection[],
  ) => {
    const index = referenceIndexFor(file, version, fallbackSections);
    const target = index.articles[articleId];
    if (!target) {
      return;
    }
    jumpToSection(
      target.section_id,
      articleAnchorId(target.file_name || file.file_name, target.version || version, articleId),
    );
  };

  const handleArticleClick = (
    articleId: string,
    event: ReactMouseEvent<HTMLButtonElement>,
    file: BookFile,
    version: string,
    fallbackSections: BookSection[],
    currentSectionId: string,
  ) => {
    event.preventDefault();
    event.stopPropagation();
    const index = referenceIndexFor(file, version, fallbackSections);
    const destinations = (index.cited_from[articleId] ?? []).filter(
      (item) => item.section_id !== currentSectionId,
    );
    if (destinations.length === 0) {
      return;
    }
    if (destinations.length === 1) {
      jumpToSection(destinations[0].section_id);
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    setArticlePicker({
      articleId,
      destinations,
      left: rect.left,
      top: rect.bottom + 4,
    });
  };

  const sectionAncestorsExpanded = (sectionId: string): boolean => {
    if (!expandedSectionIds.has(sectionId)) {
      return false;
    }
    const focusTree = treeBySectionId.get(sectionId);
    let ancestor = focusTree?.parentById.get(sectionId) ?? null;
    while (ancestor !== null) {
      if (!expandedSectionIds.has(ancestor)) {
        return false;
      }
      ancestor = focusTree?.parentById.get(ancestor) ?? null;
    }
    return true;
  };

  const revealSearchResult = (result: SearchResult) => {
    setIsMinimized(false);
    setIsSearchActive(false);
    setExpandRequestToken((value) => value + 1);
    setActiveSectionIndex(result.sectionId);
    setExpandedSectionIds((previous) => {
      const next = new Set(previous);
      for (const ancestor of ancestorsOf(result.sectionId)) {
        next.add(ancestor);
      }
      return next;
    });

    const needsHistory = result.matchField === "reasoning";
    if (needsHistory) {
      setExpandedReasoningSections((previous) => {
        const next = new Set(previous);
        next.add(result.sectionId);
        return next;
      });
    }

    setPendingFocusTarget(null);
    setPendingSearch({
      key: result.key,
      sectionId: result.sectionId,
      needsHistory,
    });
  };

  const cycleReasoningSearchMode = () => {
    setReasoningSearchMode((previous) => {
      if (previous === "exclude") return "include";
      if (previous === "include") return "only";
      return "exclude";
    });
  };

  useEffect(() => {
    if (!isOpen) return;
    setIsMinimized(false);
    setIsSearchActive(false);
    setExpandedReasoningSections(new Set<string>());
  }, [isOpen]);

  useEffect(() => {
    expandedSnapshotRef.current = new Set(expandedSectionIds);
  }, [expandedSectionIds]);

  useEffect(() => {
    if (!isOpen) return;

    if (!hasSearchQuery) {
      if (expandedBeforeSearchRef.current) {
        setExpandedSectionIds(expandedBeforeSearchRef.current);
        expandedBeforeSearchRef.current = null;
      }
      lastAutoExpandedQueryRef.current = "";
      return;
    }

    if (searchCompletedQuery !== normalizedSearchQuery) {
      return;
    }

    if (expandedBeforeSearchRef.current === null) {
      expandedBeforeSearchRef.current = new Set(expandedSnapshotRef.current);
    }

    if (normalizedSearchQuery === lastAutoExpandedQueryRef.current) {
      return;
    }

    lastAutoExpandedQueryRef.current = normalizedSearchQuery;

    const nextExpanded = new Set<string>();
    for (const sectionId of matchedSectionIds) {
      const chain = ancestorsOf(sectionId);
      if (chain.length === 0) {
        continue;
      }
      for (const ancestor of chain) {
        nextExpanded.add(ancestor);
      }
    }
    if (nextExpanded.size === 0) {
      return;
    }

    setExpandedSectionIds(nextExpanded);
    setPendingFocusTarget(null);
  }, [
    hasSearchQuery,
    isOpen,
    matchedSectionIds,
    normalizedSearchQuery,
    searchCompletedQuery,
    treeBySectionId,
  ]);

  useEffect(() => {
    const rootIds = fileViews.map((view) => view.fileId);
    const unseen = rootIds.filter((id) => !initializedFileRootsRef.current.has(id));
    if (!unseen.length) {
      return;
    }
    setExpandedSectionIds((previous) => {
      const next = new Set(previous);
      for (const id of unseen) {
        next.add(id);
      }
      return next;
    });
    for (const id of unseen) {
      initializedFileRootsRef.current.add(id);
    }
  }, [fileViews]);

  useEffect(() => {
    if (!isOpen) return;
    if (focusRequestToken === lastRevealedFocusTokenRef.current) {
      return;
    }
    let found: string | null = null;
    const sourceId = (targetSourceId || "").trim();
    if (sourceId && treeBySectionId.has(sourceId)) {
      found = sourceId;
    } else if (sourceId) {
      const idParts = sourceId.split("/");
      const fileName = idParts.length >= 3 ? idParts.slice(0, -2).join("/") : idParts[0];
      const targetVersion = idParts.length >= 3 ? idParts[idParts.length - 2] : "";
      const view = fileViews.find((item) => item.file.file_name === fileName);
      if (view && targetVersion && targetVersion !== view.activeVersion && view.byVersion[targetVersion]) {
        // The cited section belongs to another edition: switch to it, then reveal on the next pass.
        selectFileVersion(view.fileId, targetVersion);
        return;
      }
      if (view) {
        for (const [sectionId, section] of view.tree.sectionById) {
          if (section.metadata.source_id === sourceId) {
            found = sectionId;
            break;
          }
        }
        if (!found) {
          const numeric = Number(sourceId.split("/").pop());
          if (Number.isFinite(numeric)) {
            for (const [sectionId, section] of view.tree.sectionById) {
              if (section.metadata.index === numeric) {
                found = sectionId;
                break;
              }
            }
          }
        }
      }
    } else if (targetSectionIndex !== null) {
      for (const view of fileViews) {
        for (const [sectionId, section] of view.tree.sectionById) {
          if (section.metadata.index === targetSectionIndex) {
            found = sectionId;
            break;
          }
        }
        if (found) {
          break;
        }
      }
    }
    if (!found) {
      return;
    }
    lastRevealedFocusTokenRef.current = focusRequestToken;
    revealSection(found);
    const articleId = (targetArticleId || "").trim();
    if (articleId) {
      const view = fileViews.find((item) => (
        item.fileId === found || item.tree.sectionById.has(found)
      ));
      const section = view?.tree.sectionById.get(found);
      setPendingArticleAnchor(
        articleAnchorId(
          section?.metadata.file_name || view?.file.file_name || "",
          section?.metadata.version || view?.file.version || "",
          articleId,
        ),
      );
    }
  }, [fileViews, focusRequestToken, isOpen, targetArticleId, targetSectionIndex, targetSourceId, treeBySectionId]);

  useEffect(() => {
    const node = headerRef.current;
    if (!node || !isOpen) {
      return;
    }
    const update = () => {
      const width = node.getBoundingClientRect().width;
      if (width > 0) {
        setHeaderWidth(width);
      }
    };
    update();
    if (typeof ResizeObserver === "undefined") {
      return;
    }
    const observer = new ResizeObserver(update);
    observer.observe(node);
    return () => observer.disconnect();
  }, [embedded, isMinimized, isOpen]);

  useEffect(() => {
    if (!isOpen) {
      return;
    }

    if (searchFocusRequestToken !== lastSearchFocusTokenRef.current) {
      lastSearchFocusTokenRef.current = searchFocusRequestToken;
      pendingSearchFocusRef.current = true;
      setIsMinimized(false);
      setExpandRequestToken((value) => value + 1);
    }

    if (!pendingSearchFocusRef.current || isMinimized) {
      return;
    }

    pendingSearchFocusRef.current = false;
    searchInputRef.current?.focus();
    searchInputRef.current?.select();
    setIsSearchActive(true);
  }, [isMinimized, isOpen, searchFocusRequestToken]);

  const focusSearch = useCallback(() => {
    pendingSearchFocusRef.current = true;
    setIsMinimized(false);
    setExpandRequestToken((value) => value + 1);
    searchInputRef.current?.focus();
    searchInputRef.current?.select();
    setIsSearchActive(true);
  }, []);

  useEffect(() => {
    const tabId = searchTabId ?? (searchHotkeyEnabled ? "source-viewer" : "");
    if (!tabId || !isOpen) {
      return undefined;
    }
    return searchRegistry.register(tabId, { focus: focusSearch });
  }, [focusSearch, isOpen, searchHotkeyEnabled, searchTabId]);

  useEffect(() => {
    if (!showSearchControl) {
      setIsSearchActive(false);
    }
  }, [showSearchControl]);

  useEffect(() => {
    if (!isOpen || isMinimized || pendingFocusTarget === null) return;
    if (!expandedSectionIds.has(pendingFocusTarget)) return;

    const focusTree = treeBySectionId.get(pendingFocusTarget);
    let ancestor = focusTree?.parentById.get(pendingFocusTarget) ?? null;
    while (ancestor !== null) {
      if (!expandedSectionIds.has(ancestor)) {
        return;
      }
      ancestor = focusTree?.parentById.get(ancestor) ?? null;
    }

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        const target = sectionRefs.current[pendingFocusTarget];
        const scroller = bookTreeScrollRef.current;
        if (target && scroller) {
          centerElementInScroller(target, scroller);
        }
        setPendingFocusTarget(null);
      });
    });
  }, [expandedSectionIds, isMinimized, isOpen, pendingFocusTarget, treeBySectionId]);

  useEffect(() => {
    if (!isOpen || isMinimized || !pendingArticleAnchor) {
      return;
    }
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        const scroller = bookTreeScrollRef.current;
        const target = document.getElementById(pendingArticleAnchor);
        if (target && scroller) {
          centerElementInScroller(target, scroller);
        } else if (target) {
          target.scrollIntoView({ block: "center", behavior: "smooth" });
        }
        setPendingArticleAnchor(null);
      });
    });
  }, [expandedSectionIds, isMinimized, isOpen, pendingArticleAnchor]);

  useEffect(() => {
    if (!articlePicker) {
      return;
    }
    const close = () => setArticlePicker(null);
    window.addEventListener("click", close);
    return () => window.removeEventListener("click", close);
  }, [articlePicker]);

  useEffect(() => {
    if (!isOpen || isMinimized || !pendingSearch) {
      return;
    }
    if (!sectionAncestorsExpanded(pendingSearch.sectionId)) {
      return;
    }
    if (pendingSearch.needsHistory && !expandedReasoningSections.has(pendingSearch.sectionId)) {
      return;
    }

    let cancelled = false;
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        if (cancelled) {
          return;
        }
        const scroller = bookTreeScrollRef.current;
        const target = scroller?.querySelector(`[data-search-anchor="${pendingSearch.key}"]`) as HTMLElement | null;
        if (target && scroller) {
          centerElementInScroller(target, scroller);
        }
        setPendingSearch(null);
      });
    });
    return () => {
      cancelled = true;
    };
  }, [
    expandedReasoningSections,
    expandedSectionIds,
    isMinimized,
    isOpen,
    pendingSearch,
    treeBySectionId,
  ]);

  const searchOptions = useMemo<SearchComboboxOption[]>(() => {
    if (!hasSearchQuery) {
      return [];
    }
    return searchResults.map((result) => ({
      id: result.key,
      className: "source-viewer-search-result",
      content: (
        <>
          <span className="source-viewer-search-result-index">#{result.sectionIndex}</span>
          <span className="source-viewer-search-result-text">
            {result.matchField === "reasoning" && <strong>[History] </strong>}
            {renderHighlightedText(result.snippet, normalizedSearchQuery)}
          </span>
        </>
      ),
      onActivate: () => revealSearchResult(result),
    }));
  }, [hasSearchQuery, normalizedSearchQuery, searchResults]);

  if (!isOpen) {
    return null;
  }

  const expansionKeyFor = (sectionId: string, section?: BookSection | null) => {
    if (section) {
      return `align:${alignKey(section)}`;
    }
    for (const view of fileViews) {
      const found = view.tree.sectionById.get(sectionId);
      if (found) {
        return `align:${alignKey(found)}`;
      }
    }
    return null;
  };

  const isTreeIdExpanded = (sectionId: string, section?: BookSection | null) => {
    if (expandedSectionIds.has(sectionId)) {
      return true;
    }
    const key = expansionKeyFor(sectionId, section);
    return Boolean(key && expandedSectionIds.has(key));
  };

  const toggleSection = (sectionId: string) => {
    const section = treeBySectionId.get(sectionId)?.sectionById.get(sectionId) ?? null;
    const key = expansionKeyFor(sectionId, section);
    setExpandedSectionIds((previous) => {
      const next = new Set(previous);
      const open = previous.has(sectionId) || (key ? previous.has(key) : false);
      if (open) {
        next.delete(sectionId);
        if (key) {
          next.delete(key);
        }
      } else {
        next.add(sectionId);
        if (key) {
          next.add(key);
        }
      }
      return next;
    });
  };

  const allExpansionIds = () => {
    const ids: string[] = [];
    for (const view of fileViews) {
      ids.push(view.fileId);
      for (const [sectionId, section] of view.tree.sectionById) {
        ids.push(sectionId);
        const key = expansionKeyFor(sectionId, section);
        if (key) {
          ids.push(key);
        }
      }
    }
    return ids;
  };

  const toggleSubtree = (sectionId: string) => {
    const tree = treeBySectionId.get(sectionId);
    const descendants = tree?.collectDescendants(sectionId) ?? [];
    const section = tree?.sectionById.get(sectionId) ?? null;
    const key = expansionKeyFor(sectionId, section);

    setExpandedSectionIds((previous) => {
      const next = new Set(previous);
      const currentlyOpen = previous.has(sectionId) || (key ? previous.has(key) : false);

      if (currentlyOpen) {
        next.delete(sectionId);
        if (key) {
          next.delete(key);
        }
        for (const descendantId of descendants) {
          next.delete(descendantId);
          const descendantKey = expansionKeyFor(descendantId, tree?.sectionById.get(descendantId));
          if (descendantKey) {
            next.delete(descendantKey);
          }
        }
      } else {
        next.add(sectionId);
        if (key) {
          next.add(key);
        }
        for (const descendantId of descendants) {
          next.add(descendantId);
          const descendantKey = expansionKeyFor(descendantId, tree?.sectionById.get(descendantId));
          if (descendantKey) {
            next.add(descendantKey);
          }
        }
      }

      return next;
    });
  };

  const handleSingleTitleClick = (sectionId: string) => {
    setActiveSectionIndex(sectionId);
    toggleSection(sectionId);
  };

  const handleDoubleTitleClick = (sectionId: string) => {
    setActiveSectionIndex(sectionId);
    toggleSubtree(sectionId);
  };

  const handleTitleClick = (
    event: ReactMouseEvent<HTMLButtonElement>,
    sectionId: string,
  ) => {
    if (hasSearchQuery) {
      handleSingleTitleClick(sectionId);
      return;
    }

    if (event.shiftKey) {
      handleDoubleTitleClick(sectionId);
      return;
    }

    handleSingleTitleClick(sectionId);
  };

  const viewForSection = (sectionId: string) => {
    return fileViews.find((view) => (
      view.fileId === sectionId
      || view.tree.sectionById.has(sectionId)
      || view.tree.parentById.has(sectionId)
    )) ?? null;
  };

  const compareTargets = (sectionId: string): string[] => {
    const ids = new Set<string>([sectionId]);
    const tree = treeBySectionId.get(sectionId);
    for (const id of tree?.collectDescendants(sectionId) ?? []) {
      ids.add(id);
    }
    const view = viewForSection(sectionId);
    if (!view) {
      return [...ids];
    }
    if (sectionId === view.fileId) {
      for (const sections of Object.values(view.byVersion)) {
        for (const section of sections) {
          ids.add(sectionNodeId(section));
        }
      }
      return [...ids];
    }
    const displaySection = view.tree.sectionById.get(sectionId);
    const key = displaySection ? alignKey(displaySection) : null;
    if (!key) {
      return [...ids];
    }
    for (const versionTree of view.treesByVersion.values()) {
      const match = [...versionTree.sectionById.values()].find((section) => alignKey(section) === key);
      if (!match) {
        continue;
      }
      const matchId = sectionNodeId(match);
      ids.add(matchId);
      for (const descendantId of versionTree.collectDescendants(matchId)) {
        ids.add(descendantId);
      }
    }
    return [...ids];
  };

  const commitComparePair = (targets: string[], pair: ComparePair) => {
    setCompareById((previous) => {
      const next = new Map(previous);
      for (const id of targets) {
        next.set(id, pair);
      }
      return next;
    });
    setDraftCompareById((previous) => {
      const next = new Map(previous);
      for (const id of targets) {
        next.set(id, pair);
      }
      return next;
    });
  };

  const applyCompare = (sectionId: string, pair: ComparePair) => {
    if (!canCompare(pair.left, pair.right)) {
      return;
    }
    commitComparePair(compareTargets(sectionId), pair);
  };

  const updateLocalCompareDraft = (sectionId: string, nextPair: ComparePair) => {
    setDraftCompareById((previous) => {
      const next = new Map(previous);
      next.set(sectionId, nextPair);
      return next;
    });
    setCompareById((previous) => {
      const current = previous.get(sectionId);
      if (!current || !canCompare(current.left, current.right)) {
        return previous;
      }
      const next = new Map(previous);
      if (canCompare(nextPair.left, nextPair.right)) {
        next.set(sectionId, nextPair);
      } else {
        next.delete(sectionId);
      }
      return next;
    });
  };

  const resolveCompareBase = (versions: string[], fileVersion?: string): string => {
    if (compareBaseVersion && versions.includes(compareBaseVersion)) {
      return compareBaseVersion;
    }
    if (fileVersion && versions.includes(fileVersion)) {
      return fileVersion;
    }
    return versions[versions.length - 1] || "";
  };

  const clearCompare = (sectionId: string, versions?: string[], fileVersion?: string) => {
    const targets = new Set(compareTargets(sectionId));
    setCompareById((previous) => {
      const next = new Map(previous);
      for (const id of targets) {
        next.delete(id);
      }
      return next;
    });
    const resetPair = versions
      ? comparePairFromBase(resolveCompareBase(versions, fileVersion), versions)
      : null;
    setDraftCompareById((previous) => {
      const next = new Map(previous);
      for (const id of targets) {
        if (resetPair) {
          next.set(id, resetPair);
        } else {
          next.delete(id);
        }
      }
      return next;
    });
  };

  const renderDiffStat = (sectionId: string, comparing: boolean): ReactElement | null => {
    if (!comparing) {
      return null;
    }
    const counts = diffCountsBySectionId.get(sectionId);
    if (!counts || (counts.added <= 0 && counts.removed <= 0)) {
      return null;
    }
    return (
      <span
        className="book-diff-stat"
        data-testid={`book-diff-stat-${sectionId}`}
        aria-hidden="true"
      >
        {counts.added > 0 ? <span className="book-diff-stat-add">+{counts.added}</span> : null}
        {counts.removed > 0 ? <span className="book-diff-stat-del">-{counts.removed}</span> : null}
      </span>
    );
  };

  const renderDiffChunks = (
    chunks: DiffChunk[],
    side: "left" | "right",
    anchorBase: string,
    file: BookFile,
    version: string,
    fallbackSections: BookSection[],
    currentSectionId: string,
  ) => (
    <p className={`book-diff-pane book-diff-${side}`}>
      {chunks.map((chunk, chunkIndex) => {
        const className = chunk.added ? "book-diff-add" : chunk.removed ? "book-diff-del" : undefined;
        const text = renderBookContent(
          chunk.value,
          normalizedSearchQuery,
          `${anchorBase}-${chunkIndex}`,
          {
            fileName: file.file_name,
            version,
            onCiteClick: (articleId, event) => {
              event.stopPropagation();
              handleCiteClick(articleId, file, version, fallbackSections);
            },
            onArticleClick: (articleId, event) => {
              handleArticleClick(articleId, event, file, version, fallbackSections, currentSectionId);
            },
          },
        );
        return className ? (
          <span key={`${anchorBase}-${chunkIndex}`} className={className}>{text}</span>
        ) : (
          <span key={`${anchorBase}-${chunkIndex}`}>{text}</span>
        );
      })}
    </p>
  );

  const renderCompareControls = (
    sectionId: string,
    versions: string[],
    fileVersion?: string,
  ): ReactElement | null => {
    if (!enableCompare || versions.length < 2) {
      return null;
    }
    const baseVersion = resolveCompareBase(versions, fileVersion);
    const others = versions.filter((version) => version && version !== baseVersion);
    if (!others.length) {
      return null;
    }
    const active = compareById.get(sectionId);
    const fallback = comparePairFromBase(baseVersion, versions);
    const draft = draftCompareById.get(sectionId) ?? active ?? fallback;
    if (!draft) {
      return null;
    }
    const target = others.includes(draft.left) ? draft.left : others[others.length - 1];
    const pair = { left: target, right: baseVersion };
    const comparing = Boolean(active && canCompare(active.left, active.right));
    return (
      <div className="book-section-path-row">
        <div className="book-compare-controls">
          {comparing ? (
            <button
              type="button"
              className="book-compare-clear"
              aria-label="Turn off version comparison"
              title="Show selected version"
              onClick={() => clearCompare(sectionId, versions, fileVersion)}
            >
              <Icon name="close" label="Turn off version comparison" showLabel={false} />
            </button>
          ) : (
            <button
              type="button"
              className="book-compare-apply"
              disabled={!canCompare(pair.left, pair.right)}
              onClick={() => applyCompare(sectionId, pair)}
            >
              Compare to
            </button>
          )}
          <label className="book-compare-label">
            <span className="visually-hidden">Compare to version</span>
            <select
              aria-label="Compare to version"
              value={target}
              onChange={(event) => {
                updateLocalCompareDraft(sectionId, { left: event.target.value, right: baseVersion });
              }}
            >
              {others.map((version) => (
                <option key={`compare-${sectionId}-${version}`} value={version}>{version}</option>
              ))}
            </select>
          </label>
        </div>
      </div>
    );
  };

  const renderVersionPicker = (
    view: (typeof fileViews)[number],
    heading: string,
  ): ReactElement | null => {
    const options = view.file.version_options ?? [];
    const main = options.find((option) => option.is_main);
    const active = options.find((option) => option.version === view.activeVersion);
    const onMain = Boolean(active?.is_main);
    return (
      <div className="book-version-picker" onClick={(event) => event.stopPropagation()}>
        <select
          aria-label={`Version of ${heading}`}
          data-testid={`book-version-select-${view.file.file_name}`}
          className={`book-version-select ${onMain ? "is-main" : ""} ${active && isUncitedVersion(active) ? "is-uncited" : ""}`}
          value={view.activeVersion}
          title={active ? versionOptionTitle(active) : undefined}
          onChange={(event) => selectFileVersion(view.fileId, event.target.value)}
        >
          {options.map((option) => (
            <option
              key={`${view.fileId}-${option.version}`}
              value={option.version}
              disabled={!option.available || !view.byVersion[option.version]}
              className={[
                option.is_main ? "is-main" : "",
                isUncitedVersion(option) ? "is-uncited" : "",
                option.available ? "" : "is-unavailable",
              ].filter(Boolean).join(" ")}
              title={versionOptionTitle(option)}
            >
              {versionOptionLabel(option)}
            </option>
          ))}
        </select>
        {main && !onMain && main.available && view.byVersion[main.version] ? (
          <button
            type="button"
            className="book-version-main-button"
            title={`Back to the main version (${main.version})`}
            onClick={() => selectFileVersion(view.fileId, main.version)}
          >
            Main {main.version}
          </button>
        ) : null}
      </div>
    );
  };

  const renderSectionTree = (
    sectionId: string,
    depth: number,
    tree: SectionTree,
    view: (typeof fileViews)[number],
  ): ReactElement | null => {
    const section = tree.sectionById.get(sectionId);
    if (!section) return null;

    const children = tree.childrenById.get(sectionId) ?? [];
    const isOpen = isTreeIdExpanded(sectionId, section);
    const headingLevel = Math.max(1, Math.min(6, section.metadata.heading_level || 1));
    const isActive = activeSectionIndex === sectionId;
    const sectionReasoning = section.agent_reasoning ?? [];
    const hasSectionReasoning = sectionReasoning.length > 0;
    const reasoningExpanded = expandedReasoningSections.has(sectionId);
    const comparePair = compareById.get(sectionId) ?? null;
    const comparing = Boolean(comparePair && canCompare(comparePair.left, comparePair.right));
    const union = view.unionById.get(sectionId);
    const comparedSides = comparing && comparePair
      ? resolveComparedSides(
        section,
        union,
        view.byVersion[comparePair.left],
        view.byVersion[comparePair.right],
        comparePair.right,
      )
      : null;
    const leftSection = comparedSides?.left ?? null;
    const latestSection = lookupAligned(view.byVersion[view.file.version] ?? view.file.sections, section);
    const rightSection = comparing ? (comparedSides?.right ?? null) : (latestSection ?? section);
    const presence: Presence | null = comparing
      ? (union?.presence ?? (leftSection && rightSection ? "both" : rightSection ? "added" : "deleted"))
      : null;
    const compareCacheKey = comparePair
      ? `${view.file.file_name}|${comparePair.left}|${comparePair.right}`
      : "";
    const payloadSection = comparePair
      ? diffPayloads.get(compareCacheKey)?.sections[alignKey(section)]
      : undefined;

    const toggleReasoningSection = () => {
      setExpandedReasoningSections((previous) => {
        const next = new Set(previous);
        if (next.has(sectionId)) {
          next.delete(sectionId);
        } else {
          next.add(sectionId);
        }
        return next;
      });
    };

    return (
      <div
        key={`section-tree-${sectionId}`}
        ref={(element) => {
          sectionRefs.current[sectionId] = element;
        }}
        data-section-id={sectionId}
        className={`book-tree-node depth-${Math.min(depth, 8)} ${isActive ? "active" : ""}`}
      >
        <div className="book-tree-header-row">
          <button
            type="button"
            className="book-tree-toggle interactive"
            title="Shift+click to fold or unfold all nested children"
            onClick={(event) => {
              event.stopPropagation();
              handleTitleClick(event, sectionId);
            }}
            aria-label={isOpen ? "Collapse section" : "Expand section"}
          >
            <FoldTriangle expanded={isOpen} />
          </button>

          <button
            type="button"
            className={`book-section-title heading-level-${headingLevel}`}
            aria-label={section.metadata.title}
            onClick={(event) => handleTitleClick(event, sectionId)}
          >
            <span className="book-section-title-main">
              <span className={presence === "added" ? "book-title-added" : presence === "deleted" ? "book-title-deleted" : undefined}>
                {renderHighlightedText(section.metadata.title, normalizedSearchQuery, `${sectionId}-title`)}
              </span>
              {renderDiffStat(sectionId, comparing)}
            </span>
            {presence === "added" && <span className="book-presence-badge added">Added</span>}
            {presence === "deleted" && <span className="book-presence-badge deleted">Del</span>}
          </button>

          {enableLinkedNodes && sourceUsageIds.has(section.metadata.source_id || String(section.metadata.index)) && (
            <button
              type="button"
              className="book-section-index-button"
              data-testid={`book-linked-nodes-${section.metadata.source_id || section.metadata.index}`}
              onClick={(event) => {
                event.stopPropagation();
                onIndexClick(section.metadata.source_id || String(section.metadata.index));
              }}
              title="Show Linked Nodes"
            >
              Show Linked Nodes
            </button>
          )}
        </div>

        {isOpen && (
          <div className="book-tree-content">
            {renderCompareControls(sectionId, view.versions, view.file.version)}
            {comparing && !payloadSection ? (
              <p className="book-diff-loading">Loading diff…</p>
            ) : comparing && payloadSection ? (
              <div className="book-diff">
                {presence === "added" || !leftSection ? (
                  <p className="book-diff-pane book-diff-empty">Not in {comparePair?.left}</p>
                ) : (
                  renderDiffChunks(
                    payloadSection.left_chunks,
                    "left",
                    `${sectionId}-left`,
                    view.file,
                    comparePair?.left || view.file.version,
                    view.byVersion[comparePair?.left || view.file.version] ?? view.file.sections,
                    sectionId,
                  )
                )}
                {presence === "deleted" || !rightSection ? (
                  <p className="book-diff-pane book-diff-empty">Not in {comparePair?.right}</p>
                ) : (
                  renderDiffChunks(
                    payloadSection.right_chunks,
                    "right",
                    `${sectionId}-right`,
                    view.file,
                    comparePair?.right || view.file.version,
                    view.byVersion[comparePair?.right || view.file.version] ?? view.file.sections,
                    sectionId,
                  )
                )}
              </div>
            ) : view.file.original_format === "markdown" ? (
              <MarkdownView
                source={normalizeBookNewlines((latestSection ?? section).page_content)}
                marks={markdownSearchMarks(
                  sectionId,
                  normalizeBookNewlines((latestSection ?? section).page_content),
                  normalizedSearchQuery,
                )}
                citations={{
                  fileName: (latestSection ?? section).metadata.file_name || view.file.file_name,
                  version: (latestSection ?? section).metadata.version || view.file.version,
                  articleDomId: (articleId) => articleAnchorId(
                    (latestSection ?? section).metadata.file_name || view.file.file_name,
                    (latestSection ?? section).metadata.version || view.file.version,
                    articleId,
                  ),
                  onCiteClick: (articleId, event) => {
                    event.stopPropagation();
                    const displayed = latestSection ?? section;
                    handleCiteClick(
                      articleId,
                      view.file,
                      displayed.metadata.version || view.file.version,
                      view.byVersion[displayed.metadata.version || view.file.version] ?? view.file.sections,
                    );
                  },
                  onArticleClick: (articleId, event) => {
                    const displayed = latestSection ?? section;
                    handleArticleClick(
                      articleId,
                      event,
                      view.file,
                      displayed.metadata.version || view.file.version,
                      view.byVersion[displayed.metadata.version || view.file.version] ?? view.file.sections,
                      sectionId,
                    );
                  },
                }}
                testId={`book-markdown-${sectionId}`}
              />
            ) : (
              sectionParagraphs((latestSection ?? section).page_content).map((paragraph, paragraphIndex) => (
                <p key={`paragraph-${sectionId}-${paragraphIndex}`}>
                  {renderBookContent(
                    paragraph,
                    normalizedSearchQuery,
                    `${sectionId}-content-${paragraphIndex}`,
                    {
                      fileName: (latestSection ?? section).metadata.file_name || view.file.file_name,
                      version: (latestSection ?? section).metadata.version || view.file.version,
                      onCiteClick: (articleId, event) => {
                        event.stopPropagation();
                        const displayed = latestSection ?? section;
                        handleCiteClick(
                          articleId,
                          view.file,
                          displayed.metadata.version || view.file.version,
                          view.byVersion[displayed.metadata.version || view.file.version] ?? view.file.sections,
                        );
                      },
                      onArticleClick: (articleId, event) => {
                        const displayed = latestSection ?? section;
                        handleArticleClick(
                          articleId,
                          event,
                          view.file,
                          displayed.metadata.version || view.file.version,
                          view.byVersion[displayed.metadata.version || view.file.version] ?? view.file.sections,
                          sectionId,
                        );
                      },
                    },
                  )}
                </p>
              ))
            )}

            {enableSectionHistory && hasSectionReasoning && (
              <SectionReasoningPanel
                sectionId={sectionId}
                messages={sectionReasoning}
                expanded={reasoningExpanded}
                onToggle={toggleReasoningSection}
                searchQuery={normalizedSearchQuery}
                onGraphWriteClick={onGraphWriteClick}
                onGraphWriteDoubleClick={onGraphWriteDoubleClick}
                onGraphWriteMiddleClick={onGraphWriteMiddleClick}
              />
            )}

            {children.length > 0 && (
              <div className="book-tree-children">
                {children.map((childId) => renderSectionTree(childId, depth + 1, tree, view))}
              </div>
            )}
          </div>
        )}
      </div>
    );
  };

  const canFoldTree = !loading && !error && !emptyMessage && fileViews.length > 0;
  const foldExtra = canFoldTree && !isMinimized ? (
    <FoldAllButtons
      onFoldAll={() => setExpandedSectionIds(new Set())}
      onUnfoldAll={() => setExpandedSectionIds(new Set(allExpansionIds()))}
      foldTestId="literature-tree-fold-all"
      unfoldTestId="literature-tree-unfold-all"
    />
  ) : null;

  const searchExtra = showSearchControl ? (
          <SearchCombobox
            ref={searchInputRef}
            className="source-viewer-search"
            style={{ width: `${searchControlWidth}px` }}
            testId={embedded ? "extractor-document-search" : "source-viewer-search"}
            value={searchQuery}
            onChange={(nextValue) => {
              setSearchQuery(nextValue);
              setIsSearchActive(true);
              if (SEARCH_DEBOUNCE_MS === 0) {
                setDebouncedSearchQuery(nextValue);
              }
            }}
            open={isSearchActive && hasSearchQuery}
            onOpenChange={(next) => {
              setIsSearchActive(next);
            }}
            placeholder="Search titles and text"
            inputLabel="Search source"
            inputId={embedded ? "extractor-document-search-input" : "source-viewer-search-input"}
            inputClassName="source-viewer-search-input"
            mode="jump"
            resultsDisplay="popup"
            toolbar={
              <button
                type="button"
                className={`source-viewer-search-mode mode-${reasoningSearchMode}`}
                onClick={cycleReasoningSearchMode}
              >
                Section use history: {reasoningSearchMode === "exclude" ? "Exclude" : reasoningSearchMode === "include" ? "Include" : "Only"}
              </button>
            }
            toolbarLabel="Source search filters"
            options={searchOptions}
            emptyContent={
              hasSearchQuery
                ? (
                    <div className="source-viewer-search-empty">
                      {isSearchRunning && searchResults.length === 0 ? "Searching…" : "No matches found."}
                    </div>
                  )
                : undefined
            }
            extra={
              showMinLengthWarning
                ? <div className="source-viewer-search-warning">Min 3 letters needed</div>
                : null
            }
            listLabel="Source search results"
            listClassName="source-viewer-search-popover source-viewer-search-results"
            closeOnActivate
            autoOpenOnFocus
            showClear={false}
            onRequestContentFocus={() => {
              bookTreeScrollRef.current?.focus();
            }}
          />
        ) : null;

  return (
    <FloatingWindow
      open={isOpen}
      title={title}
      headerLeading={headerLeading}
      headerExtra={searchExtra}
      isHeaderDragTarget={isLiteratureHeaderDragTarget}
      topInset={topInset}
      maximizedLeftInset={maximizedLeftInset}
      maximizedRightInset={maximizedRightInset}
      maximizeRequestToken={maximizeRequestToken}
      expandRequestToken={expandRequestToken}
      openMaximized={openMaximizedProp ?? !embedded}
      embedded={embedded}
      minWidth={MIN_WIDTH}
      minHeight={MIN_HEIGHT}
      minimizedWidth={MINIMIZED_WIDTH}
      minimizedHeight={MINIMIZED_HEIGHT}
      headerRef={headerRef}
      testId={embedded ? "extractor-document-pane" : "source-viewer"}
      onClose={onClose}
      onMinimizedChange={setIsMinimized}
    >
            {loading && <div className="source-viewer-state">Loading source…</div>}
            {!loading && error && <div className="source-viewer-state error">{error}</div>}
            {!loading && !error && emptyMessage && (
              <div className="source-viewer-state" data-testid="source-viewer-empty">{emptyMessage}</div>
            )}
            {!loading && !error && !emptyMessage && (
              <div className="book-tree-scroll" ref={bookTreeScrollRef} tabIndex={-1}>
                {foldExtra}
                {fileViews.map((view) => {
                  const isOpen = expandedSectionIds.has(view.fileId);
                  const isActive = activeSectionIndex === view.fileId;
                  const children = view.tree.childrenById.get(view.fileId) ?? [];
                  const heading = view.file.file_name || view.file.virtual_path || "Literature";
                  const fileComparePair = compareById.get(view.fileId);
                  const fileComparing = Boolean(fileComparePair && canCompare(fileComparePair.left, fileComparePair.right));
                  return (
                    <div
                      key={view.fileId}
                      className={`book-tree-node book-file-root depth-0 ${isActive ? "active" : ""}`}
                      ref={(element) => {
                        sectionRefs.current[view.fileId] = element;
                      }}
                    >
                      <div className="book-tree-header-row">
                        <button
                          type="button"
                          className="book-tree-toggle interactive"
                          title="Shift+click to fold or unfold all nested children"
                          onClick={(event) => {
                            event.stopPropagation();
                            handleTitleClick(event, view.fileId);
                          }}
                          aria-label={isOpen ? "Collapse source" : "Expand source"}
                        >
                          <FoldTriangle expanded={isOpen} />
                        </button>
                        <button
                          type="button"
                          className="book-section-title heading-level-1"
                          aria-label={heading}
                          onClick={(event) => handleTitleClick(event, view.fileId)}
                        >
                          <span className="book-section-title-main">
                            <span>{heading}</span>
                            {!enableCompare && view.file.version && !view.file.version_options?.length ? (
                              <span
                                className="book-file-version"
                                data-testid="book-file-version"
                                title={view.versions.length > 1
                                  ? `Graph cites editions ${view.versions.join(", ")}; showing ${view.file.version}`
                                  : `Edition used by this graph`}
                              >
                                {view.file.version}
                              </span>
                            ) : null}
                            {renderDiffStat(view.fileId, fileComparing)}
                          </span>
                        </button>
                        {!enableCompare && view.file.version_options?.length ? renderVersionPicker(view, heading) : null}
                      </div>
                      {isOpen && (
                        <div className="book-tree-content">
                          {renderCompareControls(view.fileId, view.versions, view.file.version)}
                          <div className="book-tree-children">
                            {children.map((childId) => renderSectionTree(childId, 1, view.tree, view))}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

          {articlePicker && (
            <div
              className="book-citation-picker"
              role="listbox"
              aria-label="Chapters that cite this article"
              data-testid="book-citation-picker"
              style={{ left: articlePicker.left, top: articlePicker.top }}
              onClick={(event) => event.stopPropagation()}
            >
              {articlePicker.destinations.map((destination) => (
                <button
                  key={destination.section_id}
                  type="button"
                  role="option"
                  className="book-citation-picker-item"
                  onClick={() => jumpToSection(destination.section_id)}
                >
                  {destination.title}
                </button>
              ))}
            </div>
          )}
    </FloatingWindow>
  );
}