import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from "react";

import { searchRegistry } from "../searchRegistry";

import { GraphCanvas } from "./GraphCanvas";
import { GraphSideDrawer } from "./GraphSideDrawer";
import { LegendPanel } from "./LegendPanel";
import { PaneLoadingBar } from "./PaneLoadingBar";
import { PaneSplit } from "./PaneSplit";
import { SearchPanel, searchCandidatesToOptions } from "./SearchPanel";
import { useEscapeToClose } from "../hooks/useEscapeToClose";
import {
  clampNodeFontSize,
  NODE_FONT_SIZE_MAX,
  NODE_FONT_SIZE_MIN,
  readStoredNodeFontSize,
  writeStoredNodeFontSize,
} from "../utils/graphNodeLabels";
import { canonicalNodeType, mostPopularNodeType, nodeTypeColor } from "../constants";
import { useDebouncedValue } from "../hooks/useDebouncedValue";
import { useHighlightController, type RankedNodeMatch } from "../hooks/useHighlightController";
import type {
  GraphFitRequest,
  GraphNodeFocusRequest,
  GraphResponse,
  SourcePayload,
} from "../types";
import { sectionTitleForSource } from "../utils/sourceTitle";
import {
  EMPTY_NODE_FOCUS_REQUEST,
  nextNodeFocusRequest,
} from "../utils/graphCameraFocus";
import {
  clampSearchResultsHeightRatio,
  DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
  splitTrackTemplate,
} from "../utils/uiPreferences";
import {
  buildFoldedDisplayGraph,
  collectVisibleNodeIds,
  emptyFoldExpansion,
  expansionForIncomingSubtree,
  type FoldExpansion,
  expansionFromVisibleNodes,
  foldClusterAwayFromRoot,
  incomingChildrenByType,
  shortestPathFromVisible,
  isFoldCounterId,
  isFoldCounterNode,
  outgoingParentsByType,
  type FoldNeighborSide,
} from "../utils/graphFold";

const SEARCH_DEBOUNCE_MS = 500;
const INITIAL_FIT_REQUEST: GraphFitRequest = { ids: [], token: 0 };
const SOURCE_QUERY_PREFIX = "sources:";
const HIDEABLE_SINGLE_NODE_TYPES = new Set(["ECG"]);

function toSourceQuery(id: string | number): string {
  return `${SOURCE_QUERY_PREFIX}${id}`;
}

type GraphMainPaneProps = {
  selectedGraphPath: string;
  graph: GraphResponse | null;
  /** Full unscoped graph used for search. Defaults to `graph`. */
  searchGraph?: GraphResponse | null;
  /** Left-panel selection that roots the folded graph. Graph clicks do not change this. */
  foldRootId?: string | null;
  loading: boolean;
  error: string | null;
  selectedNodeId: string | null;
  selectedEdgeId: string | null;
  externalHighlightedNodeIds: Set<string>;
  externalHighlightedEdgeIds: Set<string>;
  externalFitRequest: GraphFitRequest;
  /** Tokenized single-node focus from Triggered Rules (same handler as Node Search). */
  externalNodeFocusRequest?: GraphNodeFocusRequest;
  /** Tokenized search query injected from outside (e.g. Triggered Rules double-click). */
  externalSearchRequest?: { query: string; token: number } | null;
  /** Tokenized pin as fold root from outside (e.g. Source Viewer node-button double-click). */
  externalPinRequest?: GraphNodeFocusRequest;
  searchResultsHeightRatio?: number;
  searchResultsOpenHeightRatio?: number;
  searchHotkeyEnabled?: boolean;
  /** Tab id used to register this pane's search box for Ctrl+F. */
  searchTabId?: string;
  onViewChange?: (view: Record<string, unknown>) => void;
  sources?: Record<string, SourcePayload>;
  onSearchResultsHeightRatioChange?: (ratio: number) => void;
  onSearchResultsHeightRatioCommit?: () => void;
  onNodeClick: (nodeId: string) => void;
  onEdgeClick: (edgeId: string) => void;
  onCanvasClick: () => void;
  /** Extra selection chrome to drop with Esc (pins, overlays). Canvas click only clears details. */
  onDismissSelection?: () => void;
  /**
   * Runs on Escape while a node or edge is selected, before that selection is cleared.
   * Return true to consume the key (for example to drop sticky plot guides first).
   */
  onBeforeDismissSelection?: () => boolean;
  /** Clinician case-session workspace: progress uses StageProgress instead of PaneLoadingBar. */
  caseSessionMode?: boolean;
};

export function GraphMainPane({
  selectedGraphPath,
  graph,
  searchGraph = null,
  foldRootId = null,
  loading,
  error,
  selectedNodeId,
  selectedEdgeId,
  externalHighlightedNodeIds,
  externalHighlightedEdgeIds,
  externalFitRequest,
  externalNodeFocusRequest = EMPTY_NODE_FOCUS_REQUEST,
  externalSearchRequest = null,
  externalPinRequest = EMPTY_NODE_FOCUS_REQUEST,
  searchResultsHeightRatio,
  searchResultsOpenHeightRatio,
  searchHotkeyEnabled = true,
  searchTabId = "graph",
  onViewChange,
  sources = {},
  onSearchResultsHeightRatioChange,
  onSearchResultsHeightRatioCommit,
  onNodeClick,
  onEdgeClick,
  onCanvasClick,
  onDismissSelection,
  onBeforeDismissSelection,
  caseSessionMode = false,
}: GraphMainPaneProps) {
  const [searchValue, setSearchValue] = useState("");
  const [nodeFontSize, setNodeFontSize] = useState(readStoredNodeFontSize);
  const debouncedSearch = useDebouncedValue(searchValue, SEARCH_DEBOUNCE_MS);
  const [nodeFocusRequest, setNodeFocusRequest] =
    useState<GraphNodeFocusRequest>(EMPTY_NODE_FOCUS_REQUEST);
  const [fitRequest, setFitRequest] = useState<GraphFitRequest>(INITIAL_FIT_REQUEST);
  const lastFitRequestTokenRef = useRef(fitRequest.token);
  const lastExternalFitTokenRef = useRef(0);
  const fitSourceRef = useRef<"search" | "external">("external");
  const lastExternalNodeFocusTokenRef = useRef(0);
  const lastExternalSearchTokenRef = useRef(0);
  const lastExternalPinTokenRef = useRef(0);
  const pendingSearchFocusRef = useRef(false);
  const [searchResults, setSearchResults] = useState<RankedNodeMatch[]>([]);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const graphBodyRef = useRef<HTMLDivElement | null>(null);
  const [searchSplitDragging, setSearchSplitDragging] = useState(false);
  const pendingFocusNodeIdRef = useRef<string | null>(null);
  const [localFoldRootId, setLocalFoldRootId] = useState<string | null>(null);
  const [foldExpansion, setFoldExpansion] = useState<FoldExpansion>(emptyFoldExpansion);
  const [pinnedVisibleIds, setPinnedVisibleIds] = useState<Set<string>>(() => new Set());
  const catalogGraph = searchGraph ?? graph;
  useEffect(() => {
    onViewChange?.({
      selection: { nodeId: selectedNodeId, edgeId: selectedEdgeId },
    });
  }, [onViewChange, selectedEdgeId, selectedNodeId]);
  const effectiveFoldRootId = localFoldRootId ?? foldRootId ?? null;
  const foldUniverse = catalogGraph ?? graph;

  const displayGraph = useMemo(() => {
    const source = graph && graph.nodes.length > 0 ? graph : (catalogGraph ?? graph);
    if (!source) return source;

    if (effectiveFoldRootId) {
      const universe = foldUniverse && foldUniverse.nodes.length > 0 ? foldUniverse : source;
      return buildFoldedDisplayGraph(
        universe,
        effectiveFoldRootId,
        foldExpansion,
        pinnedVisibleIds,
      );
    }

    const connectedNodeIds = new Set<string>();
    for (const edge of source.edges) {
      connectedNodeIds.add(edge.from);
      connectedNodeIds.add(edge.to);
    }

    const visibleNodes = source.nodes.filter((node) => {
      if (connectedNodeIds.has(node.id)) return true;
      const nodeType = canonicalNodeType(node.type);
      return !HIDEABLE_SINGLE_NODE_TYPES.has(nodeType);
    });

    return {
      ...source,
      meta: {
        ...source.meta,
        node_count: visibleNodes.length,
        edge_count: source.edges.length,
      },
      nodes: visibleNodes,
    };
  }, [catalogGraph, effectiveFoldRootId, foldExpansion, foldUniverse, graph, pinnedVisibleIds]);

  const {
    highlightedNodeSet,
    highlightedEdgeSet,
    statusText,
    clearHighlights,
    searchNodes,
  } = useHighlightController(catalogGraph);

  const hasActiveSearch = !!searchValue.trim();

  const nodesById = useMemo(() => {
    const map = new Map<string, GraphResponse["nodes"][number]>();
    for (const node of displayGraph?.nodes ?? []) map.set(node.id, node);
    return map;
  }, [displayGraph]);

  const catalogNodesById = useMemo(() => {
    const map = new Map<string, GraphResponse["nodes"][number]>();
    for (const node of catalogGraph?.nodes ?? []) map.set(node.id, node);
    return map;
  }, [catalogGraph]);

  const edgesById = useMemo(() => {
    const map = new Map<string, GraphResponse["edges"][number]>();
    for (const edge of displayGraph?.edges ?? []) map.set(edge.id, edge);
    return map;
  }, [displayGraph]);

  const canvasHighlightedNodes = useMemo(() => {
    const merged = new Set<string>();
    for (const nodeId of externalHighlightedNodeIds) {
      if (nodesById.has(nodeId)) {
        merged.add(nodeId);
      }
    }
    if (hasActiveSearch) {
      for (const nodeId of highlightedNodeSet) {
        if (nodesById.has(nodeId)) {
          merged.add(nodeId);
        }
      }
    }
    return merged;
  }, [externalHighlightedNodeIds, hasActiveSearch, highlightedNodeSet, nodesById]);

  const canvasHighlightedEdges = useMemo(() => {
    const merged = new Set<string>();
    for (const edgeId of externalHighlightedEdgeIds) {
      if (edgesById.has(edgeId)) {
        merged.add(edgeId);
      }
    }
    if (hasActiveSearch) {
      for (const edgeId of highlightedEdgeSet) {
        if (edgesById.has(edgeId)) {
          merged.add(edgeId);
        }
      }
    }
    return merged;
  }, [edgesById, externalHighlightedEdgeIds, hasActiveSearch, highlightedEdgeSet]);

  if (fitRequest.token !== lastFitRequestTokenRef.current) {
    lastFitRequestTokenRef.current = fitRequest.token;
    if (fitRequest.token > 0) {
      fitSourceRef.current = "search";
    }
  }
  if (externalFitRequest.token !== lastExternalFitTokenRef.current) {
    lastExternalFitTokenRef.current = externalFitRequest.token;
    fitSourceRef.current = "external";
  }

  const canvasFitRequest = useMemo(() => {
    const source =
      nodeFocusRequest.token > 0
        ? INITIAL_FIT_REQUEST
        : fitSourceRef.current === "search"
          ? fitRequest
          : externalFitRequest;
    const visibleIds = source.ids.filter((id) => nodesById.has(id));
    return {
      ids: visibleIds,
      token: source.token,
    };
  }, [externalFitRequest, fitRequest, nodeFocusRequest.token, nodesById]);

  const sourceUsage = useMemo(() => {
    const catalog = catalogGraph ?? graph;
    const typesBySource = new Map<string, string[]>();
    for (const node of catalog?.nodes ?? []) {
      if (isFoldCounterNode(node)) {
        continue;
      }
      const type = canonicalNodeType(node.type);
      for (const sourceId of node.sources ?? []) {
        const key = String(sourceId);
        const types = typesBySource.get(key) ?? [];
        types.push(type);
        typesBySource.set(key, types);
      }
    }

    const visibleIds = new Set<string>();
    for (const node of displayGraph?.nodes ?? []) {
      if (isFoldCounterNode(node)) {
        continue;
      }
      for (const sourceId of node.sources ?? []) {
        visibleIds.add(String(sourceId));
      }
    }

    const entries = Array.from(visibleIds).map((id) => {
      const types = typesBySource.get(id) ?? [];
      return {
        id,
        count: types.length,
        color: nodeTypeColor(mostPopularNodeType(types)),
      };
    });
    entries.sort((a, b) => {
      const ai = Number(a.id);
      const bi = Number(b.id);
      if (Number.isFinite(ai) && Number.isFinite(bi)) return ai - bi;
      return a.id.localeCompare(b.id);
    });
    return entries;
  }, [catalogGraph, displayGraph, graph]);

  useEffect(() => {
    const query = debouncedSearch.trim();
    if (!query) {
      setSearchResults([]);
      setNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
      clearHighlights();
      return;
    }

    const matches = searchNodes(query);
    const ids = matches.map((item) => item.id);
    setSearchResults(matches);
    setNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
    const isChildrenQuery = query.toLowerCase().startsWith("children:");
    const childrenNeedle = isChildrenQuery
      ? query.slice("children:".length).trim()
      : "";
    if (!isChildrenQuery) {
      setFitRequest((prev) => ({ ids, token: prev.token + 1 }));
    }
    if (childrenNeedle) {
      const universe = catalogGraph ?? graph;
      const seed = universe?.nodes.find(
        (node) =>
          node.id === childrenNeedle
          || node.label === childrenNeedle
          || node.id.toLowerCase() === childrenNeedle.toLowerCase()
          || node.label.toLowerCase() === childrenNeedle.toLowerCase(),
      );
      if (seed) {
        unfoldIncomingChildrenRef.current(seed.id);
      }
    }
  }, [catalogGraph, clearHighlights, debouncedSearch, graph, searchNodes]);

  useEffect(() => {
    setSearchValue("");
    setNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
    setFitRequest(INITIAL_FIT_REQUEST);
    setSearchResults([]);
    pendingFocusNodeIdRef.current = null;
    setLocalFoldRootId(null);
    setFoldExpansion(emptyFoldExpansion());
    setPinnedVisibleIds(new Set());
    clearHighlights();
  }, [selectedGraphPath, clearHighlights]);

  useEffect(() => {
    setLocalFoldRootId(null);
    setFoldExpansion(emptyFoldExpansion());
    setPinnedVisibleIds(new Set());
  }, [foldRootId]);

  useEffect(() => {
    const nodeId = pendingFocusNodeIdRef.current;
    if (!nodeId || !nodesById.has(nodeId)) {
      return;
    }
    pendingFocusNodeIdRef.current = null;
    setNodeFocusRequest((prev) => nextNodeFocusRequest(prev, nodeId));
  }, [displayGraph, nodesById]);

  const clearAll = useCallback(() => {
    setSearchValue("");
    setSearchResults([]);
    setNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
    clearHighlights();
  }, [clearHighlights]);

  const candidateItems = useMemo(() => {
    return searchResults.map((item) => {
      const node = catalogNodesById.get(item.id);
      const type = canonicalNodeType(node?.type);
      return {
        id: item.id,
        label: node?.label || item.id,
        color: nodeTypeColor(type),
      };
    });
  }, [catalogNodesById, searchResults]);

  const searchRatio = clampSearchResultsHeightRatio(
    searchResultsHeightRatio ?? DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
  );
  const searchChromeCollapsed = searchRatio <= 0;
  const graphCollapsed = searchRatio >= 1;
  const selectedNodeIdRef = useRef(selectedNodeId);
  const selectedEdgeIdRef = useRef(selectedEdgeId);
  const searchValueRef = useRef(searchValue);
  const searchChromeCollapsedRef = useRef(searchChromeCollapsed);
  const onCanvasClickRef = useRef(onCanvasClick);
  const onDismissSelectionRef = useRef(onDismissSelection);
  const onBeforeDismissSelectionRef = useRef(onBeforeDismissSelection);
  const onSearchResultsHeightRatioChangeRef = useRef(onSearchResultsHeightRatioChange);
  const onSearchResultsHeightRatioCommitRef = useRef(onSearchResultsHeightRatioCommit);
  const clearAllRef = useRef(clearAll);
  selectedNodeIdRef.current = selectedNodeId;
  selectedEdgeIdRef.current = selectedEdgeId;
  searchValueRef.current = searchValue;
  searchChromeCollapsedRef.current = searchChromeCollapsed;
  onCanvasClickRef.current = onCanvasClick;
  onDismissSelectionRef.current = onDismissSelection;
  onBeforeDismissSelectionRef.current = onBeforeDismissSelection;
  onSearchResultsHeightRatioChangeRef.current = onSearchResultsHeightRatioChange;
  onSearchResultsHeightRatioCommitRef.current = onSearchResultsHeightRatioCommit;
  clearAllRef.current = clearAll;

  const onGraphEscape = useCallback(() => {
    if (selectedNodeIdRef.current || selectedEdgeIdRef.current) {
      if (onBeforeDismissSelectionRef.current?.()) {
        return;
      }
      selectedNodeIdRef.current = null;
      selectedEdgeIdRef.current = null;
      onCanvasClickRef.current();
      onDismissSelectionRef.current?.();
      return;
    }
    const hasQuery = searchValueRef.current.trim().length > 0;
    if (!hasQuery && searchChromeCollapsedRef.current) {
      return;
    }
    clearAllRef.current();
    searchInputRef.current?.blur();
    if (!searchChromeCollapsedRef.current) {
      searchChromeCollapsedRef.current = true;
      onSearchResultsHeightRatioChangeRef.current?.(0);
      onSearchResultsHeightRatioCommitRef.current?.();
    }
  }, []);
  useEscapeToClose(
    searchHotkeyEnabled && (
      Boolean(selectedNodeId || selectedEdgeId)
      || !searchChromeCollapsed
      || searchValue.trim().length > 0
    ),
    onGraphEscape,
  );
  const openSearchRatio = clampSearchResultsHeightRatio(
    searchResultsOpenHeightRatio
      && searchResultsOpenHeightRatio > 0
      ? searchResultsOpenHeightRatio
      : DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
  );

  const revealSearchChrome = useCallback(() => {
    pendingSearchFocusRef.current = true;
    if (searchChromeCollapsed) {
      onSearchResultsHeightRatioChange?.(openSearchRatio);
      onSearchResultsHeightRatioCommit?.();
      return;
    }
    searchInputRef.current?.focus();
    searchInputRef.current?.select();
    pendingSearchFocusRef.current = false;
  }, [
    onSearchResultsHeightRatioChange,
    onSearchResultsHeightRatioCommit,
    openSearchRatio,
    searchChromeCollapsed,
  ]);

  const applySearchSplit = useCallback((clientY: number) => {
    const body = graphBodyRef.current;
    if (!body) {
      return;
    }
    const rect = body.getBoundingClientRect();
    if (rect.height <= 0) {
      return;
    }
    const next = clampSearchResultsHeightRatio((clientY - rect.top) / rect.height);
    onSearchResultsHeightRatioChange?.(next);
  }, [onSearchResultsHeightRatioChange]);

  const beginSearchSplitDrag = useCallback((event: PointerEvent<HTMLButtonElement>) => {
    event.preventDefault();
    setSearchSplitDragging(true);
    applySearchSplit(event.clientY);
    if (typeof event.currentTarget.setPointerCapture === "function") {
      event.currentTarget.setPointerCapture(event.pointerId);
    }
  }, [applySearchSplit]);

  const endSearchSplitDrag = useCallback(() => {
    if (!searchSplitDragging) {
      return;
    }
    setSearchSplitDragging(false);
    onSearchResultsHeightRatioCommit?.();
  }, [onSearchResultsHeightRatioCommit, searchSplitDragging]);

  useEffect(() => {
    if (!searchSplitDragging) {
      return;
    }

    function handleMove(event: globalThis.PointerEvent) {
      applySearchSplit(event.clientY);
    }

    function handleUp() {
      setSearchSplitDragging(false);
      onSearchResultsHeightRatioCommit?.();
    }

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [applySearchSplit, onSearchResultsHeightRatioCommit, searchSplitDragging]);

  const onSelectNode = useCallback((nodeId: string) => {
    if (isFoldCounterId(nodeId)) {
      return;
    }
    onNodeClick(nodeId);
  }, [onNodeClick]);

  const onSelectEdge = useCallback((edgeId: string) => {
    onEdgeClick(edgeId);
  }, [onEdgeClick]);

  const onTopSourceClick = useCallback((sourceId: string) => {
    const ids = (displayGraph?.source_to_nodes?.[sourceId] ?? [])
      .filter((id) => nodesById.has(id));
    setSearchValue(toSourceQuery(sourceId));
    setNodeFocusRequest(EMPTY_NODE_FOCUS_REQUEST);
    setFitRequest((prev) => ({ ids, token: prev.token + 1 }));
  }, [displayGraph, nodesById]);

  const visibleRealNodeIds = useCallback((): Set<string> => {
    return new Set(
      (displayGraph?.nodes ?? [])
        .filter((node) => !isFoldCounterNode(node))
        .map((node) => node.id),
    );
  }, [displayGraph]);

  const applyVisibleFold = useCallback((universe: NonNullable<typeof graph>, visible: Set<string>) => {
    const next = new Set(visible);
    if (effectiveFoldRootId) {
      next.add(effectiveFoldRootId);
    }
    setPinnedVisibleIds(next);
    setFoldExpansion(expansionFromVisibleNodes(universe, next));
  }, [effectiveFoldRootId]);

  const findNodeByChildrenNeedle = useCallback((needle: string) => {
    const universe = catalogGraph ?? graph;
    if (!universe || !needle) {
      return null;
    }
    const exact = catalogNodesById.get(needle) ?? nodesById.get(needle);
    if (exact) {
      return exact;
    }
    const lowered = needle.toLowerCase();
    return universe.nodes.find(
      (node) =>
        node.id === needle
        || node.label === needle
        || node.id.toLowerCase() === lowered
        || node.label.toLowerCase() === lowered,
    ) ?? null;
  }, [catalogGraph, catalogNodesById, graph, nodesById]);

  const unfoldIncomingChildren = useCallback((nodeId: string) => {
    const universe = catalogGraph ?? graph;
    if (!universe) {
      return;
    }
    const node = catalogNodesById.get(nodeId) ?? nodesById.get(nodeId);
    if (!node) {
      return;
    }
    const extra = expansionForIncomingSubtree(universe, nodeId);
    const revealed = collectVisibleNodeIds(universe, nodeId, extra);
    const visible = visibleRealNodeIds();
    for (const id of revealed) {
      visible.add(id);
    }
    applyVisibleFold(universe, visible);
  }, [applyVisibleFold, catalogGraph, catalogNodesById, graph, nodesById, visibleRealNodeIds]);

  const unfoldIncomingChildrenRef = useRef(unfoldIncomingChildren);
  unfoldIncomingChildrenRef.current = unfoldIncomingChildren;

  const expandIncomingChildren = useCallback((nodeId: string) => {
    const node = catalogNodesById.get(nodeId) ?? nodesById.get(nodeId);
    if (!node) {
      return;
    }
    unfoldIncomingChildren(nodeId);
    setSearchValue(`children:${node.label}`);
    searchInputRef.current?.focus();
    searchInputRef.current?.select();
  }, [catalogNodesById, nodesById, unfoldIncomingChildren]);

  const onGraphNodeMiddleClick = useCallback((nodeId: string) => {
    expandIncomingChildren(nodeId);
  }, [expandIncomingChildren]);

  const onGraphNodeRightClick = useCallback((nodeId: string) => {
    const rootId = effectiveFoldRootId;
    const universe = foldUniverse;
    if (!rootId || !universe) {
      return;
    }
    const visible = visibleRealNodeIds();
    const keep = new Set([rootId]);
    const hide = foldClusterAwayFromRoot(universe, nodeId, visible, keep);
    const nextVisible = new Set(visible);
    for (const id of hide) {
      nextVisible.delete(id);
    }
    applyVisibleFold(universe, nextVisible);
  }, [applyVisibleFold, effectiveFoldRootId, foldUniverse, visibleRealNodeIds]);

  const onCounterSegmentClick = useCallback((
    parentId: string,
    type: string,
    side: FoldNeighborSide = "children",
  ) => {
    const universe = foldUniverse ?? catalogGraph ?? graph;
    if (!universe) {
      return;
    }
    const groups = side === "parents"
      ? outgoingParentsByType(universe, parentId)
      : incomingChildrenByType(universe, parentId);
    const group = groups.find((item) => item.type === type);
    const visible = visibleRealNodeIds();
    visible.add(parentId);
    for (const id of group?.childIds ?? []) {
      visible.add(id);
    }
    applyVisibleFold(universe, visible);
  }, [applyVisibleFold, catalogGraph, foldUniverse, graph, visibleRealNodeIds]);

  const onCounterNodeClick = useCallback((
    parentId: string,
    nodeId: string,
    _side: FoldNeighborSide = "children",
  ) => {
    const universe = foldUniverse ?? catalogGraph ?? graph;
    if (!universe || !nodeId) {
      return;
    }
    const visible = visibleRealNodeIds();
    visible.add(parentId);
    visible.add(nodeId);
    applyVisibleFold(universe, visible);
  }, [applyVisibleFold, catalogGraph, foldUniverse, graph, visibleRealNodeIds]);

  const revealOrFocusNode = useCallback((nodeId: string) => {
    const universe = foldUniverse ?? catalogGraph ?? graph;
    if (!universe || !nodeId) {
      return;
    }
    const visible = visibleRealNodeIds();
    if (visible.has(nodeId)) {
      setNodeFocusRequest((prev) => nextNodeFocusRequest(prev, nodeId));
      return;
    }
    const path = shortestPathFromVisible(universe, visible, nodeId);
    if (path && path.length > 0) {
      for (const id of path) {
        visible.add(id);
      }
      applyVisibleFold(universe, visible);
      return;
    }
    setLocalFoldRootId(nodeId);
    setFoldExpansion(emptyFoldExpansion());
    setPinnedVisibleIds(new Set());
  }, [applyVisibleFold, catalogGraph, foldUniverse, graph, visibleRealNodeIds]);

  const pinNodeAsFoldRoot = useCallback((nodeId: string) => {
    if (isFoldCounterId(nodeId)) {
      return;
    }
    const universe = catalogGraph ?? graph;
    if (!universe) {
      return;
    }
    const visible = visibleRealNodeIds();
    visible.add(nodeId);
    setLocalFoldRootId(nodeId);
    setPinnedVisibleIds(visible);
    setFoldExpansion(expansionFromVisibleNodes(universe, visible));
  }, [catalogGraph, graph, visibleRealNodeIds]);

  const onGraphNodeDoubleClick = useCallback((nodeId: string) => {
    pinNodeAsFoldRoot(nodeId);
  }, [pinNodeAsFoldRoot]);

  useEffect(() => {
    const token = externalNodeFocusRequest.token;
    const nodeId = externalNodeFocusRequest.id;
    if (!token || !nodeId) {
      return;
    }
    if (token === lastExternalNodeFocusTokenRef.current) {
      return;
    }
    lastExternalNodeFocusTokenRef.current = token;
    revealOrFocusNode(nodeId);
  }, [externalNodeFocusRequest, revealOrFocusNode]);

  useEffect(() => {
    const token = externalPinRequest.token;
    const nodeId = externalPinRequest.id;
    if (!token || !nodeId) {
      return;
    }
    if (token === lastExternalPinTokenRef.current) {
      return;
    }
    lastExternalPinTokenRef.current = token;
    pinNodeAsFoldRoot(nodeId);
  }, [externalPinRequest, pinNodeAsFoldRoot]);

  useEffect(() => {
    if (!externalSearchRequest) {
      return;
    }
    const { query, token } = externalSearchRequest;
    if (!token || !query) {
      return;
    }
    if (token === lastExternalSearchTokenRef.current) {
      return;
    }
    lastExternalSearchTokenRef.current = token;
    setSearchValue(query);
    revealSearchChrome();
    const childrenNeedle = query.toLowerCase().startsWith("children:")
      ? query.slice("children:".length).trim()
      : "";
    if (childrenNeedle) {
      const seed = findNodeByChildrenNeedle(childrenNeedle);
      if (seed) {
        unfoldIncomingChildrenRef.current(seed.id);
      }
    }
  }, [externalSearchRequest, findNodeByChildrenNeedle, revealSearchChrome]);

  useEffect(() => {
    if (!pendingSearchFocusRef.current || searchChromeCollapsed) {
      return;
    }
    pendingSearchFocusRef.current = false;
    searchInputRef.current?.focus();
    searchInputRef.current?.select();
  }, [searchChromeCollapsed, searchRatio]);

  const focusSearch = useCallback(() => {
    revealSearchChrome();
    setFitRequest((prev) => ({ ids: [], token: prev.token + 1 }));
  }, [revealSearchChrome]);

  useEffect(() => {
    if (!searchHotkeyEnabled) {
      return undefined;
    }
    return searchRegistry.register(searchTabId, { focus: focusSearch });
  }, [focusSearch, searchHotkeyEnabled, searchTabId]);

  return (
    <main className="graph-main-pane app-shell">
      <div
        ref={graphBodyRef}
        className="graph-body has-search-results"
        style={{ gridTemplateRows: splitTrackTemplate(searchRatio) }}
      >
        <div
          className={`graph-search-chrome ${searchChromeCollapsed ? "is-collapsed" : ""}`}
          data-testid="graph-search-chrome"
          aria-hidden={searchChromeCollapsed}
        >
          {!searchChromeCollapsed && (
          <SearchPanel
            ref={searchInputRef}
            value={searchValue}
            onChange={setSearchValue}
            onClear={clearAll}
            status={statusText}
            toolbar={
              <header className="top-strip">
              <div className="top-sources-strip" aria-label="Source usage list">
                <span className="top-sources-label">Sources:</span>
                <div className="top-sources-scroll">
                  {sourceUsage.map((item) => {
                    const chipTitle = sectionTitleForSource(sources[item.id], item.id);
                    return (
                      <button
                        key={item.id}
                        className="top-source-chip"
                        data-testid={`top-source-chip-${item.id}`}
                        style={{
                          backgroundColor: item.color,
                        }}
                        title={`${chipTitle} (${item.id}) used by ${item.count} node(s)`}
                        onClick={() => onTopSourceClick(item.id)}
                      >
                        {chipTitle}
                      </button>
                    );
                  })}
                </div>
              </div>
              </header>
            }
            options={searchCandidatesToOptions(
              candidateItems,
              revealOrFocusNode,
              onGraphNodeDoubleClick,
              onGraphNodeMiddleClick,
            )}
            onRequestContentFocus={() => {
              const canvas = graphBodyRef.current?.querySelector<HTMLElement>(".canvas-wrap");
              canvas?.focus();
            }}
          />
          )}
        </div>
        <PaneSplit
          axis="horizontal"
          label="Resize search and graph"
          valueNow={Math.round(searchRatio * 100)}
          testId="search-results-split"
          dragging={searchSplitDragging}
          onPointerDown={beginSearchSplitDrag}
          onPointerUp={endSearchSplitDrag}
        />
        <section className={`content-grid ${graphCollapsed ? "is-collapsed" : ""}`}>
          {!graphCollapsed && (
          <div className="canvas-wrap" tabIndex={-1}>
            <section
              className={`floating-legend ${graphCollapsed ? "is-collapsed" : ""}`}
              data-testid="graph-floating-legend"
              aria-hidden={graphCollapsed}
            >
              <GraphSideDrawer label="node size" testId="node-size-drawer">
                <label className="graph-label-size" title="Larger nodes and labels stay visible when zoomed out">
                  <span className="graph-label-size-title">Node Size</span>
                  <input
                    type="range"
                    min={NODE_FONT_SIZE_MIN}
                    max={NODE_FONT_SIZE_MAX}
                    step={1}
                    value={nodeFontSize}
                    aria-label="Node size"
                    data-testid="graph-label-size"
                    onChange={(event) => {
                      const next = clampNodeFontSize(event.target.value);
                      setNodeFontSize(next);
                      writeStoredNodeFontSize(next);
                    }}
                  />
                </label>
              </GraphSideDrawer>
              <GraphSideDrawer label="legend" testId="legend-drawer">
                <LegendPanel />
              </GraphSideDrawer>
            </section>
            {loading && !caseSessionMode && (
              <div className="pane-loading-overlay">
                <PaneLoadingBar label="Loading graph" testId="graph-loading" />
              </div>
            )}
            {error && <div className="overlay-msg error">{error}</div>}
            <GraphCanvas
              graph={displayGraph}
              layoutKey={selectedGraphPath}
              foldRootId={effectiveFoldRootId}
              highlightedNodeIds={canvasHighlightedNodes}
              highlightedEdgeIds={canvasHighlightedEdges}
              selectedNodeId={selectedNodeId}
              selectedEdgeId={selectedEdgeId}
              nodeFocusRequest={nodeFocusRequest}
              fitRequest={canvasFitRequest}
              onNodeClick={onSelectNode}
              onNodeMiddleClick={onGraphNodeMiddleClick}
              onNodeRightClick={onGraphNodeRightClick}
              onNodeDoubleClick={onGraphNodeDoubleClick}
              onCounterSegmentClick={onCounterSegmentClick}
              onCounterNodeClick={onCounterNodeClick}
              nodeCatalog={foldUniverse ?? catalogGraph ?? graph}
              onEdgeClick={onSelectEdge}
              onCanvasClick={onCanvasClick}
              nodeFontSize={nodeFontSize}
            />
          </div>
          )}
        </section>
      </div>
    </main>
  );
}
