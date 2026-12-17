import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { GraphMainPane } from "../GraphMainPane";
import { Icon } from "../kit/Icon";
import type {
  DetailEntity,
  GraphFitRequest,
  GraphNodeFocusRequest,
  GraphResponse,
  NodeHistoryEvent,
  SourcePayload,
} from "../../types";
import { EMPTY_NODE_FOCUS_REQUEST } from "../../utils/graphCameraFocus";
import {
  clampSearchResultsHeightRatio,
  DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO,
} from "../../utils/uiPreferences";
import { type GraphTabDisplay } from "../wiki/wikiGraphTab";
import type { WikiEventBus } from "../wiki/wikiEventBus";
import { WIKI_GRAPH_TAB_ID } from "../wiki/wikiTabs";

export type GraphTabProps = {
  selectedGraphPath: string;
  display: GraphTabDisplay;
  searchGraph: GraphResponse | null;
  loading: boolean;
  error: string | null;
  sources: Record<string, SourcePayload>;
  nodeHistory?: NodeHistoryEvent[];
  selectedEntity: DetailEntity;
  externalHighlightedNodeIds: Set<string>;
  externalHighlightedEdgeIds: Set<string>;
  externalFitRequest: GraphFitRequest;
  externalNodeFocusRequest?: GraphNodeFocusRequest;
  externalSearchRequest?: { query: string; token: number } | null;
  externalPinRequest?: GraphNodeFocusRequest;
  searchHotkeyEnabled?: boolean;
  onSearchResultsHeightRatioChange?: (ratio: number) => void;
  onSearchResultsHeightRatioCommit?: () => void;
  onNodeClick: (nodeId: string) => void;
  onEdgeClick: (edgeId: string) => void;
  onCanvasClick: () => void;
  onDismissSelection?: () => void;
  onBeforeDismissSelection?: () => boolean;
  onOpenDetailsTab?: () => void;
  catalogGraph?: GraphResponse | null;
  caseSessionMode?: boolean;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
};

export function GraphTab({
  selectedGraphPath,
  display,
  searchGraph,
  loading,
  error,
  sources,
  selectedEntity,
  externalHighlightedNodeIds,
  externalHighlightedEdgeIds,
  externalFitRequest,
  externalNodeFocusRequest = EMPTY_NODE_FOCUS_REQUEST,
  externalSearchRequest = null,
  externalPinRequest = EMPTY_NODE_FOCUS_REQUEST,
  searchHotkeyEnabled = true,
  onSearchResultsHeightRatioChange,
  onSearchResultsHeightRatioCommit,
  onNodeClick,
  onEdgeClick,
  onCanvasClick,
  onDismissSelection,
  onBeforeDismissSelection,
  onOpenDetailsTab,
  catalogGraph = null,
  caseSessionMode = false,
  wikiEventBus,
  wikiTabId = WIKI_GRAPH_TAB_ID,
}: GraphTabProps) {
  const [searchRatio, setSearchRatio] = useState(0);
  const openSearchRatioRef = useRef(
    clampSearchResultsHeightRatio(DEFAULT_SEARCH_RESULTS_HEIGHT_RATIO),
  );
  const mergedFitRequest = useMemo<GraphFitRequest>(() => {
    if (display.fitNodeIds?.length) {
      return {
        ids: display.fitNodeIds,
        token: externalFitRequest.token,
      };
    }
    return externalFitRequest;
  }, [display.fitNodeIds, externalFitRequest]);

  const handleSearchRatioChange = useCallback((ratio: number) => {
    setSearchRatio(ratio);
    if (ratio > 0) {
      openSearchRatioRef.current = clampSearchResultsHeightRatio(ratio);
    }
    onSearchResultsHeightRatioChange?.(ratio);
  }, [onSearchResultsHeightRatioChange]);

  const [busHighlightIds, setBusHighlightIds] = useState<string[]>([]);
  const [busFocusRequest, setBusFocusRequest] = useState<GraphNodeFocusRequest>(EMPTY_NODE_FOCUS_REQUEST);

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    const unsubscribers = [
      wikiEventBus.subscribe("card-hover", wikiTabId, (event) => {
        setBusHighlightIds(event.highlightedNodeIds);
      }),
      wikiEventBus.subscribe("card-pin", wikiTabId, (event) => {
        if (event.highlightedNodeIds.length) {
          setBusHighlightIds(event.highlightedNodeIds);
        }
      }),
      wikiEventBus.subscribe("graph-focus", wikiTabId, (event) => {
        setBusFocusRequest(event.request);
      }),
    ];
    return () => {
      for (const unsubscribe of unsubscribers) {
        unsubscribe();
      }
      wikiEventBus.closePublisher(wikiTabId);
    };
  }, [wikiEventBus, wikiTabId]);

  useEffect(() => {
    if (!wikiEventBus) {
      return;
    }
    wikiEventBus.publish({
      topic: "node-selection",
      tabId: wikiTabId,
      entity: selectedEntity,
    });
  }, [selectedEntity, wikiEventBus, wikiTabId]);

  const handleNodeClick = useCallback((nodeId: string) => {
    onNodeClick(nodeId);
    if (!wikiEventBus) {
      return;
    }
    const universe = searchGraph ?? catalogGraph ?? display.graph;
    const node = universe?.nodes.find((item) => item.id === nodeId) ?? null;
    wikiEventBus.publish({
      topic: "node-selection",
      tabId: wikiTabId,
      entity: node ? { kind: "node", node } : null,
    });
  }, [catalogGraph, display.graph, onNodeClick, searchGraph, wikiEventBus, wikiTabId]);

  const selectedNode = selectedEntity?.kind === "node" ? selectedEntity.node : null;
  const highlightIds = wikiEventBus ? new Set(busHighlightIds) : externalHighlightedNodeIds;
  const nodeFocusRequest = wikiEventBus ? busFocusRequest : externalNodeFocusRequest;

  return (
    <section className="graph-tab-shell" data-testid="graph-tab">
      {onOpenDetailsTab ? (
        <header className="graph-tab-header">
          <button
            type="button"
            className="action-btn graph-tab-details-button"
            data-testid="graph-tab-open-details"
            onClick={onOpenDetailsTab}
          >
            <Icon name="open-page" label="Details" />
            <span className="graph-tab-details-button-label">Details</span>
          </button>
        </header>
      ) : null}
      <GraphMainPane
        selectedGraphPath={selectedGraphPath}
        graph={display.graph}
        searchGraph={searchGraph ?? catalogGraph ?? display.graph}
        foldRootId={display.foldRootId}
        loading={loading}
        error={error}
        selectedNodeId={selectedNode?.id ?? null}
        selectedEdgeId={selectedEntity?.kind === "edge" ? selectedEntity.edge.id : null}
        externalHighlightedNodeIds={highlightIds}
        externalHighlightedEdgeIds={externalHighlightedEdgeIds}
        externalFitRequest={mergedFitRequest}
        externalNodeFocusRequest={nodeFocusRequest}
        externalSearchRequest={externalSearchRequest}
        externalPinRequest={externalPinRequest}
        searchResultsHeightRatio={searchRatio}
        searchResultsOpenHeightRatio={openSearchRatioRef.current}
        searchHotkeyEnabled={searchHotkeyEnabled}
        searchTabId={wikiTabId}
        sources={sources}
        onSearchResultsHeightRatioChange={handleSearchRatioChange}
        onSearchResultsHeightRatioCommit={onSearchResultsHeightRatioCommit}
        onNodeClick={handleNodeClick}
        onEdgeClick={onEdgeClick}
        onCanvasClick={onCanvasClick}
        onDismissSelection={onDismissSelection}
        onBeforeDismissSelection={onBeforeDismissSelection}
        caseSessionMode={caseSessionMode}
      />
    </section>
  );
}
