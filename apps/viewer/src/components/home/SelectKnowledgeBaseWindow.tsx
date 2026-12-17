import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";

import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import { useGraphData } from "../../hooks/useGraphData";
import { deleteKnowledgeBase, saveActiveKb } from "../../services/api";
import type { DetailEntity, GraphFitRequest } from "../../types";
import { formatApiError } from "../../utils/apiError";
import { EMPTY_NODE_FOCUS_REQUEST } from "../../utils/graphCameraFocus";
import {
  clampUnitRatio,
  DEFAULT_DIAGNOSE_PICKS_RATIO,
  snapUnitRatio,
  splitTrackTemplate,
} from "../../utils/uiPreferences";
import { DetailsPanel } from "../DetailsPanel";
import { GraphBrowserDialog } from "../GraphBrowserDialog";
import { GraphMainPane } from "../GraphMainPane";
import { PaneSplit } from "../PaneSplit";

const EMPTY_HIGHLIGHT_IDS = new Set<string>();
const EMPTY_FIT_REQUEST: GraphFitRequest = { ids: [], token: 0 };

type SelectKnowledgeBaseWindowProps = {
  open: boolean;
  graphs: string[];
  activePath: string;
  onPublished: (path: string) => void;
  onDeleted?: (graphs: string[]) => void;
  onClose: () => void;
};

function wrapIfDisabled(disabled: boolean, title: string, child: ReactNode) {
  if (!disabled) {
    return child;
  }
  return (
    <span className="home-screen-disabled-wrap" title={title}>
      {child}
    </span>
  );
}

export function SelectKnowledgeBaseWindow({
  open,
  graphs,
  activePath,
  onPublished,
  onDeleted,
  onClose,
}: SelectKnowledgeBaseWindowProps) {
  const [pickerOpen, setPickerOpen] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [graphPath, setGraphPath] = useState(activePath);
  const [entity, setEntity] = useState<DetailEntity>(null);
  const [graphRatio, setGraphRatio] = useState(DEFAULT_DIAGNOSE_PICKS_RATIO);
  const [dragging, setDragging] = useState(false);
  const [publishBusy, setPublishBusy] = useState(false);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [publishNote, setPublishNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const splitRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef(false);
  const liveRatioRef = useRef(DEFAULT_DIAGNOSE_PICKS_RATIO);
  const onPublishedRef = useRef(onPublished);
  onPublishedRef.current = onPublished;
  const onDeletedRef = useRef(onDeleted);
  onDeletedRef.current = onDeleted;
  const { graph, loading, error: graphError } = useGraphData(open && graphPath ? graphPath : null);

  useEscapeToClose(open && !pickerOpen && !confirmOpen, onClose);
  useEscapeToClose(open && confirmOpen, () => setConfirmOpen(false));

  useEffect(() => {
    if (!open) {
      setPickerOpen(false);
      setConfirmOpen(false);
      setPublishNote(null);
      setError(null);
      setEntity(null);
      setPublishBusy(false);
      setDeleteBusy(false);
      return;
    }
    setGraphPath(activePath);
    liveRatioRef.current = DEFAULT_DIAGNOSE_PICKS_RATIO;
    setGraphRatio(DEFAULT_DIAGNOSE_PICKS_RATIO);
  }, [open, activePath]);

  useEffect(() => {
    setEntity(null);
  }, [graphPath]);

  const publishLayout = useCallback((next: number) => {
    liveRatioRef.current = next;
    setGraphRatio(next);
  }, []);

  const applyDrag = useCallback((clientX: number) => {
    if (!dragRef.current) {
      return;
    }
    const bounds = splitRef.current?.getBoundingClientRect();
    if (!bounds || bounds.width <= 0) {
      return;
    }
    publishLayout(clampUnitRatio((clientX - bounds.left) / bounds.width));
  }, [publishLayout]);

  useEffect(() => {
    if (!dragging) {
      return;
    }
    function handleMove(event: PointerEvent) {
      event.preventDefault();
      applyDrag(event.clientX);
    }
    function handleUp() {
      dragRef.current = false;
      setDragging(false);
      publishLayout(snapUnitRatio(liveRatioRef.current));
    }
    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [applyDrag, dragging, publishLayout]);

  function startDrag(event: ReactPointerEvent<HTMLButtonElement>) {
    event.preventDefault();
    event.stopPropagation();
    dragRef.current = true;
    liveRatioRef.current = graphRatio;
    setDragging(true);
    applyDrag(event.clientX);
    if (typeof event.currentTarget.setPointerCapture === "function") {
      event.currentTarget.setPointerCapture(event.pointerId);
    }
  }

  function onNodeClick(nodeId: string) {
    const node = graph?.nodes.find((item) => item.id === nodeId) ?? null;
    setEntity(node ? { kind: "node", node } : null);
  }

  function onEdgeClick(edgeId: string) {
    const edge = graph?.edges.find((item) => item.id === edgeId) ?? null;
    setEntity(edge ? { kind: "edge", edge } : null);
  }

  async function onPublishActive() {
    if (!graphPath || publishBusy || deleteBusy) {
      return;
    }
    setPublishBusy(true);
    setPublishNote(null);
    setError(null);
    try {
      const saved = await saveActiveKb(graphPath);
      setPublishNote(saved.path);
      onPublishedRef.current(saved.path);
    } catch (caught: unknown) {
      setError(formatApiError(caught));
    } finally {
      setPublishBusy(false);
    }
  }

  async function onDeleteConfirmed() {
    if (!graphPath || deleteBusy || graphPath === activePath) {
      return;
    }
    setDeleteBusy(true);
    setError(null);
    try {
      const deleted = await deleteKnowledgeBase(graphPath);
      setConfirmOpen(false);
      onDeletedRef.current?.(deleted.graphs);
      const remaining = deleted.graphs;
      const next = remaining.includes(activePath) ? activePath : remaining[0] || "";
      setGraphPath(next);
    } catch (caught: unknown) {
      setError(formatApiError(caught));
    } finally {
      setDeleteBusy(false);
    }
  }

  if (!open) {
    return null;
  }

  const selectedNodeId = entity?.kind === "node" ? entity.node.id : null;
  const selectedEdgeId = entity?.kind === "edge" ? entity.edge.id : null;
  const pickerLabel = graphPath || "Select Knowledge Base";
  const isActiveKb = Boolean(graphPath) && graphPath === activePath;
  const deleteDisabled = !graphPath || isActiveKb || publishBusy || deleteBusy;
  const deleteButton = (
    <button
      type="button"
      className="signal-open-button"
      data-testid="delete-kb"
      disabled={deleteDisabled}
      onClick={() => setConfirmOpen(true)}
    >
      {deleteBusy ? "Deleting…" : "Delete"}
    </button>
  );

  return (
    <div
      className={`home-screen${dragging ? " is-dragging is-dragging-ew" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-labelledby="select-kb-title"
      data-testid="select-knowledge-base-window"
    >
      <header className="home-screen-header">
        <div className="select-kb-header-start">
          <button
            type="button"
            className="signal-open-button"
            data-testid="select-kb-open-picker"
            onClick={() => setPickerOpen(true)}
          >
            {pickerLabel}
          </button>
          <h2 id="select-kb-title">Select Knowledge Base</h2>
          <button
            type="button"
            className="signal-open-button"
            data-testid="publish-active-kb"
            disabled={!graphPath || publishBusy || deleteBusy}
            onClick={() => void onPublishActive()}
          >
            {publishBusy ? "Publishing…" : "Publish as Active"}
          </button>
          {wrapIfDisabled(isActiveKb, "Publish another knowledge base first.", deleteButton)}
        </div>
        <button type="button" onClick={onClose}>Close</button>
      </header>
      {error ? <p className="select-kb-error" data-testid="select-kb-error" role="alert">{error}</p> : null}
      {publishNote ? (
        <p className="select-kb-note" data-testid="publish-active-kb-note">
          Active KB set to {publishNote}.
        </p>
      ) : null}
      <div
        className="select-kb-body"
        ref={splitRef}
        style={{ gridTemplateColumns: splitTrackTemplate(graphRatio) }}
        data-testid="select-kb-split-track"
      >
        <div className="select-kb-graph" data-testid="select-kb-graph">
          <GraphMainPane
            selectedGraphPath={graphPath}
            graph={graph}
            searchGraph={graph}
            loading={loading}
            error={graphError}
            selectedNodeId={selectedNodeId}
            selectedEdgeId={selectedEdgeId}
            externalHighlightedNodeIds={EMPTY_HIGHLIGHT_IDS}
            externalHighlightedEdgeIds={EMPTY_HIGHLIGHT_IDS}
            externalFitRequest={EMPTY_FIT_REQUEST}
            externalNodeFocusRequest={EMPTY_NODE_FOCUS_REQUEST}
            searchResultsHeightRatio={0}
            onNodeClick={onNodeClick}
            onEdgeClick={onEdgeClick}
            onCanvasClick={() => setEntity(null)}
          />
        </div>
        <PaneSplit
          axis="vertical"
          label="Resize graph and node details"
          valueNow={Math.round(graphRatio * 100)}
          testId="select-kb-split"
          dragging={dragging}
          onPointerDown={startDrag}
          onPointerUp={() => undefined}
        />
        <div className="select-kb-details" data-testid="select-kb-details">
          <DetailsPanel
            entity={entity}
            sources={{}}
            nodeHistory={graph?.node_history ?? []}
            graph={graph}
            onSourceClick={() => undefined}
            onOpenInSource={() => undefined}
          />
        </div>
      </div>
      <GraphBrowserDialog
        open={pickerOpen}
        graphs={graphs}
        selectedGraphPath={graphPath}
        title="Select Knowledge Base"
        emptyLabel="No knowledge bases"
        onSelect={(path) => {
          setGraphPath(path);
          setPickerOpen(false);
        }}
        onClose={() => setPickerOpen(false)}
      />
      {confirmOpen ? (
        <div className="extractor-modal is-global" role="presentation" onClick={() => setConfirmOpen(false)}>
          <div
            className="extractor-modal-card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="delete-kb-title"
            data-testid="delete-kb-dialog"
            onClick={(event) => event.stopPropagation()}
          >
            <h3 id="delete-kb-title">Delete knowledge base?</h3>
            <p>This cannot be undone.</p>
            <div className="extractor-modal-actions">
              <button
                type="button"
                data-testid="delete-kb-cancel"
                onClick={() => setConfirmOpen(false)}
                disabled={deleteBusy}
              >
                Cancel
              </button>
              <button
                type="button"
                className="is-danger"
                data-testid="delete-kb-confirm"
                onClick={() => void onDeleteConfirmed()}
                disabled={deleteBusy}
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
