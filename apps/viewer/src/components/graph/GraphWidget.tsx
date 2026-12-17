import { useCallback, useMemo, useState } from "react";

import { GraphCanvas } from "../GraphCanvas";
import { Icon } from "../kit/Icon";
import type { GraphFitRequest, GraphResponse } from "../../types";
import { filterGraphToNodeIds } from "../../utils/graphSubgraph";
import { EMPTY_NODE_FOCUS_REQUEST } from "../../utils/graphCameraFocus";

const OPEN_AS_TAB_TOOLTIP = "Open as tab — search and node details are in the graph tab.";

export type GraphWidgetProps = {
  graph: GraphResponse | null;
  nodeIds: readonly string[];
  title?: string;
  selectedGraphPath?: string;
  onOpenAsTab?: () => void;
};

export function GraphWidget({
  graph,
  nodeIds,
  title,
  selectedGraphPath = "",
  onOpenAsTab,
}: GraphWidgetProps) {
  const scopedGraph = useMemo(
    () => filterGraphToNodeIds(graph, nodeIds),
    [graph, nodeIds],
  );
  const [fitToken, setFitToken] = useState(0);
  const fitRequest: GraphFitRequest = useMemo(() => ({
    ids: [...nodeIds],
    token: fitToken,
  }), [fitToken, nodeIds]);

  const onResetView = useCallback(() => {
    setFitToken((current) => current + 1);
  }, []);

  return (
    <section className="graph-widget" data-testid="graph-widget">
      <header className="graph-widget-toolbar">
        {title ? <h3 className="graph-widget-title">{title}</h3> : <span />}
        <div className="graph-widget-actions">
          <button
            type="button"
            className="source-extractor-icon-btn"
            aria-label="Reset view"
            title="Reset view"
            data-testid="graph-widget-reset"
            onClick={onResetView}
          >
            <Icon name="reset" label="Reset view" showLabel={false} />
          </button>
          {onOpenAsTab ? (
            <button
              type="button"
              className="source-extractor-icon-btn"
              aria-label="Open as tab"
              title={OPEN_AS_TAB_TOOLTIP}
              data-testid="graph-widget-open-tab"
              onClick={onOpenAsTab}
            >
              <Icon name="detach" label="Open as tab" showLabel={false} />
            </button>
          ) : null}
        </div>
      </header>
      <div className="graph-widget-canvas">
        <GraphCanvas
          graph={scopedGraph}
          layoutKey={selectedGraphPath}
          foldRootId={null}
          highlightedNodeIds={new Set()}
          highlightedEdgeIds={new Set()}
          selectedNodeId={null}
          selectedEdgeId={null}
          nodeFocusRequest={EMPTY_NODE_FOCUS_REQUEST}
          fitRequest={fitRequest}
          onNodeClick={() => undefined}
          onEdgeClick={() => undefined}
          onCanvasClick={() => undefined}
        />
      </div>
    </section>
  );
}
