import { useEffect, useState } from "react";

import { canonicalNodeType } from "../../constants";
import type {
  DetailEntity,
  GraphResponse,
  NodeHistoryEvent,
  SourcePayload,
} from "../../types";
import { DetailsPanel } from "../DetailsPanel";
import { Icon } from "../kit/Icon";
import { WikiPage } from "./WikiPage";
import {
  graphSubtreeTabTarget,
  wikiTargetForGraphNode,
} from "./wikiGraphTab";
import type { WikiEventBus } from "./wikiEventBus";
import { WIKI_DETAILS_TAB_ID, type WikiTarget } from "./wikiTabs";

type DetailsTabProps = {
  graphPath?: string;
  runPath?: string;
  sources?: Record<string, SourcePayload>;
  nodeHistory?: NodeHistoryEvent[];
  graph?: GraphResponse | null;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
  onOpenTarget?: (target: WikiTarget) => void;
  onSourceClick?: (sourceId: string) => void;
  onOpenInSource?: (sourceId: string) => void;
  onCiteClick?: (articleId: string, sourceId: string) => void;
  onGraphWriteClick?: (name: string) => void;
  onNavigateGraphView?: (target: WikiTarget) => void;
};

export function DetailsTab({
  graphPath = "",
  runPath = "",
  sources = {},
  nodeHistory = [],
  graph = null,
  wikiEventBus,
  wikiTabId = WIKI_DETAILS_TAB_ID,
  onOpenTarget,
  onSourceClick = () => undefined,
  onOpenInSource = () => undefined,
  onCiteClick,
  onGraphWriteClick,
  onNavigateGraphView,
}: DetailsTabProps) {
  const [entity, setEntity] = useState<DetailEntity>(null);
  const node = entity?.kind === "node" ? entity.node : null;
  const target = node ? wikiTargetForGraphNode(node) : null;
  const openSubtreeTab = node && canonicalNodeType(node.type) === "Diagnosis"
    ? () => {
      const target = graphSubtreeTabTarget(node.id, node.label || node.id);
      if (onNavigateGraphView) {
        onNavigateGraphView(target);
        return;
      }
      onOpenTarget?.(target);
    }
    : undefined;

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    const unsubscribe = wikiEventBus.subscribe("node-selection", wikiTabId, (event) => {
      setEntity(event.entity);
    });
    return () => {
      unsubscribe();
      wikiEventBus.closePublisher(wikiTabId);
    };
  }, [wikiEventBus, wikiTabId]);

  return (
    <section className="wiki-details-tab" data-testid="wiki-details-tab">
      {!entity ? (
        <p className="wiki-details-hint" data-testid="wiki-details-hint">
          Select a node or edge on the Graph tab to inspect it here.
        </p>
      ) : (
        <>
          <DetailsPanel
            entity={entity}
            sources={sources}
            nodeHistory={nodeHistory}
            graph={graph}
            onSourceClick={onSourceClick}
            onOpenInSource={onOpenInSource}
            onCiteClick={onCiteClick}
            onGraphWriteClick={onGraphWriteClick}
            onOpenSubtreeTab={openSubtreeTab}
          />
          {node && target ? (
            <div className="wiki-details-wiki-page" data-testid="wiki-details-wiki-page">
              <header className="wiki-details-toolbar">
                <button
                  type="button"
                  className="action-btn"
                  data-testid="wiki-details-keep-page"
                  onClick={() => onOpenTarget?.(target)}
                >
                  <Icon name="open-page" label="Keep as page" />
                </button>
              </header>
              <WikiPage
                pageType={target.type}
                nodeId={target.id}
                graphPath={graphPath}
                runPath={runPath}
                wikiTarget={target}
                showAiMarker
                onOpenTarget={onOpenTarget}
              />
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}
