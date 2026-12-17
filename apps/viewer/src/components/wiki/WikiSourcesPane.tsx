import { useEffect, useRef, useState } from "react";

import { SourceViewer } from "../SourceViewer";
import type { BookResponse } from "../../types";
import { WIKI_SOURCES_TAB_ID } from "./wikiTabs";
import type { WikiEventBus } from "./wikiEventBus";

type WikiSourcesPaneProps = {
  loading: boolean;
  error: string | null;
  bookData: BookResponse | null;
  sourceUsageIds: Set<string>;
  targetSectionIndex: number | null;
  targetSourceId: string | null;
  targetArticleId: string | null;
  focusRequestToken: number;
  searchFocusRequestToken: number;
  emptyMessage: string | null;
  onIndexClick: (sourceId: string) => void;
  onGraphWriteClick?: (name: string) => void;
  onGraphWriteDoubleClick?: (name: string) => void;
  onGraphWriteMiddleClick?: (name: string) => void;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
};

export function WikiSourcesPane({
  loading,
  error,
  bookData,
  sourceUsageIds,
  targetSectionIndex,
  targetSourceId,
  targetArticleId,
  focusRequestToken,
  searchFocusRequestToken,
  emptyMessage,
  onIndexClick,
  onGraphWriteClick,
  onGraphWriteDoubleClick,
  onGraphWriteMiddleClick,
  wikiEventBus,
  wikiTabId = WIKI_SOURCES_TAB_ID,
}: WikiSourcesPaneProps) {
  const [appliedFocusToken, setAppliedFocusToken] = useState(0);
  const [appliedSearchToken, setAppliedSearchToken] = useState(0);
  const [busTargetSourceId, setBusTargetSourceId] = useState<string | null>(null);
  const [busTargetSectionIndex, setBusTargetSectionIndex] = useState<number | null>(null);
  const [busTargetArticleId, setBusTargetArticleId] = useState<string | null>(null);
  const mountFocusTokenRef = useRef(focusRequestToken);
  const mountSearchTokenRef = useRef(searchFocusRequestToken);

  useEffect(() => {
    if (focusRequestToken !== mountFocusTokenRef.current) {
      setAppliedFocusToken(focusRequestToken);
      mountFocusTokenRef.current = focusRequestToken;
    }
  }, [focusRequestToken]);

  useEffect(() => {
    if (searchFocusRequestToken !== mountSearchTokenRef.current) {
      setAppliedSearchToken(searchFocusRequestToken);
      mountSearchTokenRef.current = searchFocusRequestToken;
    }
  }, [searchFocusRequestToken]);

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    const unsubscribe = wikiEventBus.subscribe("source-focus", wikiTabId, (event) => {
      setBusTargetSourceId(event.targetSourceId);
      setBusTargetSectionIndex(event.targetSectionIndex);
      setBusTargetArticleId(event.targetArticleId);
      if (event.focusRequestToken > 0) {
        setAppliedFocusToken(event.focusRequestToken);
      }
      if (event.searchFocusRequestToken > 0) {
        setAppliedSearchToken(event.searchFocusRequestToken);
      }
    });
    return () => {
      unsubscribe();
      wikiEventBus.closePublisher(wikiTabId);
    };
  }, [wikiEventBus, wikiTabId]);

  return (
    <div className="wiki-sources-pane" data-testid="wiki-sources-pane">
      <SourceViewer
        isOpen
        embedded
        loading={loading}
        error={error}
        sections={bookData?.sections ?? []}
        documents={bookData?.documents}
        sourceUsageIds={sourceUsageIds}
        targetSectionIndex={busTargetSectionIndex ?? targetSectionIndex}
        targetSourceId={busTargetSourceId ?? targetSourceId}
        targetArticleId={busTargetArticleId ?? targetArticleId}
        focusRequestToken={appliedFocusToken}
        searchFocusRequestToken={appliedSearchToken}
        maximizeRequestToken={0}
        topInset={0}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onIndexClick={onIndexClick}
        onGraphWriteClick={onGraphWriteClick}
        onGraphWriteDoubleClick={onGraphWriteDoubleClick}
        onGraphWriteMiddleClick={onGraphWriteMiddleClick}
        onClose={() => undefined}
        enableCompare={false}
        title="Sources"
        emptyMessage={emptyMessage}
        searchTabId={wikiTabId}
      />
    </div>
  );
}
