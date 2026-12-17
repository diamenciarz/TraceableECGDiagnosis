import { WikiPage } from "./WikiPage";
import type { WikiTarget } from "./wikiTabs";

type WikiAgentChangesPaneProps = {
  graphPath?: string;
  runPath?: string;
  sessionId?: string;
  wikiTarget?: WikiTarget | null;
  onOpenTarget?: (target: WikiTarget) => void;
};

export function WikiAgentChangesPane({
  graphPath = "",
  runPath = "",
  sessionId = "",
  wikiTarget,
  onOpenTarget,
}: WikiAgentChangesPaneProps) {
  return (
    <section className="wiki-agent-changes" data-testid="wiki-agent-changes">
      <WikiPage
        pageType="section"
        nodeId="changes_during_review"
        graphPath={graphPath}
        runPath={runPath}
        sessionId={sessionId}
        wikiTarget={wikiTarget}
        showAiMarker
        onOpenTarget={onOpenTarget}
      />
    </section>
  );
}
