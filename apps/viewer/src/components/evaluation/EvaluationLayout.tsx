import { useEffect, useLayoutEffect } from "react";

import { DatasetsSection } from "./DatasetsSection";
import { ResultsSection } from "./ResultsSection";
import { ReviewSection } from "./ReviewSection";
import { RunSection } from "./RunSection";
import { SelectSection } from "./SelectSection";
import { SetupSection } from "./SetupSection";
import { useEvaluation } from "./state";

const AREA_TEST_IDS = [
  "evaluation-datasets",
  "evaluation-setup",
  "evaluation-select",
  "evaluation-review",
  "evaluation-run",
  "evaluation-results",
] as const;

type EvaluationLayoutProps = {
  onOpenStoredRun: (selection: { folder: string; signalId: string }) => void;
};

export function EvaluationLayout({ onOpenStoredRun }: EvaluationLayoutProps) {
  const { state, scroll } = useEvaluation();

  useLayoutEffect(() => {
    for (const id of AREA_TEST_IDS) {
      const node = document.querySelector(`[data-testid="${id}"]`);
      if (node instanceof HTMLElement) {
        node.scrollTop = scroll.restore(id);
      }
    }
  }, [scroll]);

  useEffect(() => {
    const nodes = AREA_TEST_IDS
      .map((id) => document.querySelector(`[data-testid="${id}"]`))
      .filter((node): node is HTMLElement => node instanceof HTMLElement);
    function onScroll(event: Event) {
      const node = event.currentTarget;
      if (!(node instanceof HTMLElement)) {
        return;
      }
      const id = node.getAttribute("data-testid");
      if (id) {
        scroll.record(id, node.scrollTop);
      }
    }
    for (const node of nodes) {
      node.addEventListener("scroll", onScroll);
    }
    return () => {
      for (const node of nodes) {
        const id = node.getAttribute("data-testid");
        if (id) {
          scroll.record(id, node.scrollTop);
        }
        node.removeEventListener("scroll", onScroll);
      }
    };
  }, [scroll]);

  return (
    <div className="evaluation-layout" data-testid="evaluation-layout">
      {state.error ? <p className="evaluation-error" role="alert">{state.error}</p> : null}
      <DatasetsSection />
      <SetupSection />
      <SelectSection />
      <ReviewSection />
      <RunSection />
      <ResultsSection onOpenStoredRun={onOpenStoredRun} />
    </div>
  );
}
