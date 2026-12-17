import { PhaseCostCounter } from "../evaluation/PhaseCostCounter";
import { RunCostPanel } from "../kb/RunCostPanel";
import type { InspectorCall, InspectorRunTree } from "./inspectorTypes";
import { builderRunStatusFromTree, phaseCostFromTree } from "./inspectorModel";

export function InspectorCostPanel({
  tree,
  calls,
}: {
  tree: InspectorRunTree | null;
  calls: InspectorCall[];
}) {
  const run = builderRunStatusFromTree(tree, calls);
  const phaseCost = phaseCostFromTree(tree);
  return (
    <section className="inspector-panel" data-testid="inspector-cost-panel">
      <h3>Cost</h3>
      {!tree ? (
        <p className="kb-builder-progress-note">Select a run.</p>
      ) : (
        <>
          <PhaseCostCounter jobCost={phaseCost} />
          <RunCostPanel run={run} />
        </>
      )}
    </section>
  );
}
