import type { EvaluationStepId, EvaluationTest } from "../../types";
import { groupDatasetRecords } from "../../utils/evaluationMatrix";
import {
  defaultSteps,
  isCellTickable,
  isTicked,
  judgeDisabledReason,
} from "../../utils/evaluationTicks";
import { PatientSignalTree, type PatientSignalGroup } from "../patient/PatientSignalTree";
import { SplitSelector } from "./SplitSelector";
import { useEvaluation } from "./state";

function CellCheck({
  row,
  step,
}: {
  row: EvaluationTest;
  step: EvaluationStepId;
}) {
  const { state, actions, setupReady } = useEvaluation();
  const status = state.cellStatus[row.signal_id]?.[step] ?? "none";
  const ticked = isTicked(state.ticks, row.signal_id, step);
  const disabled = !setupReady || !isCellTickable(step, state.cellStatus[row.signal_id]);
  const judgeReason = step === "judge" ? judgeDisabledReason(state.cellStatus[row.signal_id]) : null;
  const cellMeta = state.active?.tests?.find((item) => item.signal_id === row.signal_id)?.cells?.[step];
  // The score is re-scored on read; its marker rides on the rules cell, the one that shows it.
  const note = state.cellNotes[row.signal_id]?.[step]
    ?? (step === "rules" ? state.cellNotes[row.signal_id]?.scores : undefined);
  const tooltipParts = [
    judgeReason,
    status !== "none" ? status : null,
    note ?? null,
    cellMeta?.prompt_version ? `prompt ${cellMeta.prompt_version}` : null,
    cellMeta?.model ? `model ${cellMeta.model}` : null,
    status === "legacy" ? "legacy cached result" : null,
  ].filter(Boolean);
  return (
    <label
      className={`evaluation-cell evaluation-cell-${status}${ticked ? " is-ticked" : ""}`}
      title={tooltipParts.join(" · ")}
      data-testid={`evaluation-cell-${row.signal_id}-${step}`}
      data-status={status}
      data-disabled={disabled ? "true" : "false"}
    >
      <input
        type="checkbox"
        aria-label={`${step} for ${row.signal_id}`}
        checked={ticked}
        disabled={disabled}
        onChange={() => actions.toggleTarget({ scope: "cell", signalId: row.signal_id, step })}
      />
      <span className="evaluation-cell-status">{status === "none" && ticked ? "ticked" : status}</span>
    </label>
  );
}

function RecordTable({ records }: { records: EvaluationTest[] }) {
  const { state, actions, setupReady } = useEvaluation();
  const steps = defaultSteps(state.steps);
  return (
    <table className="evaluation-table evaluation-matrix-table">
      <tbody>
        {records.map((row) => {
          const tickable = steps.filter((step) => isCellTickable(step.id, state.cellStatus[row.signal_id]));
          const allOn = tickable.length > 0 && tickable.every((step) => (
            isTicked(state.ticks, row.signal_id, step.id)
          ));
          return (
            <tr key={row.signal_id} data-testid="evaluation-matrix-row" data-signal-id={row.signal_id}>
              <td>
                <input
                  type="checkbox"
                  aria-label={`Select ${row.signal_id}`}
                  checked={allOn}
                  disabled={!setupReady}
                  onChange={() => actions.toggleTarget({ scope: "row", signalId: row.signal_id })}
                />
              </td>
              <td>{row.record_id}</td>
              <td data-testid={`evaluation-row-set-${row.signal_id}`}>
                {state.splitSets.sets[row.signal_id] || "tune"}
              </td>
              {steps.map((step) => (
                <td key={step.id}>
                  <CellCheck row={row} step={step.id} />
                </td>
              ))}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function MatrixHeader() {
  const { state, actions, setupReady } = useEvaluation();
  const steps = defaultSteps(state.steps);
  return (
    <div className="evaluation-matrix-header" data-testid="evaluation-matrix-header">
      {steps.map((step) => (
        <div
          key={step.id}
          className="evaluation-matrix-header-cell"
          data-testid={`evaluation-column-${step.id}`}
          data-paid={step.paid ? "true" : "false"}
        >
          <button
            type="button"
            className="evaluation-column-label"
            disabled={!setupReady}
            onClick={() => actions.toggleTarget({ scope: "column", step: step.id })}
          >
            {step.label}{step.paid ? " (paid)" : ""}
          </button>
          <button
            type="button"
            className="signal-open-button"
            disabled={!setupReady || state.job?.status === "running"}
            data-testid={`evaluation-run-column-${step.id}`}
            onClick={() => void actions.run(step.id)}
          >
            Run
          </button>
        </div>
      ))}
    </div>
  );
}

export function SelectionMatrix() {
  const { state, actions, fold, setupReady } = useEvaluation();
  const groups = groupDatasetRecords(state.tests, state.datasets);
  const treeGroups: PatientSignalGroup[] = groups.map((group) => {
    const ids = group.records.map((row) => row.signal_id);
    const selectedCount = ids.filter((id) => (state.ticks[id] ?? []).length > 0).length;
    const children = group.direct ? (
      <RecordTable records={group.records} />
    ) : (
      <PatientSignalTree
        patients={[]}
        groups={group.patients.map((patient) => {
          const patientSelected = patient.records.filter((row) => (
            (state.ticks[row.signal_id] ?? []).length > 0
          )).length;
          return {
            id: patient.id,
            name: patient.patientId,
            checkbox: {
              checked: patient.records.length > 0 && patientSelected === patient.records.length,
              indeterminate: patientSelected > 0 && patientSelected < patient.records.length,
              onChange: () => actions.toggleTarget({ scope: "group", groupId: patient.id }),
              testId: `evaluation-patient-check-${patient.patientId}`,
              ariaLabel: `Select all records for ${patient.patientId}`,
            },
            children: <RecordTable records={patient.records} />,
          };
        })}
        isPatientOpen={fold.isOpen}
        onTogglePatientFold={(id, shiftKey) => fold.toggle(id, { recursive: shiftKey })}
        onFoldAll={fold.foldAll}
        onUnfoldAll={() => fold.unfoldAll(group.patients.map((item) => item.id))}
        readOnly
        heading=""
        showHeading={false}
      />
    );
    return {
      id: group.id,
      name: group.title,
      checkbox: {
        checked: ids.length > 0 && selectedCount === ids.length,
        indeterminate: selectedCount > 0 && selectedCount < ids.length,
        onChange: () => actions.toggleTarget({ scope: "group", groupId: group.id }),
        testId: `evaluation-dataset-check-${group.dataset}`,
        ariaLabel: `Select all records in ${group.title}`,
      },
      count: `${selectedCount}/${ids.length}`,
      actions: <SplitSelector dataset={group.dataset} />,
      children,
    };
  });

  return (
    <div data-disabled={setupReady ? "false" : "true"}>
      <PatientSignalTree
        patients={[]}
        groups={treeGroups}
        isPatientOpen={fold.isOpen}
        onTogglePatientFold={(id, shiftKey) => fold.toggle(id, { recursive: shiftKey })}
        onFoldAll={fold.foldAll}
        onUnfoldAll={() => fold.unfoldAll(groups.map((group) => group.id))}
        readOnly
        heading="Records"
        listTestId="evaluation-matrix"
        foldAllTestId="evaluation-select-fold-all"
        unfoldAllTestId="evaluation-select-unfold-all"
      />
    </div>
  );
}
