import type { ReactNode } from "react";

import type { PatientRecord, SignalCatalogRecord } from "../../types";
import { FoldAllButtons } from "../FoldAllButtons";
import { FoldTree } from "../kit/FoldTree";
import { Icon } from "../kit/Icon";

import { orderedPatients } from "../../utils/orderedPatients";

export { orderedPatients };

function recordsOf(patient: PatientRecord): SignalCatalogRecord[] {
  return patient.datasets.flatMap((dataset) => dataset.records);
}

export type PatientSignalActionTarget =
  | { scope: "patient"; patient: PatientRecord }
  | { scope: "signal"; patient: PatientRecord; record: SignalCatalogRecord; signalId: string };

export type PatientSignalGroupCheckbox = {
  checked: boolean;
  indeterminate?: boolean;
  onChange: () => void;
  testId?: string;
  ariaLabel?: string;
};

export type PatientSignalGroup = {
  id: string;
  name: string;
  checkbox?: PatientSignalGroupCheckbox;
  count?: ReactNode;
  countTestId?: string;
  selected?: boolean;
  onSelect?: () => void;
  actions?: ReactNode;
  children: ReactNode;
  draggable?: boolean;
  onDragStart?: () => void;
  onDrop?: () => void;
};

export type PatientSignalTreeProps = {
  patients: PatientRecord[];
  selectedPatientId?: string;
  selectedSignalId?: string;
  isPatientOpen: (patientId: string) => boolean;
  onTogglePatientFold: (patientId: string, shiftKey: boolean) => void;
  onFoldAll: () => void;
  onUnfoldAll: () => void;
  readOnly?: boolean;
  busy?: boolean;
  showHeading?: boolean;
  heading?: string;
  foldAllTestId?: string;
  unfoldAllTestId?: string;
  listTestId?: string;
  groups?: PatientSignalGroup[];
  onSelectPatient?: (patientId: string) => void;
  onSelectSignal?: (patientId: string, signalId: string) => void;
  renderActions?: (target: PatientSignalActionTarget) => ReactNode;
  onAddPatient?: () => void;
  onUploadSignal?: (patientId: string) => void;
  onRenamePatient?: (patient: PatientRecord) => void;
  onDeletePatient?: (patient: PatientRecord) => void;
  onRenameSignal?: (patientId: string, signalId: string, name: string) => void;
  onDeleteSignal?: (patientId: string, signalId: string, name: string) => void;
};

function GroupCheckbox({
  checked,
  indeterminate = false,
  onChange,
  testId,
  ariaLabel,
}: PatientSignalGroupCheckbox) {
  return (
    <input
      type="checkbox"
      checked={checked}
      ref={(node) => {
        if (node) {
          node.indeterminate = Boolean(indeterminate) && !checked;
        }
      }}
      aria-label={ariaLabel}
      data-testid={testId}
      onClick={(event) => event.stopPropagation()}
      onChange={(event) => {
        event.stopPropagation();
        onChange();
      }}
    />
  );
}

export function PatientSignalTree({
  patients,
  selectedPatientId = "",
  selectedSignalId = "",
  isPatientOpen,
  onTogglePatientFold,
  onFoldAll,
  onUnfoldAll,
  readOnly = false,
  busy = false,
  showHeading = true,
  heading = "Patients/Signals",
  foldAllTestId = "patient-context-fold-all",
  unfoldAllTestId = "patient-context-unfold-all",
  listTestId,
  groups,
  onSelectPatient,
  onSelectSignal,
  renderActions,
  onAddPatient,
  onUploadSignal,
  onRenamePatient,
  onDeletePatient,
  onRenameSignal,
  onDeleteSignal,
}: PatientSignalTreeProps) {
  const ordered = orderedPatients(patients);

  function patientActions(patient: PatientRecord): ReactNode {
    const extra = renderActions?.({ scope: "patient", patient });
    if (readOnly) {
      return extra ?? null;
    }
    if (patient.kind !== "user") {
      return extra ?? null;
    }
    return (
      <>
        {extra}
        <div className="source-extractor-version-actions">
          <button
            type="button"
            className="source-extractor-icon-btn"
            data-testid={`patient-signal-upload-${patient.id}`}
            disabled={busy}
            aria-label={`Upload signal for ${patient.name}`}
            title="Upload signal"
            onClick={(event) => {
              event.stopPropagation();
              onUploadSignal?.(patient.id);
            }}
          >
            <Icon name="upload" label="Upload" showLabel={false} />
          </button>
          <button
            type="button"
            className="source-extractor-icon-btn"
            data-testid={`patient-edit-${patient.id}`}
            disabled={busy}
            aria-label={`Rename ${patient.name}`}
            title="Rename patient"
            onClick={() => onRenamePatient?.(patient)}
          >
            <Icon name="edit" label="Edit" showLabel={false} />
          </button>
          <button
            type="button"
            className="source-extractor-icon-btn is-danger"
            data-testid={`patient-delete-${patient.id}`}
            disabled={busy}
            aria-label={`Delete ${patient.name}`}
            title="Delete patient"
            onClick={() => onDeletePatient?.(patient)}
          >
            <Icon name="delete" label="Delete" showLabel={false} />
          </button>
        </div>
      </>
    );
  }

  function signalActions(
    patient: PatientRecord,
    record: SignalCatalogRecord,
    signalId: string,
    canEditSignal: boolean,
  ): ReactNode {
    const extra = renderActions?.({ scope: "signal", patient, record, signalId });
    if (readOnly || !canEditSignal) {
      return extra ?? null;
    }
    return (
      <>
        {extra}
        <div className="source-extractor-version-actions">
          <button
            type="button"
            className="source-extractor-icon-btn"
            data-testid={`patient-signal-edit-${signalId}`}
            disabled={busy}
            aria-label={`Rename ${record.name}`}
            title="Rename signal"
            onClick={() => onRenameSignal?.(patient.id, signalId, record.name)}
          >
            <Icon name="edit" label="Edit" showLabel={false} />
          </button>
          <button
            type="button"
            className="source-extractor-icon-btn is-danger"
            data-testid={`patient-signal-delete-${signalId}`}
            disabled={busy}
            aria-label={`Delete ${record.name}`}
            title="Delete signal"
            onClick={() => onDeleteSignal?.(patient.id, signalId, record.name)}
          >
            <Icon name="delete" label="Delete" showLabel={false} />
          </button>
        </div>
      </>
    );
  }

  function defaultChildren(patient: PatientRecord, patientSelected: boolean): ReactNode {
    const signals = recordsOf(patient);
    if (signals.length === 0) {
      return (
        <p className="patient-context-note" data-testid={`patient-signals-empty-${patient.id}`}>
          No signals
        </p>
      );
    }
    return signals.map((record) => {
      const selectable = Boolean(record.selectable && record.signal_id);
      const signalId = record.signal_id ?? `${record.source_kind}:${record.dataset}/${record.name}`;
      const signalSelected = selectable && signalId === selectedSignalId && patientSelected;
      const canEditSignal = !readOnly && patient.kind === "user" && record.source_kind === "uploaded";
      return (
        <div key={signalId} className="patient-context-row" role="treeitem">
          {selectable ? (
            <button
              type="button"
              className={`patient-context-signal ${signalSelected ? "is-selected" : ""}`}
              aria-pressed={signalSelected}
              data-testid={`patient-signal-file-${signalId}`}
              onClick={() => onSelectSignal?.(patient.id, signalId)}
            >
              {record.name}
            </button>
          ) : (
            <span className="patient-context-signal is-disabled">
              {record.name}
              {record.corrupt_reason ? <em> corrupted: {record.corrupt_reason}</em> : null}
            </span>
          )}
          {signalActions(patient, record, signalId, canEditSignal)}
        </div>
      );
    });
  }

  const resolvedGroups: PatientSignalGroup[] = groups ?? ordered.map((patient) => {
    const patientSelected = patient.id === selectedPatientId;
    return {
      id: patient.id,
      name: patient.name,
      selected: patientSelected,
      onSelect: onSelectPatient ? () => onSelectPatient(patient.id) : undefined,
      actions: patientActions(patient),
      children: defaultChildren(patient, patientSelected),
    };
  });

  return (
    <div className="patient-signal-tree">
      {showHeading ? (
        <div className="patient-context-pane-heading">
          <h3>{heading}</h3>
          <FoldAllButtons
            onFoldAll={onFoldAll}
            onUnfoldAll={onUnfoldAll}
            foldTestId={foldAllTestId}
            unfoldTestId={unfoldAllTestId}
          />
        </div>
      ) : null}
      <div className="patient-context-patient-list" role="tree" data-testid={listTestId}>
        {resolvedGroups.map((group) => {
          const expanded = isPatientOpen(group.id);
          return (
            <FoldTree
              key={group.id}
              nodeTestId={`patient-node-${group.id}`}
              expanded={expanded}
              onToggleFold={(shiftKey) => onTogglePatientFold(group.id, shiftKey)}
              foldTestId={`patient-fold-${group.id}`}
              foldAriaLabel={expanded ? `Collapse ${group.name}` : `Expand ${group.name}`}
              label={group.name}
              selected={group.selected}
              onSelect={group.onSelect}
              selectTestId={`patient-row-${group.id}`}
              selectClassName="patient-context-patient"
              count={group.count}
              countTestId={group.countTestId}
              leading={group.checkbox ? <GroupCheckbox {...group.checkbox} /> : null}
              actions={group.actions}
              rowDraggable={group.draggable}
              onRowDragStart={group.onDragStart}
              onRowDrop={group.onDrop}
            >
              {group.children}
            </FoldTree>
          );
        })}
        {!readOnly && onAddPatient ? (
          <button
            type="button"
            className="source-extractor-add-version patient-context-add"
            data-testid="patient-add"
            disabled={busy}
            onClick={onAddPatient}
          >
            <Icon name="add" label="Add" showLabel={false} />
            <span>Add patient</span>
          </button>
        ) : null}
      </div>
    </div>
  );
}
