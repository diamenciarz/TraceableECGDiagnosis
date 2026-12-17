import type { PatientDocument, PatientRecord, SignalCatalogDataset, SignalCatalogRecord } from "../types";
import type { SelectionTreeAction, SelectionTreeItem } from "./selectionTree";

export const SIGNAL_CONTEXT_PREFIX = "signal-context:";
export const SIGNAL_ANNOTATIONS_PREFIX = "signal-annotations:";

export type SignalTreeOptions = {
  testIdPrefix: string;
  editable?: boolean;
  nestedContext?: boolean;
  onClearRuleCache?: (signalId: string) => void | Promise<void>;
  ruleCacheSignalIds?: ReadonlySet<string>;
  onRename?: (signalId: string, name: string) => void;
  onDelete?: (signalId: string, name: string) => void;
  onAddContext?: (signalId: string, name: string) => void;
  onDeleteContext?: (signalId: string, name: string) => void;
};

export function signalContextValue(signalId: string): string {
  return `${SIGNAL_CONTEXT_PREFIX}${signalId}`;
}

export function signalIdFromContextValue(value: string): string | null {
  return value.startsWith(SIGNAL_CONTEXT_PREFIX) ? value.slice(SIGNAL_CONTEXT_PREFIX.length) : null;
}

export function signalAnnotationsValue(signalId: string): string {
  return `${SIGNAL_ANNOTATIONS_PREFIX}${signalId}`;
}

export function signalIdFromAnnotationsValue(value: string): string | null {
  return value.startsWith(SIGNAL_ANNOTATIONS_PREFIX) ? value.slice(SIGNAL_ANNOTATIONS_PREFIX.length) : null;
}

export function isUploadedPatientSignal(signalId: string | null | undefined): boolean {
  const id = (signalId ?? "").trim();
  return id.startsWith("uploaded:") && !id.startsWith("uploaded:live/");
}

export function recordForSignal(patient: PatientRecord | null, signalId: string): SignalCatalogRecord | null {
  if (!patient || !signalId) {
    return null;
  }
  for (const dataset of patient.datasets) {
    const record = dataset.records.find((item) => item.signal_id === signalId);
    if (record) {
      return record;
    }
  }
  return null;
}

export function documentsForDiagnose(patient: PatientRecord | null, signalId: string): PatientDocument[] {
  const documents = [...(patient?.documents ?? [])];
  const record = recordForSignal(patient, signalId);
  if (record?.has_context && record.signal_id) {
    documents.push({
      name: "context",
      link: signalContextValue(record.signal_id),
      text_link: signalContextValue(record.signal_id),
      source: "signal",
      media: "text",
    });
  }
  return documents;
}

export function itemsFromDatasets(
  datasets: SignalCatalogDataset[],
  options: SignalTreeOptions,
): SelectionTreeItem[] {
  const prefix = options.testIdPrefix;
  return datasets.map((dataset) => ({
    key: `dataset:${dataset.name}`,
    label: dataset.name,
    folderTestId: `${prefix}-dataset-${dataset.name}`,
    toggleTestId: `${prefix}-toggle-${dataset.name}`,
    emptyMessage: "No signals",
    children: dataset.records.map((record) => recordItem(record, dataset.name, options)),
  }));
}

function recordItem(
  record: SignalCatalogRecord,
  datasetName: string,
  options: SignalTreeOptions,
): SelectionTreeItem {
  const prefix = options.testIdPrefix;
  const selectable = Boolean(record.selectable && record.signal_id);
  const signalId = record.signal_id ?? `${record.source_kind}:${datasetName}/${record.name}`;
  const actions = recordActions(record, signalId, options, selectable);
  if (!options.nestedContext || !selectable) {
    return {
      key: signalId,
      label: record.name,
      value: selectable ? record.signal_id as string : undefined,
      disabled: !selectable,
      note: selectable ? undefined : `corrupted: ${record.corrupt_reason ?? "npy missing"}`,
      actions: actions.length > 0 ? actions : undefined,
    };
  }
  const children: SelectionTreeItem[] = [];
  if (record.has_context) {
    const contextActions: SelectionTreeAction[] = [];
    if (options.editable && options.onDeleteContext) {
      contextActions.push({
        label: `Delete context for ${record.name}`,
        testId: `${prefix}-delete-context-${signalId}`,
        icon: "delete",
        danger: true,
        onClick: () => options.onDeleteContext?.(signalId, record.name),
      });
    }
    children.push({
      key: `${signalId}:context`,
      label: "context",
      value: signalContextValue(signalId),
      leafTestId: `${prefix}-context-${signalId}`,
      actions: contextActions.length > 0 ? contextActions : undefined,
    });
  } else if (options.editable && options.onAddContext) {
    actions.push({
      label: `Add context to ${record.name}`,
      testId: `${prefix}-add-context-${signalId}`,
      icon: "add",
      onClick: () => options.onAddContext?.(signalId, record.name),
    });
  }
  return {
    key: signalId,
    label: record.name,
    value: signalId,
    folderTestId: `${prefix}-folder-${signalId}`,
    toggleTestId: `${prefix}-toggle-${signalId}`,
    leafTestId: `${prefix}-file-${signalId}`,
    emptyMessage: "No signal context",
    children,
    actions: actions.length > 0 ? actions : undefined,
  };
}

function recordActions(
  record: SignalCatalogRecord,
  signalId: string,
  options: SignalTreeOptions,
  selectable: boolean,
): SelectionTreeAction[] {
  const prefix = options.testIdPrefix;
  const actions: SelectionTreeAction[] = [];
  if (
    selectable
    && record.signal_id
    && options.onClearRuleCache
    && options.ruleCacheSignalIds?.has(record.signal_id)
  ) {
    const cachedId = record.signal_id;
    actions.push({
      label: "Clear rule cache",
      testId: `diagnose-clear-rule-cache-${cachedId}`,
      icon: "broom",
      onClick: () => {
        void options.onClearRuleCache?.(cachedId);
      },
    });
  }
  if (options.editable && record.source_kind === "uploaded") {
    if (options.onRename) {
      actions.push({
        label: `Rename ${record.name}`,
        testId: `${prefix}-edit-${signalId}`,
        icon: "edit",
        onClick: () => options.onRename?.(signalId, record.name),
      });
    }
    if (options.onDelete) {
      actions.push({
        label: `Delete ${record.name}`,
        testId: `${prefix}-delete-${signalId}`,
        icon: "delete",
        danger: true,
        onClick: () => options.onDelete?.(signalId, record.name),
      });
    }
  }
  return actions;
}

export function patientHasSignal(patient: PatientRecord | null, signalId: string): boolean {
  if (!patient || !signalId) {
    return false;
  }
  return patient.datasets.some((dataset) => (
    dataset.records.some((record) => record.selectable && record.signal_id === signalId)
  ));
}
