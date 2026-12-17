import type { DatasetSummary, EvaluationTest } from "../types";

export type MatrixPatientGroup = {
  id: string;
  patientId: string;
  records: EvaluationTest[];
};

export type MatrixDatasetGroup = {
  id: string;
  dataset: string;
  title: string;
  direct: boolean;
  patients: MatrixPatientGroup[];
  records: EvaluationTest[];
};

export function datasetGroupId(dataset: string): string {
  return `dataset:${dataset}`;
}

export function patientGroupId(dataset: string, patientId: string): string {
  return `dataset:${dataset}/patient:${patientId}`;
}

export function groupDatasetRecords(
  tests: EvaluationTest[],
  datasets: DatasetSummary[] = [],
): MatrixDatasetGroup[] {
  const titles = new Map(datasets.map((row) => [row.name, row.title || row.name]));
  const byDataset = new Map<string, EvaluationTest[]>();
  for (const row of tests) {
    const name = row.dataset || "unknown";
    const list = byDataset.get(name) ?? [];
    list.push(row);
    byDataset.set(name, list);
  }
  const groups: MatrixDatasetGroup[] = [];
  for (const [dataset, records] of byDataset) {
    const direct = records.every((row) => !row.patient_id || row.patient_id === row.record_id);
    const byPatient = new Map<string, EvaluationTest[]>();
    for (const row of records) {
      const patientId = row.patient_id || row.record_id;
      const list = byPatient.get(patientId) ?? [];
      list.push(row);
      byPatient.set(patientId, list);
    }
    const patients: MatrixPatientGroup[] = [...byPatient.entries()].map(([patientId, items]) => ({
      id: patientGroupId(dataset, patientId),
      patientId,
      records: items,
    }));
    groups.push({
      id: datasetGroupId(dataset),
      dataset,
      title: titles.get(dataset) ?? dataset,
      direct,
      patients,
      records,
    });
  }
  return groups;
}

export function groupMemberIds(groups: MatrixDatasetGroup[]): Record<string, string[]> {
  const members: Record<string, string[]> = {};
  for (const group of groups) {
    members[group.id] = group.records.map((row) => row.signal_id);
    for (const patient of group.patients) {
      members[patient.id] = patient.records.map((row) => row.signal_id);
    }
  }
  return members;
}

export function datasetNameFromSignal(signalId: string, tests: EvaluationTest[]): string {
  const row = tests.find((item) => item.signal_id === signalId);
  if (row?.dataset) {
    return row.dataset;
  }
  const match = /^dataset:([^/]+)\//.exec(signalId);
  return match?.[1] ?? "";
}
