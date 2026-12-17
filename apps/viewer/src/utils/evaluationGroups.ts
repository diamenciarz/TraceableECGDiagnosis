import type { PatientRecord } from "../types";

export const OTHER_RECORDINGS_ID = "other-recordings";
export const OTHER_RECORDINGS_NAME = "Other recordings";

export function patientIdForSignal(
  patients: readonly PatientRecord[],
  signalId: string,
): string | null {
  for (const patient of patients) {
    for (const dataset of patient.datasets) {
      if (dataset.records.some((record) => record.signal_id === signalId)) {
        return patient.id;
      }
    }
  }
  return null;
}

export function groupIdForSignal(
  patients: readonly PatientRecord[],
  signalId: string,
): string {
  return patientIdForSignal(patients, signalId) ?? OTHER_RECORDINGS_ID;
}

export function firstAppearancePatientOrder(
  signalIds: readonly string[],
  patients: readonly PatientRecord[],
): string[] {
  const seen = new Set<string>();
  const order: string[] = [];
  let hasOther = false;
  for (const signalId of signalIds) {
    const id = patientIdForSignal(patients, signalId);
    if (!id) {
      hasOther = true;
      continue;
    }
    if (!seen.has(id)) {
      seen.add(id);
      order.push(id);
    }
  }
  if (hasOther) {
    order.push(OTHER_RECORDINGS_ID);
  }
  return order;
}

export function resolvePatientOrder(
  signalIds: readonly string[],
  patients: readonly PatientRecord[],
  savedPatientOrder: readonly string[] = [],
): string[] {
  const present = new Set<string>();
  let hasOther = false;
  for (const signalId of signalIds) {
    const id = patientIdForSignal(patients, signalId);
    if (id) {
      present.add(id);
    } else {
      hasOther = true;
    }
  }
  const used = new Set<string>();
  const order: string[] = [];
  for (const id of savedPatientOrder) {
    if (id === OTHER_RECORDINGS_ID || used.has(id) || !present.has(id)) {
      continue;
    }
    order.push(id);
    used.add(id);
  }
  for (const id of firstAppearancePatientOrder(signalIds, patients)) {
    if (id === OTHER_RECORDINGS_ID || used.has(id) || !present.has(id)) {
      continue;
    }
    order.push(id);
    used.add(id);
  }
  if (hasOther) {
    order.push(OTHER_RECORDINGS_ID);
  }
  return order;
}

export function regroupSignalIds(
  signalIds: readonly string[],
  patientOrder: readonly string[],
  patients: readonly PatientRecord[],
): string[] {
  const buckets = new Map<string, string[]>();
  for (const id of patientOrder) {
    buckets.set(id, []);
  }
  if (!buckets.has(OTHER_RECORDINGS_ID)) {
    buckets.set(OTHER_RECORDINGS_ID, []);
  }
  for (const signalId of signalIds) {
    const groupId = groupIdForSignal(patients, signalId);
    const bucket = buckets.get(groupId) ?? buckets.get(OTHER_RECORDINGS_ID);
    bucket?.push(signalId);
  }
  const grouped: string[] = [];
  for (const id of patientOrder) {
    grouped.push(...(buckets.get(id) ?? []));
  }
  if (!patientOrder.includes(OTHER_RECORDINGS_ID)) {
    grouped.push(...(buckets.get(OTHER_RECORDINGS_ID) ?? []));
  }
  return grouped;
}

export function groupItemsByPatient<T extends { signal_id: string }>(
  items: readonly T[],
  patientOrder: readonly string[],
  patients: readonly PatientRecord[],
): Array<{ id: string; items: T[] }> {
  const buckets = new Map<string, T[]>();
  for (const id of patientOrder) {
    buckets.set(id, []);
  }
  for (const item of items) {
    const groupId = groupIdForSignal(patients, item.signal_id);
    buckets.get(groupId)?.push(item);
  }
  return patientOrder
    .map((id) => ({ id, items: buckets.get(id) ?? [] }))
    .filter((group) => group.items.length > 0);
}

export function selectedInDisplayedOrder(
  displayedIds: readonly string[],
  selected: readonly string[],
): string[] {
  const chosen = new Set(selected);
  return displayedIds.filter((id) => chosen.has(id));
}

export function movablePatientIds(patientOrder: readonly string[]): string[] {
  return patientOrder.filter((id) => id !== OTHER_RECORDINGS_ID);
}
