import type { PatientRecord } from "../types";

export function orderedPatients(patients: PatientRecord[]): PatientRecord[] {
  return [
    ...patients.filter((patient) => patient.kind !== "builtin"),
    ...patients.filter((patient) => patient.kind === "builtin"),
  ];
}
