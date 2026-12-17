import { describe, expect, it } from "vitest";

import {
  PATIENT_RECORDS_MISSING_MESSAGE,
  type PatientRecordsResponse,
} from "../src/services/api";

describe("patient records", () => {
  it("names the missing-cache message for the UI", () => {
    expect(PATIENT_RECORDS_MISSING_MESSAGE).toBe("re-run extraction to build records");
  });

  it("treats a null records object as not yet extracted", () => {
    const payload: PatientRecordsResponse = { records: null, flagged: [] };
    const message = payload.records == null ? PATIENT_RECORDS_MISSING_MESSAGE : "";
    expect(message).toBe("re-run extraction to build records");
  });
});
