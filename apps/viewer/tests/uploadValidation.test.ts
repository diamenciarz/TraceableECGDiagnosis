import { describe, expect, it } from "vitest";

import { inspectJsonKeys, validateUploadAttempt } from "../src/utils/uploadValidation";

function jsonFile(name: string, value: unknown): File {
  return new File([JSON.stringify(value)], name, { type: "application/json" });
}

function npyFile(name: string): File {
  return new File([new Uint8Array([1, 2, 3])], name, { type: "application/octet-stream" });
}

describe("inspectJsonKeys", () => {
  it("marks accepted, missing, invalid, and unknown keys", () => {
    const reports = inspectJsonKeys({
      fs: 500,
      channels: ["I", "II"],
      subject: { id: "51" },
      inflations: [{ phase: "BI1" }],
      diagnoses: "STEMI",
    });
    expect(reports).toEqual(expect.arrayContaining([
      expect.objectContaining({ key: "fs", status: "accepted" }),
      expect.objectContaining({ key: "channels", status: "accepted" }),
      expect.objectContaining({ key: "subject", status: "unknown" }),
      expect.objectContaining({ key: "inflations", status: "unknown" }),
      expect.objectContaining({ key: "diagnoses", status: "invalid" }),
    ]));
    expect(reports.some((item) => item.key === "fs" && item.status === "missing")).toBe(false);
    const demographics = inspectJsonKeys({ fs: 500, channels: ["I"], subject: { age: 51 } });
    expect(demographics).toContainEqual(expect.objectContaining({ key: "subject", status: "unknown" }));
    const documents = inspectJsonKeys({
      fs: 500,
      channels: ["I"],
      documents: [{ name: "note", link: "documents/note.txt" }],
    });
    expect(documents).toContainEqual(expect.objectContaining({ key: "documents", status: "accepted" }));
  });

  it("reports missing required keys", () => {
    const reports = inspectJsonKeys({ dataset: "ludb" });
    expect(reports.filter((item) => item.status === "missing").map((item) => item.key)).toEqual(["fs", "channels"]);
    expect(reports).toContainEqual(expect.objectContaining({ key: "dataset", status: "accepted" }));
  });
});

describe("validateUploadAttempt", () => {
  it("rejects mismatched stems and still inspects JSON keys", async () => {
    const reports = await validateUploadAttempt([
      npyFile("039c.npy"),
      jsonFile("other.json", { fs: 500, channels: ["I"], scp_codes: { NSR: 100 } }),
    ]);
    expect(reports).toHaveLength(2);
    expect(reports.some((report) => report.fileIssues.some((issue) => issue.includes("do not match")))).toBe(true);
    const jsonReport = reports.find((report) => report.jsonName === "other.json");
    expect(jsonReport?.jsonKeyReports).toEqual(expect.arrayContaining([
      expect.objectContaining({ key: "fs", status: "accepted" }),
      expect.objectContaining({ key: "channels", status: "accepted" }),
      expect.objectContaining({ key: "scp_codes", status: "unknown" }),
    ]));
  });

  it("rejects a lone npy or unexpected type", async () => {
    const missingJson = await validateUploadAttempt([npyFile("rec.npy")]);
    expect(missingJson).toHaveLength(1);
    expect(missingJson[0].canUpload).toBe(false);
    expect(missingJson[0].fileIssues.some((issue) => issue.includes("Missing rec.json"))).toBe(true);

    const badType = await validateUploadAttempt([
      npyFile("rec.npy"),
      jsonFile("rec.json", { fs: 500, channels: ["I"] }),
      new File(["x"], "rec.pkl", { type: "application/octet-stream" }),
    ]);
    expect(badType.some((report) => report.fileIssues.some((issue) => issue.includes("rec.pkl")))).toBe(true);
    expect(badType.some((report) => report.canUpload && report.npyName === "rec.npy")).toBe(true);
  });

  it("accepts a matching pair with a valid interface JSON", async () => {
    const reports = await validateUploadAttempt([
      npyFile("039c.npy"),
      jsonFile("039c.json", {
        fs: 1000,
        channels: ["I", "II"],
        subject: { subject_id: "039c" },
      }),
    ]);
    expect(reports).toHaveLength(1);
    expect(reports[0].canUpload).toBe(true);
    expect(reports[0].fileIssues).toEqual([]);
    expect(reports[0].jsonKeyReports.map((item) => item.key)).toEqual(["fs", "channels", "subject"]);
    expect(reports[0].jsonKeyReports).toContainEqual(expect.objectContaining({ key: "subject", status: "unknown" }));
  });

  it("validates multiple npy/json pairs independently", async () => {
    const reports = await validateUploadAttempt([
      npyFile("a.npy"),
      jsonFile("a.json", { fs: 500, channels: ["I"] }),
      npyFile("b.npy"),
      jsonFile("b.json", { dataset: "ludb" }),
    ]);
    expect(reports).toHaveLength(2);
    const a = reports.find((report) => report.stem === "a");
    const b = reports.find((report) => report.stem === "b");
    expect(a?.canUpload).toBe(true);
    expect(b?.canUpload).toBe(false);
    expect(b?.jsonKeyReports.some((item) => item.key === "fs" && item.status === "missing")).toBe(true);
  });
});
