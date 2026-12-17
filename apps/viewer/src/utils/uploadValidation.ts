export const ACCEPTED_JSON_KEYS = [
  "fs",
  "channels",
  "dataset",
  "record_id",
  "n_samples",
  "documents",
  "ground_truth",
  "diagnoses",
  "delineation",
  "regions",
  "events",
  "territories",
] as const;

export type AcceptedJsonKey = (typeof ACCEPTED_JSON_KEYS)[number];

export type JsonKeyStatus = "accepted" | "invalid" | "unknown" | "missing";

export type JsonKeyReport = {
  key: string;
  status: JsonKeyStatus;
  detail: string;
};

export type UploadValidationReport = {
  id: string;
  stem: string;
  canUpload: boolean;
  uploaded: boolean;
  title: string;
  summary: string;
  fileIssues: string[];
  selectedNames: string[];
  npyName: string | null;
  jsonName: string | null;
  npyFile: File | null;
  jsonFile: File | null;
  jsonParseError: string | null;
  jsonKeyReports: JsonKeyReport[];
  apiError: string | null;
};

const ACCEPTED_KEY_SET = new Set<string>(ACCEPTED_JSON_KEYS);
const REQUIRED_JSON_KEYS = ["fs", "channels"] as const;

function fileNameOnly(path: string): string {
  return path.split(/[/\\]/).pop() ?? path;
}

export function fileStem(filename: string): string {
  const base = fileNameOnly(filename);
  const lower = base.toLowerCase();
  if (lower.endsWith(".npy")) {
    return base.slice(0, -4);
  }
  if (lower.endsWith(".json")) {
    return base.slice(0, -5);
  }
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(0, dot) : base;
}

export function isNpyName(filename: string): boolean {
  return fileNameOnly(filename).toLowerCase().endsWith(".npy");
}

export function isJsonName(filename: string): boolean {
  return fileNameOnly(filename).toLowerCase().endsWith(".json");
}

export function isTextDocumentName(filename: string): boolean {
  const lower = fileNameOnly(filename).toLowerCase();
  return lower.endsWith(".txt") || lower.endsWith(".md");
}

export function collectTextDocuments(files: File[]): File[] {
  return files.filter((file) => isTextDocumentName(file.name));
}

function isPositiveNumber(value: unknown): boolean {
  if (typeof value === "number") {
    return Number.isFinite(value) && value > 0;
  }
  if (typeof value === "string" && value.trim()) {
    const parsed = Number(value);
    return Number.isFinite(parsed) && parsed > 0;
  }
  return false;
}

function isNonEmptyString(value: unknown): boolean {
  return typeof value === "string" ? value.trim().length > 0 : typeof value === "number";
}

function reportKnownKey(key: AcceptedJsonKey, value: unknown): JsonKeyReport {
  switch (key) {
    case "fs":
      return isPositiveNumber(value)
        ? { key, status: "accepted", detail: `${value} Hz` }
        : { key, status: "invalid", detail: "must be a positive number (Hz)" };
    case "channels":
      if (!Array.isArray(value) || value.length === 0 || value.some((item) => !isNonEmptyString(item))) {
        return { key, status: "invalid", detail: "must be a non-empty list of lead names" };
      }
      return { key, status: "accepted", detail: `${value.length} lead${value.length === 1 ? "" : "s"}` };
    case "dataset":
    case "record_id":
      return isNonEmptyString(value)
        ? { key, status: "accepted", detail: String(value) }
        : { key, status: "invalid", detail: "must be a non-empty string" };
    case "n_samples":
      return isPositiveNumber(value)
        ? { key, status: "accepted", detail: String(value) }
        : { key, status: "invalid", detail: "must be a positive integer" };
    case "documents":
      if (!Array.isArray(value)) {
        return { key, status: "invalid", detail: "must be an array of {name, link}" };
      }
      if (value.some((item) => (
        !item
        || typeof item !== "object"
        || Array.isArray(item)
        || !isNonEmptyString((item as { link?: unknown }).link)
      ))) {
        return { key, status: "invalid", detail: "each item needs a link string" };
      }
      return { key, status: "accepted", detail: `${value.length} document(s)` };
    case "ground_truth":
      if (!value || typeof value !== "object" || Array.isArray(value)) {
        return { key, status: "invalid", detail: "must be an object" };
      }
      return { key, status: "accepted", detail: `${Object.keys(value as object).length} field(s)` };
    case "diagnoses":
      if (!Array.isArray(value)) {
        return { key, status: "invalid", detail: "must be an array of {label, id?, group?}" };
      }
      if (value.some((item) => !item || typeof item !== "object" || Array.isArray(item) || !isNonEmptyString((item as { label?: unknown }).label))) {
        return { key, status: "invalid", detail: "each item needs a label string" };
      }
      return { key, status: "accepted", detail: `${value.length} diagnosis chip(s)` };
    case "delineation":
      if (!value || typeof value !== "object" || Array.isArray(value)) {
        return { key, status: "invalid", detail: "must be { lead: { feature: [samples] } }" };
      }
      return { key, status: "accepted", detail: `${Object.keys(value as object).length} lead(s)` };
    case "regions":
      if (!Array.isArray(value)) {
        return { key, status: "invalid", detail: "must be an array of {label, start_sample, end_sample}" };
      }
      return { key, status: "accepted", detail: `${value.length} region(s)` };
    case "events":
      if (!Array.isArray(value)) {
        return { key, status: "invalid", detail: "must be an array of {label, sample}" };
      }
      return { key, status: "accepted", detail: `${value.length} event(s)` };
    case "territories":
      if (!Array.isArray(value)) {
        return { key, status: "invalid", detail: "must be an array of {artery, leads?}" };
      }
      return { key, status: "accepted", detail: `${value.length} territor${value.length === 1 ? "y" : "ies"}` };
    default:
      return { key, status: "unknown", detail: "not in the viewer interface" };
  }
}

export function inspectJsonKeys(data: Record<string, unknown>): JsonKeyReport[] {
  const reports: JsonKeyReport[] = [];
  for (const required of REQUIRED_JSON_KEYS) {
    if (!(required in data)) {
      reports.push({
        key: required,
        status: "missing",
        detail: "required by the viewer interface",
      });
    }
  }
  for (const key of Object.keys(data)) {
    if (ACCEPTED_KEY_SET.has(key)) {
      reports.push(reportKnownKey(key as AcceptedJsonKey, data[key]));
    } else {
      reports.push({
        key,
        status: "unknown",
        detail: "not in the viewer interface (ignored)",
      });
    }
  }
  return reports;
}

export function emptyUploadReport(overrides: Partial<UploadValidationReport> = {}): UploadValidationReport {
  return {
    id: overrides.id ?? "upload",
    stem: overrides.stem ?? "",
    canUpload: false,
    uploaded: false,
    title: "Upload failed",
    summary: "Choose one <name>.npy file and its companion <name>.json file.",
    fileIssues: [],
    selectedNames: [],
    npyName: null,
    jsonName: null,
    npyFile: null,
    jsonFile: null,
    jsonParseError: null,
    jsonKeyReports: [],
    apiError: null,
    ...overrides,
  };
}

export function uploadReportHasError(report: UploadValidationReport): boolean {
  if (report.fileIssues.length > 0 || report.jsonParseError || report.apiError || !report.canUpload) {
    return true;
  }
  return report.jsonKeyReports.some((item) => item.status !== "accepted");
}

async function readFileText(file: File): Promise<string> {
  if (typeof FileReader !== "undefined") {
    const viaReader = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result ?? ""));
      reader.onerror = () => reject(reader.error ?? new Error(`Failed to read ${file.name}`));
      reader.readAsText(file);
    });
    if (viaReader && viaReader !== "[object File]") {
      return viaReader;
    }
  }
  if (typeof file.arrayBuffer === "function") {
    return new TextDecoder().decode(await file.arrayBuffer());
  }
  throw new Error(`Could not read ${file.name}`);
}

type StemGroup = {
  stem: string;
  npys: File[];
  jsons: File[];
};

async function inspectJsonFile(json: File): Promise<{
  jsonParseError: string | null;
  jsonKeyReports: JsonKeyReport[];
  blockingIssues: string[];
}> {
  try {
    const text = await readFileText(json);
    const parsed: unknown = JSON.parse(text);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      const jsonParseError = `${json.name} must be a JSON object, not ${Array.isArray(parsed) ? "an array" : typeof parsed}.`;
      return { jsonParseError, jsonKeyReports: [], blockingIssues: [jsonParseError] };
    }
    const jsonKeyReports = inspectJsonKeys(parsed as Record<string, unknown>);
    const blockingIssues = jsonKeyReports
      .filter((item) => (
        item.status === "missing"
        || (item.status === "invalid" && REQUIRED_JSON_KEYS.includes(item.key as typeof REQUIRED_JSON_KEYS[number]))
      ))
      .map((item) => (
        `JSON key "${item.key}" ${item.status === "missing" ? "is missing" : "is invalid"}: ${item.detail}.`
      ));
    return { jsonParseError: null, jsonKeyReports, blockingIssues };
  } catch (error: unknown) {
    const jsonParseError = `${json.name} is not valid JSON: ${error instanceof Error ? error.message : String(error)}`;
    return { jsonParseError, jsonKeyReports: [], blockingIssues: [jsonParseError] };
  }
}

async function validateStemGroup(group: StemGroup): Promise<UploadValidationReport> {
  const fileIssues: string[] = [];
  const selectedNames = [...group.npys, ...group.jsons].map((file) => file.name);
  const npy = group.npys.length === 1 ? group.npys[0] : null;
  const json = group.jsons.length === 1 ? group.jsons[0] : null;

  if (group.npys.length === 0) {
    fileIssues.push(`Missing ${group.stem}.npy. Upload <name>.npy together with <name>.json.`);
  } else if (group.npys.length > 1) {
    fileIssues.push(`Expected one ${group.stem}.npy file, found ${group.npys.map((file) => file.name).join(", ")}.`);
  }

  if (group.jsons.length === 0) {
    fileIssues.push(`Missing ${group.stem}.json. Upload <name>.json with the same stem as the .npy.`);
  } else if (group.jsons.length > 1) {
    fileIssues.push(`Expected one ${group.stem}.json file, found ${group.jsons.map((file) => file.name).join(", ")}.`);
  }

  let jsonParseError: string | null = null;
  let jsonKeyReports: JsonKeyReport[] = [];
  if (json) {
    const inspected = await inspectJsonFile(json);
    jsonParseError = inspected.jsonParseError;
    jsonKeyReports = inspected.jsonKeyReports;
    fileIssues.push(...inspected.blockingIssues);
  }

  const canUpload = fileIssues.length === 0 && npy !== null && json !== null;
  const pairLabel = npy && json ? `${npy.name} + ${json.name}` : selectedNames.join(" + ") || group.stem;
  return emptyUploadReport({
    id: `stem:${group.stem}`,
    stem: group.stem,
    canUpload,
    title: canUpload ? "Upload ready" : "Upload failed",
    summary: canUpload
      ? `Files match: ${pairLabel}.`
      : fileIssues[0] ?? `The files for "${group.stem}" are not a matching <name>.npy + <name>.json pair.`,
    fileIssues,
    selectedNames,
    npyName: npy?.name ?? null,
    jsonName: json?.name ?? null,
    npyFile: npy,
    jsonFile: json,
    jsonParseError,
    jsonKeyReports,
  });
}

export async function validateUploadAttempt(files: File[]): Promise<UploadValidationReport[]> {
  if (files.length === 0) {
    return [emptyUploadReport({
      id: "empty",
      summary: "No files were selected.",
      fileIssues: ["Choose one or more <name>.npy files and their companion <name>.json files."],
    })];
  }

  const groups = new Map<string, StemGroup>();
  const stemOrder: string[] = [];
  const otherFiles: File[] = [];

  for (const file of files) {
    if (!isNpyName(file.name) && !isJsonName(file.name)) {
      otherFiles.push(file);
      continue;
    }
    const stem = fileStem(file.name);
    const key = stem.toLowerCase();
    let group = groups.get(key);
    if (!group) {
      group = { stem, npys: [], jsons: [] };
      groups.set(key, group);
      stemOrder.push(key);
    }
    if (isNpyName(file.name)) {
      group.npys.push(file);
    } else {
      group.jsons.push(file);
    }
  }

  const reports: UploadValidationReport[] = [];
  for (const file of otherFiles) {
    reports.push(emptyUploadReport({
      id: `other:${file.name}`,
      stem: fileStem(file.name),
      title: "Upload failed",
      summary: `Unexpected file type: ${file.name}. Only .npy and .json are accepted.`,
      fileIssues: [`Unexpected file type: ${file.name}. Only .npy and .json are accepted.`],
      selectedNames: [file.name],
    }));
  }
  for (const key of stemOrder) {
    const group = groups.get(key);
    if (group) {
      reports.push(await validateStemGroup(group));
    }
  }

  const npyOnly = stemOrder.filter((key) => {
    const group = groups.get(key);
    return group !== undefined && group.npys.length > 0 && group.jsons.length === 0;
  });
  const jsonOnly = stemOrder.filter((key) => {
    const group = groups.get(key);
    return group !== undefined && group.jsons.length > 0 && group.npys.length === 0;
  });
  if (npyOnly.length === 1 && jsonOnly.length === 1) {
    const npyGroup = groups.get(npyOnly[0]);
    const jsonGroup = groups.get(jsonOnly[0]);
    if (npyGroup && jsonGroup) {
      const mismatch = (
        `File names do not match. Got ${npyGroup.npys[0]?.name ?? `${npyGroup.stem}.npy`} (stem "${npyGroup.stem}") `
        + `and ${jsonGroup.jsons[0]?.name ?? `${jsonGroup.stem}.json`} (stem "${jsonGroup.stem}"). `
        + "Both must share the same stem, e.g. 039c.npy and 039c.json."
      );
      for (const report of reports) {
        if (report.id === `stem:${npyGroup.stem}` || report.id === `stem:${jsonGroup.stem}`) {
          report.fileIssues.unshift(mismatch);
          report.summary = mismatch;
        }
      }
    }
  }

  return reports;
}
