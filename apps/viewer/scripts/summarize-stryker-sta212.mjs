#!/usr/bin/env node
/** Summarize Stryker JSON for STA-212 (per file and exported function). */
import fs from "node:fs";
import path from "node:path";

const reportPath = process.argv[2];
if (!reportPath) {
  console.error("Usage: node scripts/summarize-stryker-sta212.mjs <stryker.json>");
  process.exit(1);
}

const report = JSON.parse(fs.readFileSync(reportPath, "utf8"));
const files = report.files ?? {};

const byFile = {};
const byFunction = {};

for (const [fileName, fileReport] of Object.entries(files)) {
  const base = path.basename(fileName);
  if (!byFile[base]) {
    byFile[base] = { Killed: 0, Survived: 0, Timeout: 0, NoCoverage: 0, CompileError: 0, Ignored: 0 };
  }
  for (const mutant of fileReport.mutants ?? []) {
    const status = mutant.status;
    if (byFile[base][status] !== undefined) {
      byFile[base][status] += 1;
    }
    const loc = mutant.location ?? {};
    const fnKey = `${base}:${loc.start?.line ?? "?"}-${loc.end?.line ?? "?"}`;
    if (!byFunction[fnKey]) {
      byFunction[fnKey] = { Killed: 0, Survived: 0, Timeout: 0, NoCoverage: 0 };
    }
    if (byFunction[fnKey][status] !== undefined) {
      byFunction[fnKey][status] += 1;
    }
  }
}

console.log(JSON.stringify({ byFile, survivorsAndNoCoverage: summarizeRemaining(files) }, null, 2));

function summarizeRemaining(allFiles) {
  const rows = [];
  for (const [fileName, fileReport] of Object.entries(allFiles)) {
    const base = path.basename(fileName);
    for (const mutant of fileReport.mutants ?? []) {
      if (mutant.status === "Survived" || mutant.status === "NoCoverage") {
        rows.push({
          file: base,
          status: mutant.status,
          line: mutant.location?.start?.line,
          replacement: mutant.mutatorName,
          id: mutant.id,
        });
      }
    }
  }
  rows.sort((a, b) => (a.file === b.file ? (a.line ?? 0) - (b.line ?? 0) : a.file.localeCompare(b.file)));
  return rows;
}
