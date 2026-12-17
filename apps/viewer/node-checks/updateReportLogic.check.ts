import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  classifyRefusal, mayPost, overlayState, paidCallLabel, reportSource, retryEligible,
  updateButtonEnabled, clearField, recordSaveError, recordUnparsed, updateBlocked,
  applySaveOutcome, saveOutcomeOf, saveStateOf, commitInput,
  SERVER_TEXTS, NO_RUN_REPORT_TEXT, LABEL_PAID, LABEL_PAID_NO_LIMIT, isOutOfDate,
} from "../src/utils/updateReportLogic.ts";

const base = { draftCount: 2, saveState: "idle" as const, mappingSettled: true, posting: false };

test("button enabled only when idle, settled, not posting, with drafts", () => {
  assert.equal(updateButtonEnabled(base), true);
  assert.equal(updateButtonEnabled({ ...base, draftCount: 0 }), false);
  assert.equal(updateButtonEnabled({ ...base, mappingSettled: false }), false);
  assert.equal(updateButtonEnabled({ ...base, posting: true }), false);
});

test("button disabled while a save is pending", () => {
  assert.equal(updateButtonEnabled({ ...base, saveState: "pending" }), false);
});

test("button disabled after a failed save", () => {
  assert.equal(updateButtonEnabled({ ...base, saveState: "failed" }), false);
});

test("no POST is sent after a 409 without a new press", () => {
  const refusal = classifyRefusal(409, SERVER_TEXTS.changedRetry);
  assert.equal(mayPost({ ...base, pressed: false, lastRefusal: refusal }), false);
  assert.equal(mayPost({ ...base, pressed: true, lastRefusal: refusal }), true);
  assert.equal(mayPost({ ...base, pressed: false, lastRefusal: null }), false);
  assert.equal(mayPost({ ...base, pressed: true, saveState: "failed", lastRefusal: null }), false);
});

test("retry is offered only for busy, changed and link-unchecked", () => {
  assert.equal(classifyRefusal(409, "busy, retry (held by x)").retry, true);
  assert.equal(classifyRefusal(409, SERVER_TEXTS.changedRetry).retry, true);
  assert.equal(classifyRefusal(409, SERVER_TEXTS.runLinkUnchecked).retry, true);
  for (const text of [
    SERVER_TEXTS.inputsChanged, SERVER_TEXTS.draftsChanged, SERVER_TEXTS.costLimit, SERVER_TEXTS.updateInProgress,
    SERVER_TEXTS.sessionClosed, SERVER_TEXTS.mappingUnsettled, SERVER_TEXTS.mathInFlight, SERVER_TEXTS.runIsRunning,
    SERVER_TEXTS.reportNotSubmitted, SERVER_TEXTS.exportInputsStale, SERVER_TEXTS.noAgent, SERVER_TEXTS.caseChanged,
  ]) {
    assert.equal(classifyRefusal(409, text).retry, false, text);
  }
  assert.equal(classifyRefusal(422, [{ field: "age", error: "bad" }]).retry, false);
  assert.equal(retryEligible("other"), false);
});

test("both 422 shapes are read", () => {
  assert.deepEqual(classifyRefusal(422, [{ field: "age", error: "x" }]).fieldErrors, [{ field: "age", error: "x" }]);
  assert.deepEqual(
    classifyRefusal(422, [{ loc: ["body", "values"], msg: "bad", type: "t" }]).fieldErrors,
    [{ field: "values", error: "bad" }],
  );
});

test("overlay is off when current is false and the server reason is shown", () => {
  const off = overlayState({ current: false, corrections_available: true, corrections_unavailable_reason: "Math changed" });
  assert.equal(off.overlayOn, false);
  assert.equal(off.reason, "Math changed");
  assert.equal(overlayState({ current: true, corrections_available: true }).overlayOn, true);
  assert.equal(isOutOfDate({ current: false }), true);
  assert.equal(isOutOfDate({ current: true }), false);
});

test("report is read from the run when a link exists, never from the log", () => {
  assert.deepEqual(reportSource("run-1"), { kind: "run", path: "run-1" });
});

test("no run link shows no report, also after run_deleted", () => {
  for (const id of [null, undefined, "", "  "]) {
    const source = reportSource(id);
    assert.equal(source.kind, "none");
    assert.equal(source.kind === "none" && source.text, NO_RUN_REPORT_TEXT);
  }
});

test("paid-call label", () => {
  assert.equal(paidCallLabel(true, 2), LABEL_PAID);
  assert.equal(paidCallLabel(true, null), LABEL_PAID_NO_LIMIT);
  assert.notEqual(paidCallLabel(false, null), LABEL_PAID);
});

const blockedInput = (blocks: Record<string, string>) =>
  ({ ...base, saveState: updateBlocked(blocks) ? ("failed" as const) : ("idle" as const) });

test("bad age then a good sex save stays blocked; fixing age unblocks", () => {
  let blocks = recordSaveError({}, "age", "must be a number");
  assert.equal(updateButtonEnabled(blockedInput(blocks)), false);
  blocks = applySaveOutcome(blocks, "sex", { kind: "ok" });
  assert.equal(updateBlocked(blocks), true);
  assert.equal(updateButtonEnabled(blockedInput(blocks)), false);
  assert.equal(blocks.age, "must be a number");
  blocks = applySaveOutcome(blocks, "age", { kind: "ok" });
  assert.equal(updateBlocked(blocks), false);
  assert.equal(updateButtonEnabled(blockedInput(blocks)), true);
});

test("bad age then clearing age unblocks", () => {
  const blocks = clearField(recordSaveError({}, "age", "bad"), "age");
  assert.equal(updateBlocked(blocks), false);
});

test("unparsed text blocks and reports an error for that field", () => {
  const blocks = recordUnparsed({}, "age", "abc");
  assert.equal(updateBlocked(blocks), true);
  assert.equal(blocks.age, "not a number");
  assert.equal(updateBlocked(applySaveOutcome(blocks, "sex", { kind: "ok" })), true);
  assert.equal(updateBlocked(recordUnparsed(blocks, "age", "")), false);
});

test("the hook routes update and retry through mayPost and counts with draftCount", () => {
  const src = readFileSync(new URL("../src/hooks/usePatientDrafts.tsx", import.meta.url), "utf8");
  const bar = readFileSync(new URL("../src/components/report/UpdateReportBar.tsx", import.meta.url), "utf8");
  assert.match(src, /const post = useCallback\(async \(\) => \{[\s\S]*?mayPost\([^)]*pressed: true[\s\S]*?postUpdateReport\(/);
  assert.match(src, /const update = useCallback\(\(\) => post\(\)/);
  assert.match(src, /const retry = useCallback\(\(\) => post\(\)/);
  assert.match(src, /draftCount\(/);
  assert.match(bar, /drafts\.retry\(\)/);
  assert.doesNotMatch(bar, /draft_count/);
  assert.doesNotMatch(src, /setFailed|\[failed,/);
});

const srcRoot = fileURLToPath(new URL("../src", import.meta.url));
function walk(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "node_modules") continue;
    const full = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walk(full));
    else if (/\.tsx?$/.test(entry.name)) out.push(full);
  }
  return out;
}
const hookPath = join(srcRoot, "hooks", "usePatientDrafts.tsx");
const apiPath = join(srcRoot, "services", "api.ts");
const read = (p: string) => readFileSync(p, "utf8");

test("postUpdateReport has one call site in all of src, inside post() of the hook", () => {
  const calls: string[] = [];
  const importers: string[] = [];
  for (const file of walk(srcRoot)) {
    const text = read(file);
    if (file !== apiPath && /\bpostUpdateReport\b[^\n]*\bfrom\b|import[^;]*\bpostUpdateReport\b/.test(text)) importers.push(file);
    if (file === apiPath) continue;
    for (const _m of text.matchAll(/\bpostUpdateReport\s*\(/g)) calls.push(file);
  }
  assert.deepEqual(calls, [hookPath]);
  assert.deepEqual(importers, [hookPath]);
  const hook = read(hookPath);
  assert.match(hook, /const post = useCallback\(async \(\) => \{[\s\S]*?mayPost\([^)]*pressed: true[\s\S]*?postUpdateReport\([\s\S]*?\}, \[caseSessionId/);
  assert.match(hook, /if \(!mayPost\(/);
});

test("success clears only the saved field", () => {
  const next = applySaveOutcome({ age: "bad", sex: "bad" }, "age", { kind: "ok" });
  assert.deepEqual(next, { sex: "bad" });
});

test("a 422 records every row and falls back to the saved field", () => {
  const rows = [{ field: "age", error: "a" }, { field: "sex", error: "s" }, { field: "", error: "e" }];
  assert.deepEqual(applySaveOutcome({}, "w", { kind: "validation", rows, text: "t" }), { age: "a", sex: "s", w: "e" });
  assert.deepEqual(applySaveOutcome({ x: "k" }, "age", { kind: "validation", rows: [], text: "text" }), { x: "k", age: "text" });
});

test("a non-422 refusal is recorded on that field", () => {
  assert.deepEqual(applySaveOutcome({ x: "k" }, "age", { kind: "refusal", text: "closed" }), { x: "k", age: "closed" });
});

test("saveOutcomeOf maps a 422 to validation and every other refusal to refusal, and it is recorded", () => {
  const v = classifyRefusal(422, [{ field: "age", error: "bad" }]);
  const o = saveOutcomeOf(v);
  assert.equal(o.kind, "validation");
  assert.deepEqual(applySaveOutcome({}, "w", o), { age: "bad" });
  for (const status of [409, 403, 404, 423, 429, 500, 503]) {
    const r = classifyRefusal(status, "nope");
    assert.notEqual(r.kind, "validation");
    const out = saveOutcomeOf(r);
    assert.deepEqual(out, { kind: "refusal", text: r.text });
    assert.deepEqual(applySaveOutcome({}, "age", out), { age: r.text });
  }
});

test("saveStateOf", () => {
  assert.equal(saveStateOf(0, { a: "x" }), "failed");
  assert.equal(saveStateOf(1, { a: "x" }), "pending");
  assert.equal(saveStateOf(2, {}), "pending");
  assert.equal(saveStateOf(0, {}), "idle");
});

test("commitInput: empty clears and sends null, unparsed blocks and sends nothing, valid sends", () => {
  const empty = commitInput({ age: "bad", sex: "bad" }, "age", "", null);
  assert.deepEqual(empty, { blocks: { sex: "bad" }, send: null });
  const unparsed = commitInput({}, "age", "abc", null);
  assert.deepEqual(unparsed, { blocks: { age: "not a number" }, send: undefined });
  assert.deepEqual(commitInput({ age: "bad" }, "age", "5", 5), { blocks: { age: "bad" }, send: 5 });
  assert.deepEqual(commitInput({}, "f", "no", false).send, false);
});

test("the hook routes every save outcome through applySaveOutcome and saveStateOf", () => {
  const hook = read(hookPath);
  const save = hook.slice(hook.indexOf("const saveValue"), hook.indexOf("const total ="));
  const tryPart = save.slice(save.indexOf("try {"), save.indexOf("} catch"));
  const catchPart = save.slice(save.indexOf("} catch"), save.indexOf("} finally"));
  assert.match(tryPart, /applySaveOutcome\(current, fieldId, \{ kind: "ok" \}\)/);
  const recorder = catchPart.match(/^[ \t]*setFieldErrors\(.*$/gm) ?? [];
  assert.equal(recorder.length, 1);
  assert.match(recorder[0], /^\s*setFieldErrors\(\(current\) => applySaveOutcome\(current, fieldId, saveOutcomeOf\(result\)\)\);\s*$/);
  assert.doesNotMatch(recorder[0], /\bif\b|\?|&&|\|\|/);
  assert.equal((catchPart.match(/applySaveOutcome\(/g) ?? []).length, 1);
  assert.match(catchPart, /setRefusal\(result\)/);
  assert.match(hook, /const saveState: SaveState = saveStateOf\(pending, fieldErrors\)/);
  assert.doesNotMatch(hook, /recordSaveError|recordUnparsed|updateBlocked/);
});

test("MissingPatientInfo commits through commitInput and the hook's clear and unparsed methods", () => {
  const comp = read(join(srcRoot, "components", "report", "MissingPatientInfo.tsx"));
  assert.match(comp, /commitInput\(drafts\.fieldErrors, field\.id, text, parsed\)/);
  assert.match(comp, /send === undefined\) \{\s*drafts\.reportUnparsed\(field\.id, text\);/);
  assert.match(comp, /send === null\) drafts\.clearField\(field\.id\);/);
  assert.match(comp, /drafts\.saveValue\(field\.id, send\)/);
  assert.match(read(hookPath), /commitInput\(current, fieldId, text, null\)\.blocks/);
});
