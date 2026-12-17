export type HumanTaskFill = {
  recordingId: string;
  graph: string;
  slotRange: string;
  operatorGoal?: string;
};

export const HUMAN_PROMPT_PENDING_NOTE =
  "Recording, graph, and slot values are filled when you Start the run.";

/** Mirror ``fill_human_task`` in ``src/reasoning/turn_loop.py``. */
export function fillHumanTask(template: string, fill: HumanTaskFill): string {
  const operatorGoal = String(fill.operatorGoal ?? "").trim();
  let text = String(template ?? "");
  text = text.replaceAll("{{recording_id}}", fill.recordingId);
  text = text.replaceAll("{{graph}}", fill.graph);
  text = text.replaceAll("{{slot_range}}", fill.slotRange);
  if (operatorGoal) {
    text = text.replaceAll("{{#operator_goal}}", "").replaceAll("{{/operator_goal}}", "");
    text = text.replaceAll("{{operator_goal}}", operatorGoal);
  } else {
    const lines: string[] = [];
    let skip = false;
    for (const line of text.split("\n")) {
      if (line.trim() === "{{#operator_goal}}") {
        skip = true;
        continue;
      }
      if (line.trim() === "{{/operator_goal}}") {
        skip = false;
        continue;
      }
      if (!skip) {
        lines.push(line);
      }
    }
    text = lines.join("\n");
  }
  return text.trim();
}

export function humanPromptReady(signalId: string | null | undefined, graphPath: string | null | undefined): boolean {
  return Boolean(String(signalId ?? "").trim() && String(graphPath ?? "").trim());
}

export function humanTaskDefaults(
  signalId: string | null | undefined,
  graphPath: string | null | undefined,
  slotRange: string,
): HumanTaskFill {
  const recordingId = String(signalId ?? "").trim() || "recording";
  const graph = String(graphPath ?? "").trim() || "graph";
  const slot = slotRange.trim() || "all";
  return { recordingId, graph, slotRange: slot };
}
