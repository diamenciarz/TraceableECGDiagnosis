import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  SubagentsPanel,
  groupWorkersByTurn,
  workerStatusClass,
} from "../src/components/kb/SubagentsPanel";
import { SectionLinkContext } from "../src/context/SectionLinkContext";
import { compareWorkerIds } from "../src/utils/workerSort";
import type { BuilderWorker } from "../src/services/api";

function worker(partial: Partial<BuilderWorker> & Pick<BuilderWorker, "id" | "status">): BuilderWorker {
  return {
    turn: 0,
    checkpoint_index: 0,
    queue_position: null,
    tool_calls: [],
    prompt_tokens: 0,
    completion_tokens: 0,
    usd: null,
    ...partial,
  };
}

describe("groupWorkersByTurn", () => {
  it("groups workers by checkpoint and turn", () => {
    const groups = groupWorkersByTurn([
      worker({ id: "worker-1", status: "finished", turn: 2 }),
      worker({ id: "worker-2", status: "running", turn: 2 }),
      worker({ id: "worker-3", status: "queued", turn: 4, checkpoint_index: 1, queue_position: 1 }),
    ]);
    expect(groups.map((group) => [group.checkpoint_index, group.turn, group.workers.map((row) => row.id)])).toEqual([
      [0, 2, ["worker-1", "worker-2"]],
      [1, 4, ["worker-3"]],
    ]);
    expect(groups.map((group) => group.cache_hits)).toEqual([[], []]);
  });

  it("shows cache hits on a turn without adding a worker row", () => {
    const groups = groupWorkersByTurn(
      [worker({ id: "worker-1", status: "finished", turn: 1 })],
      [{ section_id: "Book/V1/1", question: "What does this section state?", checkpoint_index: 0, turn: 1 }],
    );
    expect(groups).toHaveLength(1);
    expect(groups[0]?.workers.map((row) => row.id)).toEqual(["worker-1"]);
    expect(groups[0]?.cache_hits).toEqual([
      { section_id: "Book/V1/1", question: "What does this section state?", checkpoint_index: 0, turn: 1 },
    ]);
  });

  it("creates a turn group for cache hits with no workers", () => {
    const groups = groupWorkersByTurn(
      [],
      [{ section_id: "Book/V1/2", question: "What exception is stated?", checkpoint_index: 0, turn: 3 }],
    );
    expect(groups).toHaveLength(1);
    expect(groups[0]?.turn).toBe(3);
    expect(groups[0]?.workers).toEqual([]);
    expect(groups[0]?.cache_hits[0]?.section_id).toBe("Book/V1/2");
  });

  it("sorts workers numerically within a turn", () => {
    const groups = groupWorkersByTurn([
      worker({ id: "worker-10", status: "finished", turn: 1 }),
      worker({ id: "worker-2", status: "finished", turn: 1 }),
      worker({ id: "worker-001", status: "finished", turn: 1 }),
    ]);
    expect(groups[0]?.workers.map((row) => row.id)).toEqual(["worker-001", "worker-2", "worker-10"]);
    expect(compareWorkerIds("worker-2", "worker-10")).toBeLessThan(0);
  });
});

describe("workerStatusClass", () => {
  it("matches status colours to is-* classes", () => {
    expect(workerStatusClass("finished")).toBe("is-finished");
    expect(workerStatusClass("running")).toBe("is-running");
    expect(workerStatusClass("queued")).toBe("is-queued");
    expect(workerStatusClass("failed")).toBe("is-failed");
    expect(workerStatusClass("stopped")).toBe("is-stopped");
  });
});

describe("SubagentsPanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("shows queue count, groups by turn, and live versus finished tool history", () => {
    render(
      <SubagentsPanel
        subagents={{
          queue_count: 2,
          workers: [
            worker({
              id: "worker-1",
              status: "finished",
              turn: 1,
              section_id: "Book/V1/1",
              usd: 0.04,
              tool_calls: [
                { tool: "submit_finding", status: "done", result_summary: "Accepted worker-001/f1." },
              ],
            }),
            worker({
              id: "worker-2",
              status: "running",
              turn: 1,
              tool_calls: [{ tool: "finalize", status: "running", arguments: { digest: "One finding." } }],
            }),
            worker({
              id: "worker-3",
              status: "queued",
              turn: 2,
              queue_position: 1,
            }),
            worker({
              id: "worker-4",
              status: "failed",
              turn: 2,
              error: "finalize was not called",
            }),
            worker({
              id: "worker-5",
              status: "stopped",
              turn: 2,
            }),
          ],
        }}
      />,
    );
    expect(screen.getByTestId("builder-subagents-queue")).toHaveTextContent("2 workers waiting in the queue");
    const turns = screen.getAllByTestId("builder-subagent-turn");
    expect(turns).toHaveLength(2);
    expect(turns[0]).toHaveAttribute("data-turn", "1");
    expect(turns[1]).toHaveAttribute("data-turn", "2");

    const finished = screen.getByTestId("builder-subagents").querySelector('[data-worker-id="worker-1"]');
    expect(finished).toHaveClass("is-finished");
    expect(within(finished as HTMLElement).getByText("finished")).toHaveClass("is-finished");
    expect(within(finished as HTMLElement).getByTestId("builder-subagent-tool")).toHaveAttribute("data-status", "done");
    expect(within(finished as HTMLElement).getByTestId("builder-subagent-tool")).toHaveTextContent("submit_finding");

    const running = screen.getByTestId("builder-subagents").querySelector('[data-worker-id="worker-2"]') as HTMLElement;
    expect(running).toHaveClass("is-running");
    expect(within(running).getByTestId("builder-subagent-tool")).toHaveAttribute("data-status", "running");
    expect(within(running).getByTestId("builder-subagent-tool")).toHaveTextContent("Calling finalize");

    const queued = screen.getByTestId("builder-subagents").querySelector('[data-worker-id="worker-3"]') as HTMLElement;
    expect(queued).toHaveClass("is-queued");
    expect(within(queued).getByText("queued")).toHaveClass("is-queued");
    expect(within(queued).getByText("queue 1")).toBeInTheDocument();

    expect(screen.getByTestId("builder-subagents").querySelector('[data-worker-id="worker-4"]')).toHaveClass("is-failed");
    expect(screen.getByTestId("builder-subagents").querySelector('[data-worker-id="worker-5"]')).toHaveClass("is-stopped");
  });

  it("shows per-turn token and cost totals next to worker rows", () => {
    render(
      <SubagentsPanel
        subagents={{
          queue_count: 0,
          workers: [
            worker({
              id: "worker-1",
              status: "finished",
              turn: 1,
              prompt_tokens: 4_000,
              completion_tokens: 200,
              usd: 0.03,
            }),
          ],
        }}
        costKnown
        costPoints={[
          { checkpoint_index: 0, turn: 1, prompt_tokens: 90_000, completion_tokens: 1_000, usd: 0.12 },
          { checkpoint_index: 0, turn: 1, prompt_tokens: 4_000, completion_tokens: 200, usd: 0.03, role: "worker" },
        ]}
      />,
    );
    const turnCost = screen.getByTestId("builder-subagent-turn-cost");
    expect(turnCost).toHaveTextContent("94,000 in");
    expect(turnCost).toHaveTextContent("1,200 out");
    expect(turnCost).toHaveTextContent("$0.1500");
  });

  it("marks cache hits in a turn without a new worker row", () => {
    render(
      <SubagentsPanel
        subagents={{
          queue_count: 0,
          workers: [
            worker({
              id: "worker-1",
              status: "finished",
              turn: 1,
              section_id: "Book/V1/1",
            }),
          ],
          cache_hits: [
            {
              section_id: "Book/V1/1",
              question: "What criterion does this section state?",
              checkpoint_index: 0,
              turn: 1,
            },
          ],
        }}
      />,
    );
    expect(screen.getByTestId("builder-subagent-cache-hit")).toHaveTextContent("cached");
    expect(screen.getByTestId("builder-subagent-cache-hit")).toHaveAttribute("data-section-id", "Book/V1/1");
    expect(screen.getAllByTestId("builder-subagent-worker")).toHaveLength(1);
  });

  it("shows worker inputs when recorded and the fallback when missing", () => {
    render(
      <SubagentsPanel
        subagents={{
          queue_count: 0,
          workers: [
            worker({
              id: "worker-1",
              status: "finished",
              turn: 1,
              inputs: {
                section_id: "Book/V1/1",
                section_title: "Criteria",
                visit_kind: "first_visit",
                revisit_reason: "",
                questions: [
                  {
                    question: "What diagnostic knowledge does this section contain?",
                    context: "",
                    node_ids: [],
                  },
                ],
              },
            }),
            worker({
              id: "worker-legacy",
              status: "finished",
              turn: 1,
            }),
          ],
        }}
      />,
    );
    const workers = screen.getAllByTestId("builder-subagent-worker");
    fireEvent.click(within(workers[0]).getByRole("button"));
    fireEvent.click(within(workers[0]).getByTestId("builder-subagent-inputs").querySelector("button") as HTMLElement);
    const bodies = within(workers[0]).getAllByTestId("builder-subagent-inputs-body");
    expect(bodies[0]).toHaveTextContent("first_visit");
    expect(bodies[0]).toHaveTextContent("Criteria");
    fireEvent.click(within(workers[1]).getByRole("button"));
    fireEvent.click(within(workers[1]).getByTestId("builder-subagent-inputs").querySelector("button") as HTMLElement);
    expect(within(workers[1]).getByTestId("builder-subagent-inputs-body")).toHaveTextContent("inputs not recorded");
  });

  it("shows cache hit inputs in a fold", () => {
    render(
      <SubagentsPanel
        subagents={{
          queue_count: 0,
          workers: [],
          cache_hits: [
            {
              section_id: "Book/V1/1",
              question: "What criterion does this section state?",
              checkpoint_index: 0,
              turn: 2,
              inputs: {
                section_id: "Book/V1/1",
                section_title: "Criteria",
                visit_kind: "continue",
                revisit_reason: "",
                questions: [
                  {
                    question: "What criterion does this section state?",
                    context: "",
                    node_ids: [],
                  },
                ],
              },
            },
          ],
        }}
      />,
    );
    const hit = screen.getByTestId("builder-subagent-cache-hit");
    fireEvent.click(within(hit).getByRole("button"));
    expect(screen.getByTestId("builder-subagent-cache-hit-inputs-body")).toHaveTextContent("continue");
  });

  it("shift-clicks a turn to unfold workers and Fold all / Unfold all work", () => {
    render(
      <SubagentsPanel
        subagents={{
          queue_count: 0,
          workers: [
            worker({
              id: "worker-1",
              status: "finished",
              turn: 1,
              tool_calls: [{ tool: "submit_finding", status: "done", result_summary: "ok" }],
            }),
            worker({
              id: "worker-2",
              status: "finished",
              turn: 2,
              tool_calls: [{ tool: "finalize", status: "done", result_summary: "done" }],
            }),
          ],
        }}
      />,
    );
    fireEvent.click(screen.getByTestId("builder-subagents-fold-all"));
    expect(screen.queryByTestId("builder-subagent-worker")).not.toBeInTheDocument();
    const turn = screen.getAllByTestId("builder-subagent-turn")[0];
    fireEvent.click(within(turn).getByRole("button"), { shiftKey: true });
    expect(screen.getByTestId("builder-subagents").querySelector('[data-worker-id="worker-1"]')).toBeInTheDocument();
    expect(screen.getByTestId("builder-subagent-tool-body")).toHaveTextContent("ok");
    fireEvent.click(screen.getByTestId("builder-subagents-unfold-all"));
    expect(screen.getByTestId("builder-subagents").querySelector('[data-worker-id="worker-2"]')).toBeInTheDocument();
    expect(screen.getAllByTestId("builder-subagent-tool-body").some((node) => node.textContent?.includes("done"))).toBe(true);
  });

  it("opens the source viewer from section_id links in worker and cache-hit dropdowns", () => {
    const onOpen = vi.fn();
    render(
      <SectionLinkContext.Provider value={onOpen}>
        <SubagentsPanel
          subagents={{
            queue_count: 0,
            workers: [
              worker({
                id: "worker-1",
                status: "finished",
                turn: 1,
                section_id: "Book/V1/1",
                inputs: {
                  section_id: "Book/V1/1",
                  section_title: "Criteria",
                  visit_kind: "first_visit",
                  revisit_reason: "",
                  questions: [],
                },
              }),
            ],
            cache_hits: [{
              section_id: "Notes/V1/0",
              question: "cached",
              checkpoint_index: 0,
              turn: 1,
            }],
          }}
        />
      </SectionLinkContext.Provider>,
    );
    fireEvent.click(screen.getByTestId("builder-section-id-link-Book/V1/1"));
    expect(onOpen).toHaveBeenCalledWith("Book/V1/1");
    fireEvent.click(screen.getByTestId("builder-section-id-link-Notes/V1/0"));
    expect(onOpen).toHaveBeenCalledWith("Notes/V1/0");
    const workerRow = screen.getByTestId("builder-subagents").querySelector('[data-worker-id="worker-1"]') as HTMLElement;
    fireEvent.click(within(workerRow).getByRole("button"));
    fireEvent.click(within(workerRow).getByTestId("builder-subagent-inputs").querySelector("button") as HTMLElement);
    const bodyLinks = within(workerRow).getAllByTestId("builder-section-id-link-Book/V1/1");
    fireEvent.click(bodyLinks[bodyLinks.length - 1]!);
    expect(onOpen).toHaveBeenLastCalledWith("Book/V1/1");
  });
});
