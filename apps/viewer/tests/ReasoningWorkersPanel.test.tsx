import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AgentHistory, type AgentHistoryItem } from "../src/components/AgentHistory";
import {
  ReasoningLeadWorkerExtras,
  ReasoningWorkersPanel,
} from "../src/components/reasoning/ReasoningWorkersPanel";
import { FIXTURE_WORKER_INDEX } from "./reasoningWorkers.test";

describe("ReasoningWorkersPanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders one lane per worker from a fixture index", () => {
    render(<ReasoningWorkersPanel index={FIXTURE_WORKER_INDEX} />);
    const lanes = screen.getAllByTestId("reasoning-worker-lane");
    expect(lanes).toHaveLength(2);
    expect(screen.getByTestId("reasoning-worker-waves")).toHaveTextContent("Wave 0: RBBB");
    expect(screen.getByTestId("reasoning-worker-waves")).toHaveTextContent("Wave 1: Long_QT");
  });

  it("shows question, answer, and wait edges on a lane", () => {
    render(<ReasoningWorkersPanel index={FIXTURE_WORKER_INDEX} highlightWorkerId="Long_QT" />);
    const lane = screen.getAllByTestId("reasoning-worker-lane")[1];
    expect(within(lane).getByTestId("reasoning-worker-question")).toHaveTextContent("Is RBBB present?");
    expect(within(lane).getByTestId("reasoning-worker-answer")).toHaveTextContent("RBBB is absent");
    expect(within(lane).getByTestId("reasoning-worker-wait-edges")).toHaveTextContent("waits on RBBB");
  });

  it("does not render when the index has no workers and no start error", () => {
    render(<ReasoningWorkersPanel index={{ workers: [] }} />);
    expect(screen.queryByTestId("reasoning-workers-panel")).not.toBeInTheDocument();
  });

  it("shows a start-error notice when workers never started", () => {
    render(<ReasoningWorkersPanel index={{
      workers: [],
      start_error: "RuntimeError: worker fan-out failed",
    }} />);
    expect(screen.getByTestId("reasoning-workers-panel")).toBeInTheDocument();
    expect(screen.getByTestId("reasoning-workers-start-error")).toHaveTextContent(
      "Workers did not start: RuntimeError: worker fan-out failed; the lead ran alone",
    );
    expect(screen.queryByTestId("reasoning-worker-lane")).not.toBeInTheDocument();
  });
});

describe("ReasoningLeadWorkerExtras", () => {
  afterEach(() => {
    cleanup();
  });

  it("shows wave markers under worker_status and a decide jump link", () => {
    const onJump = vi.fn();
    render(
      <>
        <ReasoningLeadWorkerExtras
          toolTitle="Called worker_status"
          toolBody={{}}
          workerIndex={FIXTURE_WORKER_INDEX}
        />
        <ReasoningLeadWorkerExtras
          toolTitle="Called decide"
          toolBody={{ diagnosis: "Long_QT", status: "present" }}
          workerIndex={FIXTURE_WORKER_INDEX}
          onJumpToWorker={onJump}
        />
      </>,
    );
    expect(screen.getByTestId("reasoning-lead-wave-markers")).toHaveTextContent("Wave 0 started: RBBB");
    fireEvent.click(screen.getByRole("button", { name: /Jump to worker lane Long_QT/i }));
    expect(onJump).toHaveBeenCalledWith("Long_QT");
  });

  it("jumps to a V7 derived tree worker id from a decide body", () => {
    const onJump = vi.fn();
    render(
      <ReasoningLeadWorkerExtras
        toolTitle="Called decide"
        toolBody={{ diagnosis: "Long_QT", status: "present" }}
        workerIndex={{
          workers: [{ id: "tree:Long_QT", diagnosis: "Long_QT", wave: 0, state: "finished" }],
        }}
        onJumpToWorker={onJump}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /Jump to worker lane Long_QT/i }));
    expect(onJump).toHaveBeenCalledWith("tree:Long_QT");
  });
});

describe("AgentHistory decide link integration", () => {
  afterEach(() => {
    cleanup();
  });

  it("renders without worker extras when no workers are present", () => {
    const items: AgentHistoryItem[] = [{
      id: "tool-1",
      kind: "tool",
      title: "Called decide",
      body: { diagnosis: "Long_QT", status: "present" },
    }];
    render(<AgentHistory items={items} />);
    expect(screen.queryByTestId("reasoning-lead-worker-link")).not.toBeInTheDocument();
  });
});
