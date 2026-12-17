import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { BuilderTurnContext } from "../src/services/api";
import { TurnContextPanel } from "../src/components/kb/TurnContextPanel";

const turnContext: BuilderTurnContext = {
  checkpoint: 1,
  turn: 3,
  prompt_tokens: 12_000,
  context_length: 128_000,
  cached_tokens: 4_000,
  cache_write_tokens: 0,
  fill: null,
  other_tokens: 0,
  items: [],
  membership: [],
  tasks: [{ id: "t1", title: "Review section 2", status: "open", assignee: "", notes: "" }],
};

describe("TurnContextPanel", () => {
  afterEach(() => {
    cleanup();
  });

  it("loads turn context through an injected fetcher", async () => {
    const fetcher = vi.fn(async () => turnContext);
    render(
      <TurnContextPanel
        path="run_a/Graph.graphml"
        selection={{ checkpoint: 1, turn: 3 }}
        fetcher={fetcher}
      />,
    );

    expect(await screen.findByTestId("builder-turn-context-fill")).toBeInTheDocument();
    expect(screen.getByTestId("builder-turn-task-t1")).toHaveTextContent("Review section 2");
    expect(fetcher).toHaveBeenCalledWith("run_a/Graph.graphml", 1, 3);
  });

  it("shows not recorded and no history when the turn has no recorded request", async () => {
    const fetcher = vi.fn(async () => ({ ...turnContext, request_recorded: false }));
    render(
      <TurnContextPanel
        path="run_a/Graph.graphml"
        selection={{ checkpoint: 1, turn: 3 }}
        fetcher={fetcher}
      />,
    );
    expect(await screen.findByTestId("builder-turn-context-not-recorded")).toHaveTextContent("not recorded");
    expect(screen.queryByTestId("builder-turn-context-history")).not.toBeInTheDocument();
  });

  it("shows the idle message when no turn is selected", () => {
    const fetcher = vi.fn();
    render(<TurnContextPanel path="run_a/Graph.graphml" selection={null} fetcher={fetcher} />);
    expect(screen.getByText("Select a turn in the history.")).toBeInTheDocument();
    expect(fetcher).not.toHaveBeenCalled();
  });

  it("surfaces fetch errors from the injected fetcher", async () => {
    const fetcher = vi.fn(async () => {
      throw new Error("Turn context unavailable");
    });
    render(
      <TurnContextPanel
        path="run_a/Graph.graphml"
        selection={{ checkpoint: 0, turn: 1 }}
        fetcher={fetcher}
      />,
    );
    expect(await screen.findByText("Turn context unavailable")).toBeInTheDocument();
    await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(1));
  });
});
