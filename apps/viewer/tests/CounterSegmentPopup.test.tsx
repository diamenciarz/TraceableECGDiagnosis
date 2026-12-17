import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { CounterSegmentPopup } from "../src/components/CounterSegmentPopup";

describe("CounterSegmentPopup", () => {
  afterEach(() => {
    cleanup();
  });

  it("lists counted nodes and reports a click", () => {
    const onNodeClick = vi.fn();
    render(
      <CounterSegmentPopup
        side="left"
        x={120}
        y={40}
        nodes={[
          { id: "rule_a", label: "Rule A", color: "#096abe" },
          { id: "rule_c", label: "Rule C", color: "#096abe" },
        ]}
        onNodeClick={onNodeClick}
      />,
    );

    expect(screen.getByTestId("counter-segment-popup")).toHaveAttribute("data-side", "left");
    fireEvent.click(screen.getByTestId("counter-popup-node-rule_c"));
    expect(onNodeClick).toHaveBeenCalledWith("rule_c");
  });
});
