import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DelineationStrategyBox } from "../src/components/signal/DelineationStrategyBox";

afterEach(() => {
  cleanup();
});

describe("DelineationStrategyBox", () => {
  it("starts comparison when a compare strategy is selected and clears with X", () => {
    const onCompareChange = vi.fn();
    const onClear = vi.fn();
    const { rerender } = render(
      <DelineationStrategyBox
        strategies={["IndependentDelineators", "SharedRPeaks"]}
        primary="IndependentDelineators"
        onPrimaryChange={() => undefined}
        compare=""
        onCompareChange={onCompareChange}
        onClear={onClear}
        onSwap={() => undefined}
      />,
    );

    expect(screen.getByRole("heading", { name: "Delineation Strategy" })).toBeInTheDocument();
    expect(screen.getByText("Main")).toBeInTheDocument();
    expect(screen.getByText("Compare to")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Swap delineation strategies" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Turn off delineation comparison" })).not.toBeInTheDocument();
    const compare = screen.getByLabelText("Compare delineation strategy") as HTMLSelectElement;
    expect(Array.from(compare.options).map((option) => option.value)).toEqual(["", "SharedRPeaks"]);

    fireEvent.change(screen.getByLabelText("Compare delineation strategy"), {
      target: { value: "SharedRPeaks" },
    });
    expect(onCompareChange).toHaveBeenCalledWith("SharedRPeaks");

    rerender(
      <DelineationStrategyBox
        strategies={["IndependentDelineators", "SharedRPeaks"]}
        primary="IndependentDelineators"
        onPrimaryChange={() => undefined}
        compare="SharedRPeaks"
        onCompareChange={onCompareChange}
        onClear={onClear}
        onSwap={() => undefined}
      />,
    );

    expect(screen.getByLabelText("Compare delineation strategy")).toHaveValue("SharedRPeaks");
    expect(screen.getByRole("button", { name: "Swap delineation strategies" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Turn off delineation comparison" }));
    expect(onClear).toHaveBeenCalled();
  });

  it("treats an empty compare option as clear", () => {
    const onCompareChange = vi.fn();
    const onClear = vi.fn();
    render(
      <DelineationStrategyBox
        strategies={["IndependentDelineators", "SharedRPeaks"]}
        primary="IndependentDelineators"
        onPrimaryChange={() => undefined}
        compare="SharedRPeaks"
        onCompareChange={onCompareChange}
        onClear={onClear}
        onSwap={() => undefined}
      />,
    );

    fireEvent.change(screen.getByLabelText("Compare delineation strategy"), {
      target: { value: "" },
    });
    expect(onClear).toHaveBeenCalled();
    expect(onCompareChange).not.toHaveBeenCalled();
  });

  it("omits the main strategy from the compare dropdown", () => {
    const onCompareChange = vi.fn();
    render(
      <DelineationStrategyBox
        strategies={["NeurokitDwt", "NeurokitProminence", "GroundTruthLudb"]}
        primary="NeurokitProminence"
        onPrimaryChange={() => undefined}
        compare=""
        onCompareChange={onCompareChange}
        onClear={() => undefined}
        onSwap={() => undefined}
      />,
    );
    const compare = screen.getByLabelText("Compare delineation strategy") as HTMLSelectElement;
    expect(Array.from(compare.options).map((option) => option.value)).toEqual([
      "",
      "NeurokitDwt",
      "GroundTruthLudb",
    ]);
  });
});
