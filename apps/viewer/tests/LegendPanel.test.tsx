import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { LegendPanel } from "../src/components/LegendPanel";

describe("LegendPanel", () => {
  it("lists current node types including Qualifier", () => {
    render(<LegendPanel />);

    const legend = screen.getByTestId("graph-legend");
    expect(legend).toHaveTextContent("Rule");
    expect(legend).toHaveTextContent("ECG");
    expect(legend).toHaveTextContent("Patient");
    expect(legend).toHaveTextContent("Diagnosis");
    expect(legend).toHaveTextContent("Qualifier");
    expect(legend).not.toHaveTextContent("Concept");
  });
});
