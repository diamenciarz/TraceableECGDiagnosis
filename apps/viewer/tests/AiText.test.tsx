import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { AiText } from "../src/components/kit/AiText";

afterEach(() => {
  cleanup();
});

describe("AiText", () => {
  it("renders border and label when marked", () => {
    render(<AiText marked>Model prose</AiText>);
    const root = screen.getByTestId("ai-text");
    expect(root).toHaveClass("ai-text");
    expect(screen.getByText("AI")).toBeInTheDocument();
    expect(root).toHaveTextContent("Model prose");
  });

  it("renders plain content when not marked", () => {
    render(<AiText marked={false}>Plain</AiText>);
    expect(screen.queryByTestId("ai-text")).not.toBeInTheDocument();
    expect(screen.getByText("Plain")).toBeInTheDocument();
  });
});
