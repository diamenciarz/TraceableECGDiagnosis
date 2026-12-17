import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import {
  ModelCatalogDescription,
  OpenRouterCatalogLink,
  openRouterModelPageHref,
} from "../src/components/home/ModelCatalogDescription";

const FULL_DESCRIPTION = [
  "Line one with [model docs](https://example.com/models/gpt-6-luna) and more text that continues well past",
  "anyone-line preview limit so the details pane must show the entire catalog string including the ending phrase.",
  "",
  "**Cost note:** pro mode spends far more on reasoning tokens than standard mode.",
  "Inline `reasoning.mode` controls the tradeoff.",
].join("\n");

afterEach(() => {
  cleanup();
});

describe("openRouterModelPageHref", () => {
  it("builds an encoded https://openrouter.ai model page URL", () => {
    expect(openRouterModelPageHref("openai/gpt-4")).toBe("https://openrouter.ai/openai/gpt-4");
  });

  it("strips a :batch variant suffix from the path", () => {
    expect(openRouterModelPageHref("openai/gpt-6-luna-pro:batch")).toBe(
      "https://openrouter.ai/openai/gpt-6-luna-pro",
    );
  });
});

describe("OpenRouterCatalogLink", () => {
  it("shows View on OpenRouter when the catalog provider is OpenRouter", () => {
    render(<OpenRouterCatalogLink modelId="openai/gpt-4" provider="openrouter" />);
    const link = screen.getByRole("link", { name: "View on OpenRouter" });
    expect(link).toHaveAttribute("href", "https://openrouter.ai/openai/gpt-4");
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("shows no link for a local OpenAI-compatible catalog", () => {
    render(<OpenRouterCatalogLink modelId="llama3.2" provider="local" />);
    expect(screen.queryByRole("link", { name: "View on OpenRouter" })).toBeNull();
  });
});

describe("ModelCatalogDescription", () => {
  it("renders the full description with link, bold, and inline code as elements", () => {
    render(<ModelCatalogDescription source={FULL_DESCRIPTION} />);
    const root = screen.getByTestId("llm-model-description");
    expect(root).toHaveTextContent("anyone-line preview limit");
    expect(root).toHaveTextContent("including the ending phrase.");
    expect(root).toHaveTextContent("pro mode spends far more on reasoning tokens");

    const link = screen.getByRole("link", { name: "model docs" });
    expect(link).toHaveAttribute("href", "https://example.com/models/gpt-6-luna");
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");

    expect(screen.getByText("Cost note:").tagName).toBe("STRONG");
    expect(screen.getByText("reasoning.mode").tagName).toBe("CODE");
  });

  it("shows raw HTML in the description as escaped text, not as markup", () => {
    const { container } = render(
      <ModelCatalogDescription source={"Before <img src=x onerror=alert(1)> after"} />,
    );
    expect(container.querySelector("img")).toBeNull();
    const root = within(container).getByTestId("llm-model-description");
    expect(root).toHaveTextContent("Before <img src=x onerror=alert(1)> after");
  });

  it("does not render javascript: URLs as links", () => {
    const { container } = render(
      <ModelCatalogDescription source={"Click [bad](javascript:alert(1)) here."} />,
    );
    expect(within(container).queryByRole("link")).toBeNull();
    expect(screen.getByText("bad")).toBeInTheDocument();
  });

  it("does not render a grammar scheme or a broken percent escape as a link", () => {
    const { container } = render(
      <ModelCatalogDescription source={"[node](node:y) [broken](JaVaScRiPt%3A%E0) [pct](a%E0b)"} />,
    );
    expect(within(container).queryByRole("link")).toBeNull();
    expect(screen.getByText("node")).toBeInTheDocument();
    expect(screen.getByText("broken")).toBeInTheDocument();
    expect(screen.getByText("pct")).toBeInTheDocument();
  });
});
