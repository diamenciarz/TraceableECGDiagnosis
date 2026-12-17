import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ToolHistoryFold } from "../src/components/ToolHistoryFold";

describe("ToolHistoryFold", () => {
  afterEach(() => {
    cleanup();
  });

  it("uses shared kb-builder-event chrome and toggles the body", () => {
    render(
      <ToolHistoryFold
        testId="fold-row"
        header={(
          <>
            <span className="kb-builder-chip">tool</span>
            <span>Called get_section</span>
          </>
        )}
        preview={<span className="agent-history-preview">preview</span>}
        bodyTestId="fold-body"
      >
        <p>Expanded details</p>
      </ToolHistoryFold>,
    );
    const row = screen.getByTestId("fold-row");
    expect(row).toHaveClass("kb-builder-event");
    expect(screen.getByRole("button", { name: /Called get_section/ })).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByTestId("fold-body")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Called get_section/ }));
    expect(screen.getByRole("button", { name: /Called get_section/ })).toHaveAttribute("aria-expanded", "true");
    const body = screen.getByTestId("fold-body");
    expect(body).toHaveClass("tool-history-value");
    expect(body).toHaveTextContent("Expanded details");
  });

  it("supports controlled open state", () => {
    const onToggle = vi.fn();
    render(
      <ToolHistoryFold open={true} onToggle={onToggle} header={<span>Row</span>} bodyTestId="controlled-body">
        <p>Visible</p>
      </ToolHistoryFold>,
    );
    expect(screen.getByTestId("controlled-body")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Row" }));
    expect(onToggle).toHaveBeenCalledWith(false);
    fireEvent.click(screen.getByRole("button", { name: "Row" }), { shiftKey: true });
    expect(onToggle).toHaveBeenCalledWith(true);
  });
});
