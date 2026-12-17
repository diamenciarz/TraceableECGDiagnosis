import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { SearchCombobox } from "../src/components/kit/SearchCombobox";
import { useEscapeToClose } from "../src/hooks/useEscapeToClose";
import { COMBOBOX_PAGE_STEP, searchComboboxOptionId } from "../src/hooks/useSearchCombobox";

afterEach(() => {
  cleanup();
});

function Harness({
  count = 5,
  mode = "jump" as const,
  onActivate = vi.fn(),
}: {
  count?: number;
  mode?: "jump" | "filter";
  onActivate?: (index: number) => void;
}) {
  const [value, setValue] = useState("");
  const options = Array.from({ length: count }, (_, index) => ({
    id: `opt-${index + 1}`,
    content: `Option ${index + 1}`,
    testId: `option-${index + 1}`,
    onActivate: () => onActivate(index),
  }));
  return (
    <SearchCombobox
      value={value}
      onChange={setValue}
      inputLabel="Test search"
      inputTestId="combobox-input"
      mode={mode}
      resultsDisplay="popup"
      options={options}
      listLabel="Test results"
      listTestId="combobox-list"
      listId="test-list"
      toolbar={
        <button type="button" data-testid="filter-chip">
          Filter
        </button>
      }
      toolbarLabel="Test filters"
      autoOpenOnFocus={false}
    />
  );
}

describe("useSearchCombobox", () => {
  it("moves aria-activedescendant to option 2 on Down Down", () => {
    render(<Harness />);
    const input = screen.getByTestId("combobox-input");
    input.focus();
    fireEvent.keyDown(input, { key: "ArrowDown" });
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(input).toHaveAttribute("aria-activedescendant", searchComboboxOptionId("test-list", 1));
    expect(screen.getByTestId("option-2")).toHaveAttribute("id", searchComboboxOptionId("test-list", 1));
  });

  it(`pages by ${COMBOBOX_PAGE_STEP} from option 1 to option 11`, () => {
    render(<Harness count={25} />);
    const input = screen.getByTestId("combobox-input");
    input.focus();
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(input).toHaveAttribute("aria-activedescendant", searchComboboxOptionId("test-list", 0));
    fireEvent.keyDown(input, { key: "PageDown" });
    expect(input).toHaveAttribute("aria-activedescendant", searchComboboxOptionId("test-list", 10));
    expect(screen.getByTestId("option-11")).toHaveAttribute("id", searchComboboxOptionId("test-list", 10));
  });

  it("moves Up from option 1 to none", () => {
    render(<Harness />);
    const input = screen.getByTestId("combobox-input");
    input.focus();
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(input).toHaveAttribute("aria-activedescendant", searchComboboxOptionId("test-list", 0));
    fireEvent.keyDown(input, { key: "ArrowUp" });
    expect(input).not.toHaveAttribute("aria-activedescendant");
  });

  it("activates the active option on Enter", () => {
    const onActivate = vi.fn();
    render(<Harness onActivate={onActivate} />);
    const input = screen.getByTestId("combobox-input");
    input.focus();
    fireEvent.keyDown(input, { key: "ArrowDown" });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onActivate).toHaveBeenCalledWith(0);
  });

  it("keeps the popup open when a filter chip inside the container is clicked", () => {
    render(<Harness />);
    const input = screen.getByTestId("combobox-input");
    input.focus();
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(screen.getByTestId("combobox-list")).toBeInTheDocument();
    fireEvent.pointerDown(screen.getByTestId("filter-chip"));
    fireEvent.click(screen.getByTestId("filter-chip"));
    expect(screen.getByTestId("combobox-list")).toBeInTheDocument();
  });

  it("closes when focus moves outside the container", () => {
    render(
      <>
        <Harness />
        <button type="button">Outside</button>
      </>,
    );
    const input = screen.getByTestId("combobox-input");
    input.focus();
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(screen.getByTestId("combobox-list")).toBeInTheDocument();
    fireEvent.focusOut(input.closest(".search-combobox") as HTMLElement, {
      relatedTarget: screen.getByRole("button", { name: "Outside" }),
    });
    expect(screen.queryByTestId("combobox-list")).not.toBeInTheDocument();
  });

  it("closes and blurs on one Esc without closing an enclosing window", () => {
    const onWindowClose = vi.fn();
    function WindowHost() {
      const [open, setOpen] = useState(true);
      useEscapeToClose(open, () => {
        onWindowClose();
        setOpen(false);
      });
      if (!open) {
        return null;
      }
      return (
        <div data-testid="enclosing-window">
          <Harness />
        </div>
      );
    }
    render(<WindowHost />);
    const input = screen.getByTestId("combobox-input");
    input.focus();
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(screen.getByTestId("combobox-list")).toBeInTheDocument();
    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByTestId("combobox-list")).not.toBeInTheDocument();
    expect(input).not.toHaveFocus();
    expect(screen.getByTestId("enclosing-window")).toBeInTheDocument();
    expect(onWindowClose).not.toHaveBeenCalled();
  });
});
