import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { RecalcPointerCursor } from "../src/components/RecalcPointerCursor";

describe("RecalcPointerCursor", () => {
  afterEach(() => {
    cleanup();
    document.documentElement.classList.remove("is-window-recalc");
  });

  it("follows the pointer while the cut window is recalculating", () => {
    const { rerender } = render(<RecalcPointerCursor active={false} />);

    expect(screen.queryByTestId("window-recalc-cursor")).not.toBeInTheDocument();
    expect(document.documentElement).not.toHaveClass("is-window-recalc");

    rerender(<RecalcPointerCursor active />);

    const cursor = screen.getByTestId("window-recalc-cursor");
    expect(cursor).toBeInTheDocument();
    expect(document.documentElement).toHaveClass("is-window-recalc");

    fireEvent(
      window,
      new MouseEvent("pointermove", { clientX: 120, clientY: 80, bubbles: true }),
    );
    expect(cursor).toHaveStyle({ transform: "translate(134px, 94px)" });

    rerender(<RecalcPointerCursor active={false} />);
    expect(screen.queryByTestId("window-recalc-cursor")).not.toBeInTheDocument();
    expect(document.documentElement).not.toHaveClass("is-window-recalc");
  });
});
