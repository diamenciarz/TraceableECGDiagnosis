import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { CompareRuleBoards, type CompareRuleBoard } from "../src/components/kb/CompareRuleBoards";

const nested: CompareRuleBoard[] = [{
  diagnosis_a: "STEMI",
  diagnosis_b: "STEMI",
  diagnosis_a_name: "STEMI",
  diagnosis_b_name: "STEMI",
  rows: [{
    rule_a: {
      id: "st",
      name: "ST rule",
      type: "Rule",
      formula: "",
      text: "",
      children: [{
        id: "child",
        name: "child",
        type: "ECG",
        formula: "inner",
        text: "",
        children: [{
          id: "leaf",
          name: "leaf",
          type: "ECG",
          formula: "leaf formula",
          text: "",
          children: [],
        }],
      }],
    },
    rule_b: null,
  }],
}];

describe("CompareRuleBoards", () => {
  afterEach(() => {
    cleanup();
  });

  it("shift-clicks a rule to fold descendants and Fold all / Unfold all work", () => {
    render(<CompareRuleBoards boards={nested} />);
    fireEvent.click(screen.getByTestId("builder-compare-rule-diagnosis-toggle-0"));
    expect(screen.getByText(/leaf formula/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Collapse ST rule (st)" }), { shiftKey: true });
    expect(screen.queryByText("child")).not.toBeInTheDocument();
    expect(screen.queryByText(/leaf formula/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Expand ST rule (st)" }), { shiftKey: true });
    expect(screen.getByText(/leaf formula/)).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("builder-compare-rules-fold-all"));
    expect(screen.queryByText("child")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("builder-compare-rules-unfold-all"));
    expect(screen.getByText(/leaf formula/)).toBeInTheDocument();
  });
});
