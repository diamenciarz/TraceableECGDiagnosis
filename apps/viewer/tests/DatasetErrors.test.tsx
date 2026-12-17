import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { DatasetErrors } from "../src/components/evaluation/DatasetErrors";
import type { DatasetImportResult } from "../src/types";

afterEach(() => {
  cleanup();
});

const FAILED: DatasetImportResult = {
  ok: false,
  status: 400,
  errors: [
    {
      path: "records/99/label.json#ground_truth.events[2].sample",
      message: "6000 ≥ n_samples 5000",
    },
    { path: "records.csv", message: "duplicate record_id '99'" },
  ],
  warnings: [{ path: "records.csv", message: "record 99 column age is blank" }],
};

describe("DatasetErrors", () => {
  it("renders every error and warning with its path and message", () => {
    render(<DatasetErrors result={FAILED} />);
    const list = screen.getByTestId("evaluation-dataset-errors");
    expect(list).toHaveTextContent("records/99/label.json#ground_truth.events[2].sample");
    expect(list).toHaveTextContent("6000 ≥ n_samples 5000");
    expect(list).toHaveTextContent("records.csv");
    expect(list).toHaveTextContent("duplicate record_id '99'");
    expect(list).toHaveTextContent("record 99 column age is blank");
    expect(screen.getByTestId("evaluation-dataset-error-0")).toHaveAttribute("data-kind", "error");
    expect(screen.getByTestId("evaluation-dataset-warning-0")).toHaveAttribute("data-kind", "warning");
  });

  it("renders nothing when the last upload has no problems", () => {
    render(
      <DatasetErrors
        result={{ ok: true, status: 201, errors: [], warnings: [], dataset: {
          name: "tiny",
          title: "Tiny",
          records: 1,
          patients: 1,
          columns: [],
          status: "ok",
          problems: [],
        } }}
      />,
    );
    expect(screen.queryByTestId("evaluation-dataset-errors")).not.toBeInTheDocument();
  });
});
