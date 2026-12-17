import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { DatasetMetadataPane } from "../src/components/evaluation/DatasetMetadataPane";

afterEach(() => {
  cleanup();
});

describe("DatasetMetadataPane", () => {
  it("shows known values and unknown for blank fields, with no edit control", () => {
    render(
      <DatasetMetadataPane
        dataset="tiny"
        recordId="r1"
        metadata={{
          age: { known: false },
          sex: { known: true, value: "M" },
          occluded_artery: { known: false },
        }}
        contextText="admission note"
      />,
    );
    expect(screen.getByTestId("dataset-metadata-dataset")).toHaveTextContent("tiny");
    expect(screen.getByTestId("dataset-metadata-record")).toHaveTextContent("r1");
    expect(screen.getByTestId("dataset-metadata-field-sex")).toHaveTextContent("M");
    expect(screen.getByTestId("dataset-metadata-unknown-age")).toHaveTextContent("unknown");
    expect(screen.getByTestId("dataset-metadata-unknown-occluded_artery")).toHaveTextContent("unknown");
    expect(screen.getByTestId("dataset-metadata-context")).toHaveTextContent("admission note");
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
    expect(screen.getByTestId("dataset-metadata-pane").querySelector("input, textarea, select, [contenteditable]")).toBeNull();
  });
});
