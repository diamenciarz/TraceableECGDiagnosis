import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { FoldAllButtons } from "../src/components/FoldAllButtons";
import { FloatingWindow } from "../src/components/FloatingWindow";
import { MissingPatientInfo } from "../src/components/report/MissingPatientInfo";
import { ICON_ONLY_NAMES, Icon, type IconName } from "../src/components/kit/Icon";
import type { MissingInfoEntry } from "../src/types";

vi.mock("../src/services/api", () => ({
  fetchPatientAssignmentCache: vi.fn(async () => ({ assignments: [] })),
  savePatientAssignmentCache: vi.fn(),
  evaluateSignal: vi.fn(),
  startReasoningRun: vi.fn(),
  runLiveSession: vi.fn(),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

const sampleEntries: MissingInfoEntry[] = [
  {
    fields: [{
      id: "age",
      subject_key: "age",
      label: "Age",
      datatype: "number",
      unit: "years",
      description: "Age in years",
    }],
  },
];

describe("Icon", () => {
  it("renders a visible label for non-icon-only names", () => {
    render(<Icon name="run" label="Start extraction" />);
    expect(screen.getByText("Start extraction")).toBeInTheDocument();
  });

  it("hides the visible label for icon-only names by default", () => {
    render(<Icon name="close" label="Close" />);
    expect(screen.queryByText("Close")).not.toBeInTheDocument();
  });

  it.each([...ICON_ONLY_NAMES])("keeps icon-only names in the icon-only set (%s)", (name) => {
    render(
      <button type="button" aria-label={name} title={name}>
        <Icon name={name as IconName} label={name} />
      </button>,
    );
    expect(screen.getByRole("button", { name })).toBeInTheDocument();
  });
});

describe("FoldAllButtons icons", () => {
  it("renders different icons for Fold all and Unfold all", () => {
    render(
      <FoldAllButtons
        onFoldAll={() => undefined}
        onUnfoldAll={() => undefined}
        foldTestId="fold-all"
        unfoldTestId="unfold-all"
      />,
    );
    const foldSvg = screen.getByTestId("fold-all").querySelector("svg");
    const unfoldSvg = screen.getByTestId("unfold-all").querySelector("svg");
    expect(foldSvg).toBeTruthy();
    expect(unfoldSvg).toBeTruthy();
    expect(foldSvg?.innerHTML).not.toEqual(unfoldSvg?.innerHTML);
  });
});

describe("FloatingWindow icon controls", () => {
  it("renders distinct Minimize and Close icons with accessible window chrome labels", () => {
    render(
      <FloatingWindow
        open
        title="Demo"
        topInset={0}
        maximizedLeftInset={0}
        maximizedRightInset={0}
        onClose={() => undefined}
      >
        Body
      </FloatingWindow>,
    );

    const minimizeBtn = screen.getByRole("button", { name: "Minimize" });
    const closeBtn = screen.getByRole("button", { name: "Close" });
    const minimizeSvg = minimizeBtn.querySelector("svg");
    const closeSvg = closeBtn.querySelector("svg");
    expect(minimizeSvg).toBeTruthy();
    expect(closeSvg).toBeTruthy();
    expect(minimizeSvg?.innerHTML).not.toEqual(closeSvg?.innerHTML);
    expect(minimizeBtn).toHaveAttribute("aria-label", "Minimize");
    expect(closeBtn).toHaveAttribute("aria-label", "Close");
    expect(screen.getByRole("button", { name: "Maximize" })).toBeInTheDocument();
  });
});

describe("text-only ambiguous actions", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("keeps Apply and re-run as plain text", () => {
    render(
      <MissingPatientInfo
        entries={sampleEntries}
        graphPath="g.graphml"
        patientId="ward"
        signalId="uploaded:ward/ecg1"
      />,
    );
    expect(screen.getByRole("button", { name: "Apply and re-run" })).toHaveTextContent("Apply and re-run");
  });
});
