import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { MappingReview } from "../src/components/mapping/MappingReview";
import {
  MAPPING_CONFLICT_PICK_HINT,
  MAPPING_NEEDS_RERUN,
  MAPPING_UNKNOWN_LABEL,
  nodeSelectionComplete,
  type MappingReviewPayload,
  type MappingReviewPick,
} from "../src/components/mapping/mappingReviewModel";

afterEach(() => {
  cleanup();
});

function payload(overrides: Partial<MappingReviewPayload> = {}): MappingReviewPayload {
  return {
    needs_rerun: false,
    message: "",
    state: "action_required",
    accepted: false,
    stale: false,
    counts: { escalated: 1, decided: 1 },
    escalated: [
      {
        kind: "node",
        section: "escalated",
        node_name: "has_diabetes",
        label: "Diabetes",
        datatype: "bool",
        candidate_set_hash: "csh1:aaa",
        resolution_status: "escalated",
        reason: "clinic versus intake",
        candidates: [
          {
            candidate_id: "cand:true",
            value: true,
            quotes: ["STA325_TOKEN_TRUE"],
            spans: [{ doc_id: "clinic", start: 0, end: 17 }],
            card: {
              id: "cand:true",
              kind: "value",
              node_name: "has_diabetes",
              value: true,
              quotes: ["STA325_TOKEN_TRUE"],
              spans: [{ doc_id: "clinic", start: 0, end: 17 }],
            },
          },
        ],
      },
    ],
    decided: [
      {
        kind: "node",
        section: "decided",
        node_name: "sex",
        label: "Sex",
        datatype: "enum",
        allowed_values: ["female", "male"],
        candidate_set_hash: "csh1:bbb",
        resolution_status: "conflict",
        agent_choice: "female",
        reason: "chart",
        candidates: [],
      },
    ],
    resolved: [],
    documents: [{ document_id: "clinic", document_name: "clinic", text: "STA325_TOKEN_TRUE STA325_FAMILY_TOKEN" }],
    draft: [],
    picks: [],
    can_accept: false,
    ...overrides,
  };
}

describe("MappingReview", () => {
  it("uses typed bool and enum inputs and unlocks Accept after every node is selected", () => {
    const body = payload();
    let picks: MappingReviewPick[] = [];
    const onAccept = vi.fn();
    const view = render(
      <MappingReview
        payload={body}
        picks={picks}
        onPicksChange={(next) => {
          picks = next;
        }}
        onAccept={onAccept}
      />,
    );
    expect(screen.queryByTestId("mapping-review-number")).toBeNull();
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.queryByTestId("mapping-review-notes")).toBeNull();
    expect(screen.queryByTestId("mapping-review-note-include")).toBeNull();
    expect(screen.queryByTestId("mapping-review-note-exclude")).toBeNull();
    expect(screen.getByTestId("mapping-review-accept")).toBeDisabled();
    fireEvent.click(screen.getByTestId("mapping-review-bool-true"));
    view.rerender(
      <MappingReview payload={body} picks={picks} onPicksChange={(next) => { picks = next; }} onAccept={onAccept} />,
    );
    fireEvent.click(screen.getByTestId("mapping-review-enum-female"));
    view.rerender(
      <MappingReview payload={body} picks={picks} onPicksChange={(next) => { picks = next; }} onAccept={onAccept} />,
    );
    expect(nodeSelectionComplete([...body.escalated, ...body.decided], picks)).toBe(true);
    expect(screen.getByTestId("mapping-review-accept")).toBeEnabled();
    fireEvent.click(screen.getByTestId("mapping-review-unknown-has_diabetes"));
    view.rerender(
      <MappingReview payload={body} picks={picks} onPicksChange={(next) => { picks = next; }} onAccept={onAccept} />,
    );
    expect(picks.find((row) => row.node_name === "has_diabetes")?.unknown).toBe(true);
    expect(screen.getByTestId("mapping-review-accept")).toBeEnabled();
    fireEvent.click(screen.getByTestId("mapping-review-accept"));
    expect(onAccept).toHaveBeenCalledTimes(1);
  });

  it("opens a value quote at stored offsets and has no note include control", () => {
    const onQuote = vi.fn();
    let picks: MappingReviewPick[] = [];
    render(
      <MappingReview
        payload={payload()}
        picks={picks}
        onPicksChange={(next) => {
          picks = next;
        }}
        onAccept={() => undefined}
        onQuoteClick={onQuote}
      />,
    );
    expect(screen.queryByTestId("mapping-review-notes")).toBeNull();
    expect(screen.queryByTestId("mapping-review-note-exclude")).toBeNull();
    const escalated = screen.getByTestId("mapping-review-escalated");
    fireEvent.click(escalated.querySelector("[data-testid='patient-evidence-quote-0']") as HTMLElement);
    expect(onQuote).toHaveBeenCalledWith(
      { doc_id: "clinic", start: 0, end: 17 },
      "STA325_TOKEN_TRUE",
    );
    expect(screen.getByTestId("mapping-review-preview")).toBeInTheDocument();
  });

  it("shows mapping needs re-running instead of a blank tab", () => {
    render(
      <MappingReview
        payload={{
          ...payload(),
          needs_rerun: true,
          message: MAPPING_NEEDS_RERUN,
          escalated: [],
          decided: [],
        }}
        picks={[]}
        onPicksChange={() => undefined}
        onAccept={() => undefined}
      />,
    );
    expect(screen.getByTestId("mapping-review-missing")).toHaveTextContent(MAPPING_NEEDS_RERUN);
    expect(screen.queryByTestId("mapping-review-accept")).not.toBeInTheDocument();
  });

  it("shows the previous pick next to a stale resolution", () => {
    render(
      <MappingReview
        payload={payload({
          stale: true,
          picks: [
            {
              kind: "node",
              node_name: "has_diabetes",
              value: false,
              stale: true,
              candidate_set_hash: "csh1:old",
            },
          ],
        })}
        picks={[]}
        onPicksChange={() => undefined}
        onAccept={() => undefined}
      />,
    );
    expect(screen.getByTestId("mapping-review-stale")).toHaveTextContent("false");
  });

  it("uses a number-only input", () => {
    const body = payload({
      escalated: [
        {
          kind: "node",
          section: "escalated",
          node_name: "age_years",
          label: "Age",
          datatype: "number",
          candidate_set_hash: "csh1:num",
          resolution_status: "escalated",
          candidates: [],
        },
      ],
      decided: [],
    });
    let picks: MappingReviewPick[] = [];
    render(
      <MappingReview
        payload={body}
        picks={picks}
        onPicksChange={(next) => {
          picks = next;
        }}
        onAccept={() => undefined}
      />,
    );
    const input = screen.getByTestId("mapping-review-number") as HTMLInputElement;
    expect(input.type).toBe("number");
    fireEvent.change(input, { target: { value: "71" } });
    expect(picks[0]?.value).toBe(71);
    fireEvent.click(screen.getByTestId("mapping-review-unknown-age_years"));
    expect(picks[0]?.unknown).toBe(true);
    expect(MAPPING_UNKNOWN_LABEL.length).toBeGreaterThan(0);
  });

  it("disables Accept and shows conflict hints until each multi-candidate row has a pick", () => {
    const body = payload({
      escalated: [
        {
          kind: "node",
          section: "escalated",
          node_name: "days_since_prior_mi",
          label: "Days Since Prior MI",
          datatype: "number",
          candidate_set_hash: "csh1:days",
          resolution_status: "escalated",
          reason: "two dates",
          candidates: [
            {
              candidate_id: "cand:33",
              value: 33,
              quotes: ["STA348_DAYS"],
              spans: [{ doc_id: "clinic", start: 0, end: 12 }],
              card: {
                id: "cand:33",
                kind: "value",
                node_name: "days_since_prior_mi",
                value: 33,
                quotes: ["STA348_DAYS"],
                spans: [{ doc_id: "clinic", start: 0, end: 12 }],
              },
            },
            {
              candidate_id: "cand:24",
              value: 24,
              quotes: ["STA348_DAYS"],
              spans: [{ doc_id: "clinic", start: 0, end: 12 }],
              card: {
                id: "cand:24",
                kind: "value",
                node_name: "days_since_prior_mi",
                value: 24,
                quotes: ["STA348_DAYS"],
                spans: [{ doc_id: "clinic", start: 0, end: 12 }],
              },
            },
          ],
        },
      ],
      decided: [],
    });
    let picks: MappingReviewPick[] = [];
    const view = render(
      <MappingReview
        payload={body}
        picks={picks}
        onPicksChange={(next) => {
          picks = next;
        }}
        onAccept={() => undefined}
      />,
    );
    expect(screen.getByTestId("mapping-review-accept")).toBeDisabled();
    expect(screen.getByTestId("mapping-review-conflicts-hint")).toHaveTextContent(MAPPING_CONFLICT_PICK_HINT);
    expect(screen.getByTestId("mapping-review-conflict-hint-days_since_prior_mi")).toHaveTextContent(
      MAPPING_CONFLICT_PICK_HINT,
    );
    expect(screen.queryByTestId("mapping-review-unknown-days_since_prior_mi")).toBeNull();
    const node = screen.getByTestId("mapping-review-node");
    fireEvent.click(node.querySelector("[data-testid='patient-evidence-card-select']") as HTMLElement);
    view.rerender(
      <MappingReview payload={body} picks={picks} onPicksChange={(next) => { picks = next; }} onAccept={() => undefined} />,
    );
    expect(nodeSelectionComplete(body.escalated, picks)).toBe(true);
    expect(screen.getByTestId("mapping-review-accept")).toBeEnabled();
    expect(screen.queryByTestId("mapping-review-conflicts-hint")).toBeNull();
  });

  it("keeps a conflict comment and renders no notes section", () => {
    const base = payload();
    const conflict = {
      ...base.escalated[0],
      candidates: [
        ...base.escalated[0].candidates,
        {
          candidate_id: "cand:false",
          value: false,
          quotes: ["no diabetes"],
          spans: [{ doc_id: "clinic", start: 40, end: 51 }],
        },
      ],
    };
    const body = payload({
      escalated: [conflict],
    });
    let picks: MappingReviewPick[] = [];
    render(
      <MappingReview
        payload={body}
        picks={picks}
        onPicksChange={(next) => {
          picks = next;
        }}
        onAccept={() => undefined}
      />,
    );
    expect(screen.queryByTestId("mapping-review-notes")).toBeNull();
    expect(screen.queryByTestId("mapping-review-note-include")).toBeNull();
    expect(screen.queryByTestId("mapping-review-note-exclude")).toBeNull();
    fireEvent.change(screen.getByTestId("mapping-review-comment-has_diabetes"), {
      target: { value: "prefer the clinic note" },
    });
    expect(picks.find((row) => row.node_name === "has_diabetes")?.comment).toBe("prefer the clinic note");
  });

  it("shows the empty state from value nodes only", () => {
    render(
      <MappingReview
        payload={payload({ escalated: [], decided: [], resolved: [] })}
        picks={[]}
        onPicksChange={() => undefined}
        onAccept={() => undefined}
      />,
    );
    expect(screen.getByTestId("mapping-review-empty")).toHaveTextContent("Nothing to review.");
    expect(screen.queryByTestId("mapping-review-notes")).toBeNull();
  });
});
