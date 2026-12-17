import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { AgentDocsTree } from "../src/components/kb/AgentDocsTree";

const v5Tools = [
  {
    id: "lead",
    title: "Lead",
    groups: [
      {
        id: "literature",
        title: "Literature",
        tools: [
          {
            id: "get_section",
            title: "get_section",
            content: "Read one section. source_id like FileName/V2/12.\n\nArguments\n- source_id (string, optional)",
          },
        ],
      },
      {
        id: "context",
        title: "Context",
        tools: [
          {
            id: "offload_context",
            title: "offload_context",
            content: "Drop spent context by index so it no longer fills the window.",
          },
        ],
      },
    ],
  },
  {
    id: "worker",
    title: "Worker",
    groups: [
      {
        id: "findings",
        title: "Findings",
        tools: [
          {
            id: "submit_finding",
            title: "submit_finding",
            content: "Submit one finding. Accepted arguments: claim, quotes, relation, node_id.",
          },
        ],
      },
    ],
  },
];

describe("AgentDocsTree", () => {
  afterEach(() => {
    cleanup();
  });
  it("nests tool descriptions under Tools/<Agent>/<Category>/<Tool>", () => {
    render(
      <AgentDocsTree
        agent={{
          name: "V5",
          readme: "One agent.",
          prompts: [{ id: "main_agent", title: "main agent", filename: "main_agent.txt", content: "Extract." }],
          skills: [{ id: "pipeline", title: "pipeline", filename: "pipeline.md", content: "# Pipeline\nAccount for editions." }],
          tools: v5Tools,
        }}
      />,
    );

    expect(screen.getByTestId("agent-docs-title-user-instructions")).toHaveTextContent("User Instructions");
    expect(screen.getByTestId("builder-user-prompt").getAttribute("placeholder")).toContain("2023 update");
    expect(screen.getByTestId("agent-docs-title-tools")).toHaveTextContent("Tools");
    expect(screen.queryByText("Lead")).not.toBeInTheDocument();
    expect(screen.queryByText("get_section")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("agent-docs-title-tools"));
    expect(screen.getByTestId("agent-docs-title-tool-agent:lead")).toHaveTextContent("Lead");
    expect(screen.getByTestId("agent-docs-title-tool-agent:worker")).toHaveTextContent("Worker");
    expect(screen.queryByText("Literature")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("agent-docs-title-tool-agent:lead"));
    expect(screen.getByTestId("agent-docs-title-tool-group:lead:literature")).toHaveTextContent("Literature");
    expect(screen.getByTestId("agent-docs-title-tool-group:lead:context")).toHaveTextContent("Context");
    expect(screen.queryByText("Read one section.")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("agent-docs-title-tool-group:lead:literature"));
    fireEvent.click(screen.getByTestId("agent-docs-title-tool:lead:get_section"));
    expect(screen.getByText(/Read one section/)).toBeInTheDocument();
    expect(screen.getByText("source_id (string, optional)")).toBeInTheDocument();
  });

  it("shift-clicks Tools to unfold nested agents, groups and Fold all / Unfold all work", () => {
    render(
      <AgentDocsTree
        agent={{
          name: "V5",
          readme: "One agent.",
          prompts: [],
          skills: [],
          tools: v5Tools,
        }}
      />,
    );

    expect(screen.queryByText("Lead")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("agent-docs-toggle-tools"), { shiftKey: true });
    expect(screen.getByTestId("agent-docs-title-tool-agent:lead")).toBeInTheDocument();
    expect(screen.getByTestId("agent-docs-title-tool-group:lead:literature")).toBeInTheDocument();
    expect(screen.getByText("get_section")).toBeInTheDocument();
    expect(screen.getByText(/Read one section/)).toBeInTheDocument();
    expect(screen.getByText("submit_finding")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("agent-docs-fold-all"));
    expect(screen.queryByText("One agent.")).not.toBeInTheDocument();
    expect(screen.queryByText("Lead")).not.toBeInTheDocument();
    expect(screen.queryByTestId("builder-user-prompt")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("agent-docs-unfold-all"));
    expect(screen.getByText("One agent.")).toBeInTheDocument();
    expect(screen.getByText("Lead")).toBeInTheDocument();
    expect(screen.getByText(/Read one section/)).toBeInTheDocument();
    expect(screen.getByTestId("builder-user-prompt")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("agent-docs-toggle-tools"), { shiftKey: true });
    expect(screen.queryByText("Lead")).not.toBeInTheDocument();
    expect(screen.queryByText("Read one section.")).not.toBeInTheDocument();
  });

  it("labels tools that sit behind a skill, and unlocked ones, in Agent Instructions", () => {
    render(
      <AgentDocsTree
        agent={{
          name: "V5",
          readme: "One agent.",
          tools: [
            {
              id: "lead",
              title: "Lead",
              groups: [
                {
                  id: "graph_write",
                  title: "Graph write",
                  tools: [
                    {
                      id: "hidden_alpha",
                      title: "hidden_alpha",
                      content: "A gated write.",
                      skill: "gated_one",
                    },
                    {
                      id: "hidden_beta",
                      title: "hidden_beta",
                      content: "An unlocked gated write.",
                      skill: "gated_one",
                      unlocked: true,
                    },
                  ],
                },
              ],
            },
          ],
        }}
      />,
    );

    fireEvent.click(screen.getByTestId("agent-docs-title-tools"));
    fireEvent.click(screen.getByTestId("agent-docs-title-tool-agent:lead"));
    fireEvent.click(screen.getByTestId("agent-docs-title-tool-group:lead:graph_write"));
    expect(screen.getByTestId("agent-docs-title-tool:lead:hidden_alpha")).toHaveTextContent(
      "hidden_alpha (behind gated_one)",
    );
    expect(screen.getByTestId("agent-docs-title-tool:lead:hidden_beta")).toHaveTextContent(
      "hidden_beta (unlocked via gated_one)",
    );
  });
});
