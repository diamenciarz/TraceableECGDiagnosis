import { useEffect } from "react";

import type { BuilderAgent, BuilderToolAgent, BuilderToolGroup } from "../../services/api";
import { sameFoldSet, useFoldState } from "../../hooks/useFoldState";
import { FoldAllButtons } from "../FoldAllButtons";
import { FoldTriangle } from "../FoldTriangle";
import { MarkdownView } from "../MarkdownView";
import { OperatorNoteField, USER_PROMPT_EXAMPLES } from "./OperatorNoteField";

const USER_INSTRUCTIONS_ID = "user-instructions";
const DEFAULT_OPEN = ["readme", USER_INSTRUCTIONS_ID] as const;

type AgentDocsTreeProps = {
  agent: BuilderAgent | undefined;
  userPrompt?: string;
  onUserPromptChange?: (value: string) => void;
};

function toolAgents(agent: BuilderAgent): BuilderToolAgent[] {
  return agent.tools ?? [];
}

function agentKey(item: BuilderToolAgent): string {
  return `tool-agent:${item.id}`;
}

function groupKey(agentId: string, group: BuilderToolGroup): string {
  return `tool-group:${agentId}:${group.id}`;
}

function toolKey(agentId: string, toolId: string): string {
  return `tool:${agentId}:${toolId}`;
}

function toolTitle(file: { title: string; skill?: string; unlocked?: boolean }): string {
  if (!file.skill) {
    return file.title;
  }
  if (file.unlocked) {
    return `${file.title} (unlocked via ${file.skill})`;
  }
  return `${file.title} (behind ${file.skill})`;
}

function docsFoldIds(agent: BuilderAgent): string[] {
  const ids = ["readme", USER_INSTRUCTIONS_ID, "prompts", "skills", "tools"];
  for (const file of agent.prompts ?? []) {
    ids.push(`prompt:${file.id}`);
  }
  for (const file of agent.skills ?? []) {
    ids.push(`skill:${file.id}`);
  }
  for (const role of toolAgents(agent)) {
    ids.push(agentKey(role));
    for (const group of role.groups) {
      ids.push(groupKey(role.id, group));
      for (const file of group.tools) {
        ids.push(toolKey(role.id, file.id));
      }
    }
  }
  return ids;
}

function docsDescendants(agent: BuilderAgent, id: string): string[] {
  if (id === "prompts") {
    return (agent.prompts ?? []).map((file) => `prompt:${file.id}`);
  }
  if (id === "skills") {
    return (agent.skills ?? []).map((file) => `skill:${file.id}`);
  }
  if (id === "tools") {
    const ids: string[] = [];
    for (const role of toolAgents(agent)) {
      ids.push(agentKey(role));
      for (const group of role.groups) {
        ids.push(groupKey(role.id, group));
        for (const file of group.tools) {
          ids.push(toolKey(role.id, file.id));
        }
      }
    }
    return ids;
  }
  if (id.startsWith("tool-agent:")) {
    const roleId = id.slice("tool-agent:".length);
    const role = toolAgents(agent).find((item) => item.id === roleId);
    const ids: string[] = [];
    for (const group of role?.groups ?? []) {
      ids.push(groupKey(roleId, group));
      for (const file of group.tools) {
        ids.push(toolKey(roleId, file.id));
      }
    }
    return ids;
  }
  if (id.startsWith("tool-group:")) {
    const rest = id.slice("tool-group:".length);
    const split = rest.indexOf(":");
    const roleId = split >= 0 ? rest.slice(0, split) : rest;
    const groupId = split >= 0 ? rest.slice(split + 1) : "";
    const role = toolAgents(agent).find((item) => item.id === roleId);
    const group = role?.groups.find((item) => item.id === groupId);
    return (group?.tools ?? []).map((file) => toolKey(roleId, file.id));
  }
  return [];
}

function FolderRow({
  id,
  title,
  headingLevel,
  open,
  onToggle,
}: {
  id: string;
  title: string;
  headingLevel: 1 | 2 | 3;
  open: boolean;
  onToggle: (shiftKey: boolean) => void;
}) {
  return (
    <div className="book-tree-header-row">
      <button
        type="button"
        className="book-tree-toggle"
        data-testid={`agent-docs-toggle-${id}`}
        title="Shift+click to fold or unfold all nested children"
        aria-expanded={open}
        aria-label={open ? `Collapse ${title}` : `Expand ${title}`}
        onClick={(event) => {
          event.stopPropagation();
          onToggle(event.shiftKey);
        }}
      >
        <FoldTriangle expanded={open} />
      </button>
      <button
        type="button"
        className={`book-section-title heading-level-${headingLevel}`}
        data-testid={`agent-docs-title-${id}`}
        onClick={(event) => onToggle(event.shiftKey)}
      >
        <span className="book-section-title-main">{title}</span>
      </button>
    </div>
  );
}

function DocsDivider({
  label,
  tone,
  testId,
}: {
  label: string;
  tone: "user" | "agent";
  testId: string;
}) {
  return (
    <div
      className={`kb-agent-docs-divider is-${tone}`}
      role="separator"
      data-testid={testId}
    >
      <span className="kb-agent-docs-divider-line" aria-hidden="true" />
      <span className="kb-agent-docs-divider-label">{label}</span>
      <span className="kb-agent-docs-divider-line" aria-hidden="true" />
    </div>
  );
}

export function AgentDocsTree({
  agent,
  userPrompt = "",
  onUserPromptChange,
}: AgentDocsTreeProps) {
  const { isOpen, toggle, foldAll, unfoldAll, setOpenIds } = useFoldState(() => DEFAULT_OPEN);

  useEffect(() => {
    setOpenIds((current) => {
      const next = new Set(DEFAULT_OPEN);
      return sameFoldSet(current, next) ? current : next;
    });
  }, [agent?.name, setOpenIds]);

  if (!agent) {
    return <p className="kb-builder-progress-note">Select an agent version to read its docs.</p>;
  }

  const prompts = agent.prompts ?? [];
  const skills = agent.skills ?? [];
  const roles = toolAgents(agent);

  const toggleFolder = (id: string, shiftKey: boolean) => {
    toggle(id, {
      recursive: shiftKey,
      descendants: docsDescendants(agent, id),
    });
  };

  return (
    <div className="kb-builder-docs-tree" data-testid="builder-agent-readme">
      <FoldAllButtons
        onFoldAll={foldAll}
        onUnfoldAll={() => unfoldAll(docsFoldIds(agent))}
        foldTestId="agent-docs-fold-all"
        unfoldTestId="agent-docs-unfold-all"
      />
      {agent.preview ? (
        <p className="kb-builder-progress-note" data-testid="agent-docs-preview-note">
          Preview of what Start would send.
        </p>
      ) : null}
      <DocsDivider
        label="Not Shown to Agent (User Info)"
        tone="user"
        testId="agent-docs-divider-user"
      />
      <div className={`book-tree-node ${isOpen("readme") ? "active" : ""}`}>
        <FolderRow
          id="readme"
          title="README"
          headingLevel={1}
          open={isOpen("readme")}
          onToggle={(shiftKey) => toggleFolder("readme", shiftKey)}
        />
        {isOpen("readme") ? (
          <div className="book-tree-content">
            {agent.readme ? (
              <MarkdownView source={agent.readme} />
            ) : (
              <p className="kb-builder-progress-note">No README.md for this version.</p>
            )}
          </div>
        ) : null}
      </div>

      <DocsDivider
        label="Shown to Agent"
        tone="agent"
        testId="agent-docs-divider-agent"
      />

      <OperatorNoteField
        title="User Instructions"
        value={userPrompt}
        onChange={(value) => onUserPromptChange?.(value)}
        placeholder={USER_PROMPT_EXAMPLES}
        titleTestId="agent-docs-title-user-instructions"
        toggleTestId="agent-docs-toggle-user-instructions"
        fieldTestId="builder-user-prompt"
        open={isOpen(USER_INSTRUCTIONS_ID)}
        onToggle={(shiftKey) => toggleFolder(USER_INSTRUCTIONS_ID, shiftKey)}
      />

      <div className={`book-tree-node ${isOpen("prompts") ? "active" : ""}`}>
        <FolderRow
          id="prompts"
          title="Prompts"
          headingLevel={1}
          open={isOpen("prompts")}
          onToggle={(shiftKey) => toggleFolder("prompts", shiftKey)}
        />
        {isOpen("prompts") ? (
          <div className="book-tree-children">
            {prompts.length === 0 ? (
              <p className="kb-builder-progress-note">No prompt files.</p>
            ) : (
              prompts.map((file) => {
                const key = `prompt:${file.id}`;
                return (
                  <div key={key} className={`book-tree-node depth-1 ${isOpen(key) ? "active" : ""}`}>
                    <FolderRow
                      id={key}
                      title={file.title}
                      headingLevel={3}
                      open={isOpen(key)}
                      onToggle={(shiftKey) => toggleFolder(key, shiftKey)}
                    />
                    {isOpen(key) ? (
                      <div className="book-tree-content">
                        <MarkdownView source={file.content} />
                      </div>
                    ) : null}
                  </div>
                );
              })
            )}
          </div>
        ) : null}
      </div>

      <div className={`book-tree-node ${isOpen("skills") ? "active" : ""}`}>
        <FolderRow
          id="skills"
          title="Skills"
          headingLevel={1}
          open={isOpen("skills")}
          onToggle={(shiftKey) => toggleFolder("skills", shiftKey)}
        />
        {isOpen("skills") ? (
          <div className="book-tree-children">
            {skills.length === 0 ? (
              <p className="kb-builder-progress-note">No skill files.</p>
            ) : (
              skills.map((file) => {
                const key = `skill:${file.id}`;
                return (
                  <div key={key} className={`book-tree-node depth-1 ${isOpen(key) ? "active" : ""}`}>
                    <FolderRow
                      id={key}
                      title={file.title}
                      headingLevel={3}
                      open={isOpen(key)}
                      onToggle={(shiftKey) => toggleFolder(key, shiftKey)}
                    />
                    {isOpen(key) ? (
                      <div className="book-tree-content">
                        <MarkdownView source={file.content} />
                      </div>
                    ) : null}
                  </div>
                );
              })
            )}
          </div>
        ) : null}
      </div>

      <div className={`book-tree-node ${isOpen("tools") ? "active" : ""}`}>
        <FolderRow
          id="tools"
          title="Tools"
          headingLevel={1}
          open={isOpen("tools")}
          onToggle={(shiftKey) => toggleFolder("tools", shiftKey)}
        />
        {isOpen("tools") ? (
          <div className="book-tree-children">
            {roles.length === 0 ? (
              <p className="kb-builder-progress-note">No tools.</p>
            ) : (
              roles.map((role) => {
                const roleId = agentKey(role);
                return (
                  <div key={roleId} className={`book-tree-node depth-1 ${isOpen(roleId) ? "active" : ""}`}>
                    <FolderRow
                      id={roleId}
                      title={role.title}
                      headingLevel={2}
                      open={isOpen(roleId)}
                      onToggle={(shiftKey) => toggleFolder(roleId, shiftKey)}
                    />
                    {isOpen(roleId) ? (
                      <div className="book-tree-children">
                        {role.groups.map((group) => {
                          const groupId = groupKey(role.id, group);
                          return (
                            <div key={groupId} className={`book-tree-node depth-2 ${isOpen(groupId) ? "active" : ""}`}>
                              <FolderRow
                                id={groupId}
                                title={group.title}
                                headingLevel={3}
                                open={isOpen(groupId)}
                                onToggle={(shiftKey) => toggleFolder(groupId, shiftKey)}
                              />
                              {isOpen(groupId) ? (
                                <div className="book-tree-children">
                                  {group.tools.map((file) => {
                                    const key = toolKey(role.id, file.id);
                                    return (
                                      <div key={key} className={`book-tree-node depth-3 ${isOpen(key) ? "active" : ""}`}>
                                        <FolderRow
                                          id={key}
                                          title={toolTitle(file)}
                                          headingLevel={3}
                                          open={isOpen(key)}
                                          onToggle={(shiftKey) => toggleFolder(key, shiftKey)}
                                        />
                                        {isOpen(key) ? (
                                          <div className="book-tree-content">
                                            <MarkdownView source={file.content} />
                                          </div>
                                        ) : null}
                                      </div>
                                    );
                                  })}
                                </div>
                              ) : null}
                            </div>
                          );
                        })}
                      </div>
                    ) : null}
                  </div>
                );
              })
            )}
          </div>
        ) : null}
      </div>
    </div>
  );
}
