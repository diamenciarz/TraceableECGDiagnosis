import { Fragment, type ReactNode } from "react";

import { parseBlocks, parseInline, type Inline } from "../../utils/markdownTokens";

/** Reasoning prose keeps text, strong and em. Every other token stays literal. */
export function renderReasoningInline(text: string, keyBase: string): ReactNode {
  const nodes = parseInline(text);
  if (nodes.length === 1 && nodes[0]?.kind === "text") {
    return nodes[0].text;
  }
  return nodes.map((node, index) => renderReasoningNode(node, `${keyBase}-${index}`));
}

function renderReasoningNode(node: Inline, key: string): ReactNode {
  if (node.kind === "text") {
    return <Fragment key={key}>{node.text}</Fragment>;
  }
  if (node.kind === "strong") {
    return <strong key={key}>{node.children.map((child, index) => renderReasoningNode(child, `${key}-s${index}`))}</strong>;
  }
  if (node.kind === "em") {
    return <em key={key}>{node.children.map((child, index) => renderReasoningNode(child, `${key}-e${index}`))}</em>;
  }
  return <Fragment key={key}>{node.raw}</Fragment>;
}

export function renderProse(
  text: string,
  keyBase: string,
  renderInline: (chunk: string, key: string) => ReactNode,
): ReactNode {
  const blocks = parseBlocks(text);
  const nodes: ReactNode[] = [];
  blocks.forEach((block, index) => {
    const key = `${keyBase}-${index}`;
    if (block.kind === "heading") {
      nodes.push(<h4 key={key}>{renderInline(block.span.raw, key)}</h4>);
      return;
    }
    if (block.kind === "rule") {
      nodes.push(<hr key={key} />);
      return;
    }
    if (block.kind === "fence") {
      nodes.push(
        <pre key={key}>
          <code className={block.lang ? `language-${block.lang}` : undefined}>
            {block.lines.map((line) => line.text).join("\n")}
          </code>
        </pre>,
      );
      return;
    }
    if (block.kind === "list") {
      const ListTag = block.ordered ? "ol" : "ul";
      nodes.push(
        <ListTag key={key} className="reasoning-report-list">
          {block.items.map((item, itemIndex) => (
            <li key={`${key}-li-${itemIndex}`}>
              {renderInline(item.raw, `${key}-li-${itemIndex}`)}
            </li>
          ))}
        </ListTag>,
      );
      return;
    }
    if (block.kind === "table") {
      nodes.push(
        <table key={key} className="reasoning-report-table">
          <thead>
            <tr>
              {block.header.map((cell, cellIndex) => (
                <th key={cellIndex}>{renderInline(cell.raw, `${key}-th-${cellIndex}`)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {block.rows.map((row, rowIndex) => (
              <tr key={rowIndex}>
                {row.map((cell, cellIndex) => (
                  <td key={cellIndex}>{renderInline(cell.raw, `${key}-td-${rowIndex}-${cellIndex}`)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>,
      );
      return;
    }
    nodes.push(
      <p key={key}>
        {block.lines.map((line, lineIndex) => (
          <Fragment key={`${key}-l-${lineIndex}`}>
            {lineIndex > 0 ? " " : null}
            {renderInline(line.raw, `${key}-l-${lineIndex}`)}
          </Fragment>
        ))}
      </p>,
    );
  });
  return nodes.length ? <Fragment key={keyBase}>{nodes}</Fragment> : null;
}
