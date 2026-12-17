import { useMemo, useRef, useState, type ReactNode } from "react";

import { FoldTriangle } from "../FoldTriangle";
import { canonicalNodeType, nodeTypeWash } from "../../constants";

export function formatNameLabel(name: string | null | undefined, label: string | null | undefined): string {
  const title = (name || "").trim();
  const id = (label || "").trim();
  if (title && id && title !== id) {
    return `${title} (${id})`;
  }
  return title || id;
}

export type CompareRuleNode = {
  id: string;
  name: string;
  type: string;
  formula: string;
  text: string;
  children: CompareRuleNode[];
};

export type CompareDifference = {
  kind: string;
  feature?: string;
  operator?: string;
  value_a?: number | null;
  value_b?: number | null;
  expression?: string;
  side?: string;
  section_id?: string;
  start?: number;
  end?: number;
  rule_a?: string;
  rule_b?: string;
};

export function describeDifference(diff: CompareDifference): string {
  if (diff.kind === "changed_threshold") {
    return `Changed threshold: ${diff.feature ?? ""} ${diff.operator ?? ""} ${diff.value_a} vs ${diff.value_b}`;
  }
  if (diff.kind === "added_condition") {
    return `Added condition: ${diff.expression ?? ""}`;
  }
  if (diff.kind === "removed_condition") {
    return `Removed condition: ${diff.expression ?? ""}`;
  }
  if (diff.kind === "different_quote") {
    const where = diff.section_id
      ? `${diff.section_id} [${diff.start ?? ""}, ${diff.end ?? ""})`
      : "quote";
    const side = diff.side === "b" ? "B" : "A";
    return `Different quote (${side}): ${where}`;
  }
  return diff.kind;
}

export type CompareRuleBoard = {
  diagnosis_a: string;
  diagnosis_b: string;
  diagnosis_a_name: string;
  diagnosis_b_name: string;
  rows: Array<{
    rule_a: CompareRuleNode | null;
    rule_b: CompareRuleNode | null;
    differences?: CompareDifference[];
  }>;
};

type Slot = CompareRuleNode | null;
type Side = "a" | "b";

const EMPTY_BOARDS: CompareRuleBoard[] = [];

export type DiagnosisMatchRow = {
  a: string;
  b: string;
  kind: string;
  score: number | null;
};

const EMPTY_DIAGNOSES: DiagnosisMatchRow[] = [];

function pairKey(a: string, b: string): string {
  return `${a}\0${b}`;
}

const PAIRED_KINDS = new Set(["exact", "llm", "candidate"]);

export function ruleBoardsForRows(
  boards: CompareRuleBoard[],
  diagnoses: DiagnosisMatchRow[],
): CompareRuleBoard[] {
  const paired = new Map<string, CompareRuleBoard>();
  const onlyA = new Map<string, CompareRuleBoard>();
  const onlyB = new Map<string, CompareRuleBoard>();
  for (const board of boards) {
    if (board.diagnosis_a && board.diagnosis_b) {
      paired.set(pairKey(board.diagnosis_a, board.diagnosis_b), board);
    } else if (board.diagnosis_a) {
      onlyA.set(board.diagnosis_a, board);
    } else if (board.diagnosis_b) {
      onlyB.set(board.diagnosis_b, board);
    }
  }

  const visible: CompareRuleBoard[] = [];
  const usedPairs = new Set<string>();
  const usedA = new Set<string>();
  const usedB = new Set<string>();

  for (const row of diagnoses) {
    if (!row.a || !row.b || !PAIRED_KINDS.has(row.kind)) {
      continue;
    }
    const key = pairKey(row.a, row.b);
    const board = paired.get(key);
    if (!board || usedPairs.has(key)) {
      continue;
    }
    usedPairs.add(key);
    usedA.add(row.a);
    usedB.add(row.b);
    visible.push(board);
  }

  for (const row of diagnoses) {
    if (row.a && !row.b && onlyA.has(row.a) && !usedA.has(row.a)) {
      usedA.add(row.a);
      visible.push(onlyA.get(row.a)!);
    }
    if (row.b && !row.a && onlyB.has(row.b) && !usedB.has(row.b)) {
      usedB.add(row.b);
      visible.push(onlyB.get(row.b)!);
    }
  }

  for (const board of boards) {
    if (board.diagnosis_a && board.diagnosis_b) {
      const key = pairKey(board.diagnosis_a, board.diagnosis_b);
      if (!usedPairs.has(key)) {
        visible.push(board);
      }
      continue;
    }
    if (board.diagnosis_a && !usedA.has(board.diagnosis_a)) {
      visible.push(board);
      continue;
    }
    if (board.diagnosis_b && !usedB.has(board.diagnosis_b)) {
      visible.push(board);
    }
  }
  return visible;
}

function diagnosisFoldKey(board: CompareRuleBoard, index: number): string {
  return `${index}:${board.diagnosis_a}\0${board.diagnosis_b}`;
}

function diagnosisFoldKeys(boards: CompareRuleBoard[]): string[] {
  return boards.map((board, index) => diagnosisFoldKey(board, index));
}

export function moveRuleSlot(slots: Slot[], from: number, to: number): Slot[] {
  if (from === to || from < 0 || to < 0 || from >= slots.length || to >= slots.length) {
    return slots;
  }
  const next = slots.slice();
  const [item] = next.splice(from, 1);
  next.splice(to, 0, item);
  return next;
}

function slotsFrom(boards: CompareRuleBoard[]): Array<{ a: Slot[]; b: Slot[] }> {
  return boards.map((board) => ({
    a: board.rows.map((row) => row.rule_a),
    b: board.rows.map((row) => row.rule_b),
  }));
}

function trimAligned(left: Slot[], right: Slot[]): { a: Slot[]; b: Slot[] } {
  const width = Math.max(left.length, right.length);
  const a = left.slice();
  const b = right.slice();
  while (a.length < width) {
    a.push(null);
  }
  while (b.length < width) {
    b.push(null);
  }
  let end = width;
  while (end > 0 && a[end - 1] == null && b[end - 1] == null) {
    end -= 1;
  }
  return { a: a.slice(0, end), b: b.slice(0, end) };
}

function descendantFoldableKeys(scope: string, node: CompareRuleNode): string[] {
  const keys: string[] = [];
  function walk(parent: string, current: CompareRuleNode) {
    const key = `${parent}/${current.id}`;
    if (current.children.length === 0) {
      return;
    }
    keys.push(key);
    for (const child of current.children) {
      walk(key, child);
    }
  }
  for (const child of node.children) {
    walk(`${scope}/${node.id}`, child);
  }
  return keys;
}

function boardFoldableKeys(
  boardIndex: number,
  column: { a: Slot[]; b: Slot[] },
): string[] {
  const keys: string[] = [];
  function walk(parent: string, node: CompareRuleNode) {
    const key = `${parent}/${node.id}`;
    if (node.children.length === 0) {
      return;
    }
    keys.push(key);
    for (const child of node.children) {
      walk(key, child);
    }
  }
  for (const side of ["a", "b"] as const) {
    for (const node of column[side]) {
      if (node) {
        walk(`${boardIndex}:${side}`, node);
      }
    }
  }
  return keys;
}

function foldableKeys(columns: Array<{ a: Slot[]; b: Slot[] }>): string[] {
  const keys: string[] = [];
  function walk(parent: string, node: CompareRuleNode) {
    const key = `${parent}/${node.id}`;
    if (node.children.length === 0) {
      return;
    }
    keys.push(key);
    for (const child of node.children) {
      walk(key, child);
    }
  }
  columns.forEach((column, boardIndex) => {
    for (const side of ["a", "b"] as const) {
      for (const node of column[side]) {
        if (node) {
          walk(`${boardIndex}:${side}`, node);
        }
      }
    }
  });
  return keys;
}

function RuleTreeBody({
  node,
  scope,
  folded,
  onToggle,
  drag,
}: {
  node: CompareRuleNode;
  scope: string;
  folded: Set<string>;
  onToggle: (key: string, recursive?: boolean, descendants?: string[]) => void;
  drag?: ReactNode;
}) {
  const key = `${scope}/${node.id}`;
  const hasChildren = node.children.length > 0;
  const open = hasChildren && !folded.has(key);
  const kind = canonicalNodeType(node.type);
  const caption = formatNameLabel(node.name, node.id);
  return (
    <li className="signal-trace-item builder-compare-rule-item" role="treeitem" aria-expanded={hasChildren ? open : undefined}>
      <div className={`signal-trace-row${drag ? " builder-compare-rule-row-draggable" : ""}`}>
        {drag}
        {hasChildren ? (
          <button
            type="button"
            className="fold-toggle signal-trace-toggle"
            aria-expanded={open}
            title="Shift+click to fold or unfold all nested children"
            aria-label={open ? `Collapse ${caption}` : `Expand ${caption}`}
            onClick={(event) => onToggle(key, event.shiftKey, descendantFoldableKeys(scope, node))}
          >
            <FoldTriangle expanded={open} />
          </button>
        ) : (
          <span className="signal-trace-toggle-placeholder" aria-hidden="true" />
        )}
        <div
          className="builder-compare-rule-node-card"
          data-node-kind={kind}
          style={{ backgroundColor: nodeTypeWash(kind) }}
        >
          <span className="signal-trace-node-heading">
            <span className="signal-trace-node-name is-active">{caption}</span>
          </span>
          {node.formula ? (
            <span className="signal-trace-chip signal-trace-chip-formula">formula: {node.formula}</span>
          ) : null}
          {node.text ? (
            <span className="signal-trace-chip">text: {node.text}</span>
          ) : null}
        </div>
      </div>
      {hasChildren && open ? (
        <ul className="signal-trace-children" role="group">
          {node.children.map((child) => (
            <RuleTreeBody
              key={child.id}
              node={child}
              scope={key}
              folded={folded}
              onToggle={onToggle}
            />
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function RuleSlot({
  node,
  side,
  index,
  scope,
  folded,
  onToggle,
  onDragStart,
  onDrop,
}: {
  node: Slot;
  side: Side;
  index: number;
  scope: string;
  folded: Set<string>;
  onToggle: (key: string, recursive?: boolean, descendants?: string[]) => void;
  onDragStart: (index: number) => void;
  onDrop: (index: number) => void;
}) {
  if (!node) {
    return (
      <div
        className="builder-compare-rule-empty"
        data-testid={`builder-compare-rule-empty-${side}-${index}`}
        onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => {
          event.preventDefault();
          onDrop(index);
        }}
      >
        No paired rule
      </div>
    );
  }
  return (
    <article
      className="builder-compare-rule-card"
      data-testid={`builder-compare-rule-card-${side}-${node.id}`}
      onDragOver={(event) => event.preventDefault()}
      onDrop={(event) => {
        event.preventDefault();
        onDrop(index);
      }}
    >
      <ul className="signal-trace-tree builder-compare-rule-tree" role="tree">
        <RuleTreeBody
          node={node}
          scope={scope}
          folded={folded}
          onToggle={onToggle}
          drag={(
            <button
              type="button"
              className="builder-compare-rule-drag"
              draggable
              data-testid={`builder-compare-rule-drag-${side}-${node.id}`}
              aria-label={`Drag ${formatNameLabel(node.name, node.id)}`}
              title="Drag to line this rule up with a different rule"
              onDragStart={(event) => {
                const transfer = event.dataTransfer;
                if (transfer) {
                  transfer.effectAllowed = "move";
                  transfer.setData("text/plain", node.id);
                }
                onDragStart(index);
              }}
            >
              ::
            </button>
          )}
        />
      </ul>
    </article>
  );
}

function DifferenceList({ board, boardIndex }: { board: CompareRuleBoard; boardIndex: number }) {
  const differences = board.rows.flatMap((row) => row.differences ?? []);
  if (differences.length === 0) {
    return null;
  }
  return (
    <ul className="compare-diff-list" data-testid={`compare-differences-${boardIndex}`}>
      {differences.map((diff, index) => (
        <li
          key={`${diff.kind}-${diff.feature ?? ""}-${diff.expression ?? ""}-${diff.section_id ?? ""}-${index}`}
          className={`compare-diff is-${diff.kind}`}
          data-kind={diff.kind}
        >
          {describeDifference(diff)}
        </li>
      ))}
    </ul>
  );
}

export function CompareRuleBoards({
  boards = EMPTY_BOARDS,
  diagnosisRows = EMPTY_DIAGNOSES,
}: {
  boards?: CompareRuleBoard[];
  diagnosisRows?: DiagnosisMatchRow[];
}) {
  const source = useMemo(
    () => ruleBoardsForRows(boards ?? EMPTY_BOARDS, diagnosisRows),
    [boards, diagnosisRows],
  );
  const [columns, setColumns] = useState(() => slotsFrom(source));
  const [folded, setFolded] = useState<Set<string>>(() => new Set());
  const [foldedDiagnoses, setFoldedDiagnoses] = useState<Set<string>>(() => new Set(diagnosisFoldKeys(source)));
  const [sourceSnapshot, setSourceSnapshot] = useState(source);
  const dragRef = useRef<{ board: number; side: Side; index: number } | null>(null);
  if (source !== sourceSnapshot) {
    setSourceSnapshot(source);
    setColumns(slotsFrom(source));
    setFolded(new Set());
    setFoldedDiagnoses(new Set(diagnosisFoldKeys(source)));
  }

  const empty = source.length === 0 || source.every((board) => board.rows.length === 0);
  const canFold = foldableKeys(columns).length > 0;

  function toggleFold(key: string, recursive = false, descendants: string[] = []) {
    setFolded((current) => {
      const next = new Set(current);
      const open = !next.has(key);
      const extras = recursive ? descendants : [];
      if (open) {
        next.add(key);
        for (const extra of extras) {
          next.add(extra);
        }
      } else {
        next.delete(key);
        for (const extra of extras) {
          next.delete(extra);
        }
      }
      return next;
    });
  }

  function toggleDiagnosis(key: string, recursive = false, ruleKeys: string[] = []) {
    setFoldedDiagnoses((current) => {
      const next = new Set(current);
      const open = !next.has(key);
      if (open) {
        next.add(key);
      } else {
        next.delete(key);
      }
      return next;
    });
    if (recursive && ruleKeys.length > 0) {
      setFolded((current) => {
        const next = new Set(current);
        const diagnosisOpen = !foldedDiagnoses.has(key);
        if (diagnosisOpen) {
          for (const extra of ruleKeys) {
            next.add(extra);
          }
        } else {
          for (const extra of ruleKeys) {
            next.delete(extra);
          }
        }
        return next;
      });
    }
  }

  function dropOn(board: number, side: Side, index: number) {
    const drag = dragRef.current;
    dragRef.current = null;
    if (!drag || drag.board !== board || drag.side !== side) {
      return;
    }
    setColumns((current) => current.map((column, columnIndex) => {
      if (columnIndex !== board) {
        return column;
      }
      const next = { ...column, [side]: moveRuleSlot(column[side], drag.index, index) };
      return { ...next, ...trimAligned(next.a, next.b) };
    }));
  }

  return (
    <>
      <div className="builder-compare-diagnosis-heading">
        <h3 className="builder-compare-heading">Rules</h3>
        <div className="builder-compare-rule-actions">
          <button
            type="button"
            className="builder-compare-rule-action"
            onClick={() => setFolded(new Set(foldableKeys(columns)))}
            disabled={!canFold}
            data-testid="builder-compare-rules-fold-all"
          >
            Fold all
          </button>
          <button
            type="button"
            className="builder-compare-rule-action"
            onClick={() => setFolded(new Set())}
            disabled={!canFold}
            data-testid="builder-compare-rules-unfold-all"
          >
            Unfold all
          </button>
        </div>
      </div>
      {empty ? (
        <p className="kb-builder-progress-note">No rules in either graph.</p>
      ) : (
    <div className="builder-compare-rule-boards" data-testid="builder-compare-rule-boards">
      <div className="builder-compare-rule-columns is-head">
        <div className="builder-compare-diagnosis-head">Graph A</div>
        <div className="builder-compare-diagnosis-head">Graph B</div>
      </div>
      {source.map((board, boardIndex) => {
        const column = columns[boardIndex] ?? {
          a: board.rows.map((row) => row.rule_a),
          b: board.rows.map((row) => row.rule_b),
        };
        const height = Math.max(column.a.length, column.b.length);
        const titleA = formatNameLabel(board.diagnosis_a_name, board.diagnosis_a);
        const titleB = formatNameLabel(board.diagnosis_b_name, board.diagnosis_b);
        const foldKey = diagnosisFoldKey(board, boardIndex);
        const diagnosisOpen = !foldedDiagnoses.has(foldKey);
        const diagnosisLabel = [titleA, titleB].filter(Boolean).join(" and ") || "diagnosis";
        return (
          <section
            key={`${board.diagnosis_a}-${board.diagnosis_b}-${boardIndex}`}
            className="builder-compare-rule-board"
            data-testid={`builder-compare-rule-board-${boardIndex}`}
          >
            <button
              type="button"
              className="builder-compare-rule-columns is-diagnosis builder-compare-rule-diagnosis-toggle"
              aria-expanded={diagnosisOpen}
              aria-label={diagnosisOpen ? `Collapse ${diagnosisLabel}` : `Expand ${diagnosisLabel}`}
              title="Shift+click to fold or unfold all nested children"
              data-testid={`builder-compare-rule-diagnosis-toggle-${boardIndex}`}
              onClick={(event) => toggleDiagnosis(
                foldKey,
                event.shiftKey,
                boardFoldableKeys(boardIndex, column),
              )}
            >
              <span className="builder-compare-rule-diagnosis" style={{ backgroundColor: nodeTypeWash("Diagnosis") }}>
                <FoldTriangle expanded={diagnosisOpen} />
                <span className="signal-trace-node-name is-active">{titleA || "—"}</span>
              </span>
              <span className="builder-compare-rule-diagnosis" style={{ backgroundColor: nodeTypeWash("Diagnosis") }}>
                <span className="signal-trace-node-name is-active">{titleB || "—"}</span>
              </span>
            </button>
            {diagnosisOpen ? (
              <>
                {Array.from({ length: height }, (_, index) => (
                  <div className="builder-compare-rule-columns" key={`${boardIndex}-${index}`}>
                    <RuleSlot
                      node={column.a[index] ?? null}
                      side="a"
                      index={index}
                      scope={`${boardIndex}:a`}
                      folded={folded}
                      onToggle={toggleFold}
                      onDragStart={(from) => {
                        dragRef.current = { board: boardIndex, side: "a", index: from };
                      }}
                      onDrop={(to) => dropOn(boardIndex, "a", to)}
                    />
                    <RuleSlot
                      node={column.b[index] ?? null}
                      side="b"
                      index={index}
                      scope={`${boardIndex}:b`}
                      folded={folded}
                      onToggle={toggleFold}
                      onDragStart={(from) => {
                        dragRef.current = { board: boardIndex, side: "b", index: from };
                      }}
                      onDrop={(to) => dropOn(boardIndex, "b", to)}
                    />
                  </div>
                ))}
                <DifferenceList board={board} boardIndex={boardIndex} />
              </>
            ) : null}
          </section>
        );
      })}
    </div>
      )}
    </>
  );
}
