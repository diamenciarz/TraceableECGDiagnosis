import type { CounterPopupNode } from "../utils/graphFold";

type CounterSegmentPopupProps = {
  side: "left" | "right";
  x: number;
  y: number;
  nodes: CounterPopupNode[];
  onNodeClick: (nodeId: string) => void;
};

export function CounterSegmentPopup({
  side,
  x,
  y,
  nodes,
  onNodeClick,
}: CounterSegmentPopupProps) {
  if (nodes.length === 0) {
    return null;
  }
  return (
    <div
      className={`counter-segment-popup is-${side}`}
      data-testid="counter-segment-popup"
      data-side={side}
      style={{
        top: y,
        left: x,
        transform: side === "right"
          ? "translateY(-50%)"
          : "translate(-100%, -50%)",
      }}
      onMouseDown={(event) => event.stopPropagation()}
      onClick={(event) => event.stopPropagation()}
    >
      {nodes.map((node) => (
        <button
          key={node.id}
          type="button"
          className="search-candidate-chip"
          data-testid={`counter-popup-node-${node.id}`}
          style={{ backgroundColor: node.color }}
          title={node.label}
          onClick={() => onNodeClick(node.id)}
        >
          {node.label}
        </button>
      ))}
    </div>
  );
}
