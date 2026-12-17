import { NODE_TYPE_COLORS, nodeTypeColor } from "../constants";

export function LegendPanel() {
  const nodeEntries = Object.keys(NODE_TYPE_COLORS).filter(
    (type) => type !== "unknown",
  );

  return (
    <aside className="legend-panel" data-testid="graph-legend">
      <h3>Legend</h3>
      <div className="legend-group">
        {nodeEntries.map((type) => (
          <div key={type} className="legend-item">
            <span className="swatch" style={{ backgroundColor: nodeTypeColor(type) }} />
            <span>{type}</span>
          </div>
        ))}
      </div>
    </aside>
  );
}
