export type SubtypeLinkTarget = {
  id: string;
  label?: string;
};

type SubtypeLinksProps = {
  parents: SubtypeLinkTarget[];
  children: SubtypeLinkTarget[];
  onOpen?: (id: string) => void;
};

export function SubtypeLinks({ parents, children, onOpen }: SubtypeLinksProps) {
  if (parents.length === 0 && children.length === 0) {
    return null;
  }
  return (
    <section className="subtype-links" data-testid="subtype-links">
      {parents.length > 0 && (
        <div>
          <h4>Subtype of</h4>
          <div className="subtype-link-row">
            {parents.map((node) => (
              <button
                key={node.id}
                type="button"
                className="node-history-target-button"
                onClick={() => onOpen?.(node.id)}
              >
                <span className="node-history-target-name">{node.label || node.id}</span>
              </button>
            ))}
          </div>
        </div>
      )}
      {children.length > 0 && (
        <div>
          <h4>Subtypes</h4>
          <div className="subtype-link-row">
            {children.map((node) => (
              <button
                key={node.id}
                type="button"
                className="node-history-target-button"
                onClick={() => onOpen?.(node.id)}
              >
                <span className="node-history-target-name">{node.label || node.id}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
