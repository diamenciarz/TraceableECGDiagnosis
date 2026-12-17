import { normalizeBookNewlines } from "../../utils/bookText";

export function renderAttributeValue(value: unknown): string {
  if (value === null || value === undefined) return "-";
  if (typeof value === "string") return normalizeBookNewlines(value);
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return normalizeBookNewlines(JSON.stringify(value, null, 2));
}

type NodeAttributeListProps = {
  attributes: Array<[string, unknown]>;
};

export function NodeAttributeList({ attributes }: NodeAttributeListProps) {
  if (attributes.length === 0) {
    return null;
  }
  return (
    <dl>
      {attributes.map(([key, value]) => (
        <div key={String(key)} className="kv-row">
          <dt>{normalizeBookNewlines(String(key))}</dt>
          <dd>{renderAttributeValue(value)}</dd>
        </div>
      ))}
    </dl>
  );
}
