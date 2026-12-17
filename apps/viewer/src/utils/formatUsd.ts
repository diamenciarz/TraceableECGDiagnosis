export function formatUsd(value: number | null | undefined): string | null {
  if (value == null || !Number.isFinite(value)) {
    return null;
  }
  return `$${value.toFixed(4)}`;
}
