/** A blank field is null. `Number("")` is 0, and that must not become the cap. */
export function costLimitFromField(text: string, invalidFallback: number | null = null): number | null {
  const trimmed = text.trim();
  if (!trimmed) {
    return null;
  }
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : invalidFallback;
}
