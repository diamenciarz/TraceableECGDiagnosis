/**
 * Viewer side of cache_input_versions: one generation that advances whenever
 * caches are recalculated or cleared (KB switch, KB delete, signal-context
 * edit, diagnosis rule-cache clear). History reset subscribes here instead
 * of branching on each feature.
 */

export type CacheInputsChangedListener = (generation: number) => void;

let generation = 0;
const listeners = new Set<CacheInputsChangedListener>();

export function cacheInputsGeneration(): number {
  return generation;
}

export function notifyCacheInputsChanged(): number {
  generation += 1;
  for (const listener of [...listeners]) {
    listener(generation);
  }
  return generation;
}

export function subscribeCacheInputsChanged(listener: CacheInputsChangedListener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function resetCacheInputsChangedForTests(): void {
  generation = 0;
  listeners.clear();
}
