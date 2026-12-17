export function canCompareStrategies(left: string, right: string): boolean {
  return Boolean(left) && Boolean(right) && left !== right;
}

export function defaultCompareStrategy(strategies: string[], primary: string): string {
  return strategies.find((name) => name !== primary) ?? strategies[0] ?? "";
}
