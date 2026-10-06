/** The one methodological sentence on whether the top-N boundary binds for
 * a task's pool (|W(q)| > top-N). Null for an empty pool. */
export function topNNote(poolSize: number, topN: number): string | null {
  if (poolSize === 0) return null
  return poolSize > topN
    ? `Top-N binds for this task: |W(q)| = ${poolSize} > ${topN}, so the model’s top-N list leaves out ${poolSize - topN} eligible worker${poolSize - topN === 1 ? '' : 's'}.`
    : 'Top-N does not bind for this task: every eligible worker can appear in the model’s top-N list.'
}
