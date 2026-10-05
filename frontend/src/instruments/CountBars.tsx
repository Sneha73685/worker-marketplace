import styles from './CountBars.module.css'

export interface CountRow {
  id: string
  label: string
  /** Optional secondary label, e.g. a density tier. */
  meta?: string
  count: number
}

/**
 * Exact counts as horizontal bars, labels and numbers always printed —
 * the bar only reinforces the number. Pair with a table view.
 */
export function CountBars({ rows, label, total }: { rows: CountRow[]; label: string; total: number }) {
  const peak = Math.max(1, ...rows.map((r) => r.count))
  return (
    <ol className={styles.list} aria-label={label}>
      {rows.map((r) => (
        <li key={r.id} className={styles.row}>
          <span className={styles.label}>
            {r.label}
            {r.meta ? <span className={styles.meta}>{r.meta}</span> : null}
          </span>
          <span className={styles.track} aria-hidden="true">
            <span className={styles.bar} style={{ width: `${(r.count / peak) * 100}%` }} />
          </span>
          <span className={styles.count}>
            {r.count}
            <span className="visually-hidden"> of {total}</span>
          </span>
        </li>
      ))}
    </ol>
  )
}
