import type { ReactNode } from 'react'
import styles from './KeyValueList.module.css'

export interface KeyValueItem {
  key: string
  value: ReactNode
  /** Render the value in mono (IDs, hashes, seeds, field names). */
  mono?: boolean
  /** Muted value (e.g. "not declared"). */
  muted?: boolean
  hint?: ReactNode
  /** Long values (free text, tag lists): key above value, full width. */
  stack?: boolean
}

/** Metadata as a definition list — for strings, IDs, hashes and settings.
 * Quantities that deserve emphasis use <Readout> instead. */
export function KeyValueList({ items, columns = 1, label }: { items: KeyValueItem[]; columns?: 1 | 2; label?: string }) {
  return (
    <dl className={styles.list} data-columns={columns} aria-label={label}>
      {items.map((item) => (
        <div className={styles.row} key={item.key} data-stack={item.stack}>
          <dt className={styles.key}>{item.key}</dt>
          <dd className={styles.value} data-mono={item.mono} data-muted={item.muted}>
            {item.value}
            {item.hint ? <span className={styles.hint}>{item.hint}</span> : null}
          </dd>
        </div>
      ))}
    </dl>
  )
}
