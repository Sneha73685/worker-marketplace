import type { ReactNode } from 'react'
import styles from './Disclosure.module.css'

/** Native <details>/<summary> — keyboard and screen-reader support for
 * free. Used for "Method & limitations" and notation detail. */
export function Disclosure({ summary, children, defaultOpen = false }: { summary: string; children: ReactNode; defaultOpen?: boolean }) {
  return (
    <details className={styles.details} open={defaultOpen}>
      <summary className={styles.summary}>
        <svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true" className={styles.chevron}>
          <path d="M3 1.5 6.5 5 3 8.5" fill="none" stroke="currentColor" strokeWidth="1.4" />
        </svg>
        {summary}
      </summary>
      <div className={styles.body}>{children}</div>
    </details>
  )
}
