import type { ReactNode } from 'react'
import styles from './Marketplace.module.css'

/**
 * The Marketplace's collapsible layer for research detail — native
 * <details>/<summary>, so keyboard operation and the expanded state are
 * exposed by the platform. `context` is appended visually hidden, giving
 * repeated summaries ("Model details") a unique accessible name per card.
 */
export function Details({ summary, context, children }: { summary: string; context?: string; children: ReactNode }) {
  return (
    <details className={styles.details}>
      <summary className={styles.detailsSummary}>
        <svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true" className={styles.detailsChevron}>
          <path d="M3 1.5 6.5 5 3 8.5" fill="none" stroke="currentColor" strokeWidth="1.4" />
        </svg>
        {summary}
        {context ? <span className="visually-hidden"> {context}</span> : null}
      </summary>
      <div className={styles.detailsBody}>{children}</div>
    </details>
  )
}
