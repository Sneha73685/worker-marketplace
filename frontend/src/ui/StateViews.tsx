import type { ReactNode } from 'react'
import styles from './StateViews.module.css'

/** Reserves the instrument's space while data loads; announced politely. */
export function LoadingState({ label, minHeight = 240 }: { label: string; minHeight?: number }) {
  return (
    <div className={styles.state} style={{ minHeight }} role="status" aria-live="polite" data-kind="loading">
      <span className={styles.pulse} aria-hidden="true" />
      <span>{label}</span>
    </div>
  )
}

/** A local failure: what went wrong and how to recover. Controls around it stay usable. */
export function ErrorState({ title, message, onRetry, minHeight = 240 }: { title: string; message?: string; onRetry?: () => void; minHeight?: number }) {
  return (
    <div className={styles.state} style={{ minHeight }} role="alert" data-kind="error">
      <p className={styles.title}>{title}</p>
      {message ? <p className={styles.message}>{message}</p> : null}
      {onRetry ? (
        <button type="button" className={styles.retry} onClick={onRetry}>
          Retry
        </button>
      ) : null}
    </div>
  )
}

/** Nothing to show yet, and what will appear / how to get it. */
export function EmptyState({ title, children, minHeight = 160 }: { title: string; children?: ReactNode; minHeight?: number }) {
  return (
    <div className={styles.state} style={{ minHeight }} data-kind="empty">
      <p className={styles.title}>{title}</p>
      {children ? <div className={styles.message}>{children}</div> : null}
    </div>
  )
}
