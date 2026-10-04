import styles from './MockBadge.module.css'

/**
 * A small, persistent, un-missable marker that whatever it's attached to
 * is synthetic fixture data — never to be confused with a live simulation
 * result. Used on the provenance bar and anywhere else mock data is shown.
 */
export function MockBadge({ label = 'Mock data' }: { label?: string }) {
  return (
    <span className={styles.badge}>
      <span className={styles.dot} aria-hidden="true" />
      {label}
    </span>
  )
}
