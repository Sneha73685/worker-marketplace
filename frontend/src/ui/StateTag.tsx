import styles from './StateTag.module.css'

export type TagState = 'included' | 'excluded' | 'undefined' | 'neutral'

/**
 * The single reusable state representation for rows and records
 * (included / excluded / undefined / neutral). Shape carries the state —
 * solid, slashed, dashed, hollow — with the label always visible.
 */
export function StateTag({ state, label }: { state: TagState; label: string }) {
  return (
    <span className={styles.tag} data-state={state}>
      <svg viewBox="0 0 10 10" width="9" height="9" aria-hidden="true" className={styles.glyph}>
        {state === 'included' ? <rect x="0.5" y="0.5" width="9" height="9" fill="currentColor" /> : null}
        {state === 'excluded' ? (
          <>
            <rect x="1" y="1" width="8" height="8" fill="none" stroke="currentColor" strokeWidth="1.2" />
            <line x1="1" y1="9" x2="9" y2="1" stroke="currentColor" strokeWidth="1.2" />
          </>
        ) : null}
        {state === 'undefined' ? (
          <rect x="1" y="1" width="8" height="8" fill="none" stroke="currentColor" strokeWidth="1.2" strokeDasharray="2 1.5" />
        ) : null}
        {state === 'neutral' ? <rect x="1" y="1" width="8" height="8" fill="none" stroke="currentColor" strokeWidth="1.2" /> : null}
      </svg>
      {label}
    </span>
  )
}
