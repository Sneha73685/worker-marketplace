import type { ReactNode } from 'react'
import styles from './Inspector.module.css'

interface InspectorProps {
  /** Accessible name, e.g. "Worker inspector". */
  label: string
  /** True when an entity is selected. Drives drawer/sheet visibility on narrow tiers. */
  open: boolean
  onClose?: () => void
  /** Header line for the selected entity (rendered mono when it is an ID). */
  title?: ReactNode
  subtitle?: ReactNode
  /** Changing key replays the short swap transition and re-announces. */
  selectionKey?: string | null
  /** Shown when nothing is selected. */
  empty: ReactNode
  /** Announced politely when selection changes, e.g. "Inspecting worker_000017". */
  announcement?: string
  children?: ReactNode
}

/**
 * The selected entity's detail, beside the instrument that selected it —
 * no scrolling to find the result.
 *   ≥1200px   sticky column
 *   900–1199  push drawer: a second workbench column while something is selected
 *   600–899   inline below the instrument
 *   <600      bottom sheet (visible while something is selected)
 * Escape (focus inside) or the close button clears the selection.
 */
export function Inspector({ label, open, onClose, title, subtitle, selectionKey, empty, announcement, children }: InspectorProps) {
  return (
    <aside
      className={styles.inspector}
      data-open={open}
      aria-label={label}
      onKeyDown={(event) => {
        if (event.key === 'Escape' && open && onClose) {
          event.stopPropagation()
          onClose()
        }
      }}
    >
      <p className="visually-hidden" role="status" aria-live="polite">
        {open ? announcement : ''}
      </p>
      {open ? (
        <div className={styles.frame}>
          <header className={styles.header}>
            <div className={styles.titles}>
              <span className={styles.kicker}>{label}</span>
              {title ? <span className={styles.title}>{title}</span> : null}
              {subtitle ? <span className={styles.subtitle}>{subtitle}</span> : null}
            </div>
            {onClose ? (
              <button type="button" className={styles.close} onClick={onClose} aria-label={`Close ${label.toLowerCase()}`}>
                <svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true">
                  <path d="M1.5 1.5l7 7M8.5 1.5l-7 7" stroke="currentColor" strokeWidth="1.4" />
                </svg>
              </button>
            ) : null}
          </header>
          <div className={styles.body} key={selectionKey ?? 'none'}>
            {children}
          </div>
        </div>
      ) : (
        <div className={styles.empty}>
          <span className={styles.kicker}>{label}</span>
          <div className={styles.emptyText}>{empty}</div>
        </div>
      )}
    </aside>
  )
}

/** A titled block inside the inspector body. */
export function InspectorSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className={styles.section}>
      <h3 className={styles.sectionTitle}>{title}</h3>
      {children}
    </section>
  )
}
