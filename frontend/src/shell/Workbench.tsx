import type { ReactNode } from 'react'
import styles from './Workbench.module.css'

/**
 * The stage workbench: primary instrument + sticky inspector, then
 * evidence/method panels on a 12-column grid.
 */
export function Workbench({
  instrument,
  inspector,
  collapseEmptyInspector = false,
  children,
}: {
  instrument: ReactNode
  inspector?: ReactNode
  /** Wide-matrix stages: at ≥1200px reserve the inspector column only while
   * something is selected (the push-drawer behavior used at 900–1199px). */
  collapseEmptyInspector?: boolean
  children?: ReactNode
}) {
  return (
    <>
      <div className={styles.work} data-has-inspector={Boolean(inspector)} data-collapse-empty={collapseEmptyInspector}>
        <div className={styles.instrument}>{instrument}</div>
        {inspector}
      </div>
      {children ? <div className={styles.evidence}>{children}</div> : null}
    </>
  )
}

/** A cell in the 12-column evidence grid. */
export function Span({ cols, children }: { cols: 4 | 5 | 6 | 7 | 8 | 12; children: ReactNode }) {
  return (
    <div className={styles.span} data-cols={cols}>
      {children}
    </div>
  )
}
