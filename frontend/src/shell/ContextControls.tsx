import type { ReactNode } from 'react'
import styles from './ContextControls.module.css'

/** A read-only fact in the context bar (policy, ε, top-N …). */
export function ContextFact({ label, value, mono = true }: { label: ReactNode; value: ReactNode; mono?: boolean }) {
  return (
    <span className={styles.fact}>
      <span className={styles.factLabel}>{label}</span>
      <span className={styles.factValue} data-mono={mono}>
        {value}
      </span>
    </span>
  )
}

export function ContextGroup({ children }: { children: ReactNode }) {
  return <div className={styles.group}>{children}</div>
}
