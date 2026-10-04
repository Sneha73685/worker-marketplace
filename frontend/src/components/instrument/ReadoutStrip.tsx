import type { ReactNode } from 'react'
import styles from './ReadoutStrip.module.css'

export interface ReadoutField {
  label: string
  value: ReactNode
  /** For an honestly-absent value ("not declared"), not an error. */
  muted?: boolean
}

interface ReadoutStripProps {
  fields: ReadoutField[]
  'aria-label'?: string
}

/**
 * A generic label/value instrument strip — the same visual language
 * ProvenanceBar established in Phase 1 (mono uppercase labels, mono bold
 * values, no card), generalized so any screen investigating one record
 * (a task, later a policy comparison) can use it without redefining the
 * pattern. ProvenanceBar itself is left untouched; this is a new, shared
 * primitive, not a rewrite of the approved shell.
 */
export function ReadoutStrip({ fields, 'aria-label': ariaLabel }: ReadoutStripProps) {
  return (
    <div className={styles.strip} role="group" aria-label={ariaLabel}>
      {fields.map((field) => (
        <span className={styles.field} key={field.label}>
          <span className={styles.label}>{field.label}</span>
          <span className={`${styles.value} mono${field.muted ? ` ${styles.muted}` : ''}`}>{field.value}</span>
        </span>
      ))}
    </div>
  )
}
