import type { ReactNode } from 'react'
import styles from './Readout.module.css'

interface ReadoutProps {
  label: string
  /** A formatted QUANTITY — never an ID, hash, model name or free text. */
  value: string
  unit?: string
  /** Denominator / definition, e.g. "exposed / candidates". */
  detail?: ReactNode
  size?: 'sm' | 'lg'
  /** Semantic emphasis for the value only (e.g. 'uncertainty' for a propensity). */
  tone?: 'default' | 'signal' | 'uncertainty' | 'bias'
}

/** A meaningful quantitative readout. Use KeyValueList for metadata. */
export function Readout({ label, value, unit, detail, size = 'sm', tone = 'default' }: ReadoutProps) {
  return (
    <div className={styles.readout} data-size={size}>
      <span className={styles.label}>{label}</span>
      <span className={styles.value} data-tone={tone}>
        {value}
        {unit ? <span className={styles.unit}>{unit}</span> : null}
      </span>
      {detail ? <span className={styles.detail}>{detail}</span> : null}
    </div>
  )
}

export function ReadoutRow({ children, label }: { children: ReactNode; label?: string }) {
  return (
    <div className={styles.row} role={label ? 'group' : undefined} aria-label={label}>
      {children}
    </div>
  )
}
