import type { ReactNode } from 'react'
import styles from './MetricReadout.module.css'

interface MetricReadoutProps {
  label: string
  value: ReactNode
  detail?: string
}

/**
 * A compact label + value readout — deliberately not a "KPI card". No
 * border box, no icon, no shadow: a row of these should read like an
 * instrument panel's numeric readouts, not a grid of dashboard tiles.
 */
export function MetricReadout({ label, value, detail }: MetricReadoutProps) {
  return (
    <div className={styles.readout}>
      <span className={`${styles.value} tabular-nums`}>{value}</span>
      <span className={styles.label}>{label}</span>
      {detail ? <span className={styles.detail}>{detail}</span> : null}
    </div>
  )
}
