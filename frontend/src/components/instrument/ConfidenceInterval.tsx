import styles from './ConfidenceInterval.module.css'

interface ConfidenceIntervalProps {
  domainMin: number
  domainMax: number
  estimate: number
  ciLow: number
  ciHigh: number
  /** Compact mode drops numeric end-labels and shrinks the bracket — for
   * the estimator-selection strip, where the number is already printed
   * as text next to it. Full mode (the default) is for the primary
   * bootstrap instrument, where this row IS the numeric readout. */
  compact?: boolean
  showZeroLine?: boolean
}

function pct(v: number, domainMin: number, domainMax: number): number {
  const span = domainMax - domainMin || 1
  return Math.max(0, Math.min(100, ((v - domainMin) / span) * 100))
}

/**
 * A bracket/range for the confidence interval, plus a visually distinct
 * point-estimate marker, on a shared domain — never an error bar bolted
 * onto a KPI card. `--color-uncertainty` for the bracket, `--color-signal`
 * for the point, `--color-structural` for the zero reference line (never
 * a significance color). Purely presentational (aria-hidden) — the
 * caller is always responsible for the real text equivalent alongside it.
 */
export function ConfidenceInterval({ domainMin, domainMax, estimate, ciLow, ciHigh, compact, showZeroLine = true }: ConfidenceIntervalProps) {
  const zeroInDomain = showZeroLine && domainMin <= 0 && 0 <= domainMax
  const lowPct = pct(ciLow, domainMin, domainMax)
  const highPct = pct(ciHigh, domainMin, domainMax)
  const pointPct = pct(estimate, domainMin, domainMax)

  return (
    <div className={`${styles.wrap}${compact ? ` ${styles.compact}` : ''}`} aria-hidden="true">
      <div className={styles.track}>
        {zeroInDomain ? <span className={styles.zeroLine} style={{ left: `${pct(0, domainMin, domainMax)}%` }} /> : null}
        <span className={styles.bracket} style={{ left: `${lowPct}%`, width: `${Math.max(0, highPct - lowPct)}%` }}>
          <span className={styles.cap} data-side="low" />
          <span className={styles.cap} data-side="high" />
        </span>
        <span className={styles.point} style={{ left: `${pointPct}%` }} />
      </div>
      {!compact ? (
        <div className={styles.labels}>
          <span className={`${styles.label} mono tabular-nums`} style={{ left: `${lowPct}%` }}>
            {ciLow.toFixed(2)}
          </span>
          <span className={`${styles.label} ${styles.labelPoint} mono tabular-nums`} style={{ left: `${pointPct}%` }}>
            {estimate.toFixed(2)}
          </span>
          <span className={`${styles.label} mono tabular-nums`} style={{ left: `${highPct}%` }}>
            {ciHigh.toFixed(2)}
          </span>
        </div>
      ) : null}
    </div>
  )
}
