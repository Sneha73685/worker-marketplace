import styles from './PropensityStrip.module.css'

interface PropensityStripProps {
  p01: number
  p50: number
  p99: number
  /** The exact logged propensity of one exposed candidate, if one is
   * selected — never recomputed, always the value the fixture/API supplied. */
  highlightedValue?: number | null
  highlightedLabel?: string
  /** e.g. "7 exposed candidates, this task" or "18 exposed candidates, pooled". */
  populationLabel: string
}

function pct(value: number): string {
  return `${Math.max(0, Math.min(100, value * 100))}%`
}

/**
 * The population's propensity distribution on its natural 0–1 support,
 * never a bare number — p01/p50/p99 marked on the strip, the exact
 * numbers given in the legend below (the strip itself is decorative
 * reinforcement of that text, not the only place the data lives).
 * --color-uncertainty throughout: propensity is a support/probability
 * dimension, never an implication that the number itself is uncertain.
 */
export function PropensityStrip({ p01, p50, p99, highlightedValue, highlightedLabel, populationLabel }: PropensityStripProps) {
  const hasQuantiles = !Number.isNaN(p01) && !Number.isNaN(p50) && !Number.isNaN(p99)

  if (!hasQuantiles) {
    return <p className={styles.empty}>No exposed candidates in this population — no propensity distribution to show.</p>
  }

  return (
    <div className={styles.wrap}>
      <div className={styles.track} aria-hidden="true">
        <span className={styles.tick} data-kind="p01" style={{ left: pct(p01) }} />
        <span className={styles.tick} data-kind="p50" style={{ left: pct(p50) }} />
        <span className={styles.tick} data-kind="p99" style={{ left: pct(p99) }} />
        {highlightedValue != null ? <span className={styles.highlight} style={{ left: pct(highlightedValue) }} /> : null}
      </div>
      <div className={styles.axis} aria-hidden="true">
        <span>0</span>
        <span className={styles.axisLabel}>Propensity π(w, r∣q)</span>
        <span>1</span>
      </div>

      <dl className={styles.legend}>
        <div className={styles.legendItem}>
          <dt>p01</dt>
          <dd className="mono tabular-nums">{p01.toFixed(3)}</dd>
        </div>
        <div className={styles.legendItem}>
          <dt>p50 (median)</dt>
          <dd className="mono tabular-nums">{p50.toFixed(3)}</dd>
        </div>
        <div className={styles.legendItem}>
          <dt>p99</dt>
          <dd className="mono tabular-nums">{p99.toFixed(3)}</dd>
        </div>
        {highlightedValue != null ? (
          <div className={`${styles.legendItem} ${styles.legendHighlight}`}>
            <dt>{highlightedLabel ?? 'Selected'}</dt>
            <dd className="mono tabular-nums">{highlightedValue.toFixed(3)}</dd>
          </div>
        ) : null}
      </dl>
      <p className={styles.population}>{populationLabel}</p>
    </div>
  )
}
