import type { FunnelCounts, FunnelRates } from '../../lib/types'
import styles from './BehaviorFunnel.module.css'

interface BehaviorFunnelProps {
  counts: FunnelCounts
  rates: FunnelRates
}

interface Stage {
  key: string
  label: string
  count: number
  /** null only for the first stage — "from previous" is undefined by definition. */
  overExposedRate: number
  fromPreviousRate: number | null
  fromPreviousLabel: string
}

function safeRate(numerator: number, denominator: number): number {
  return denominator === 0 ? NaN : numerator / denominator
}

function formatPct(value: number): string {
  return Number.isNaN(value) ? '—' : `${(value * 100).toFixed(1)}%`
}

/**
 * The observed cascade, geometric and numeric at once: bar width encodes
 * count relative to the exposed population, but the count and both rates
 * are always printed — the bar reinforces the numbers, it never stands
 * in for them. Six real stages (evaluation/funnel_metrics.py has no
 * separately-observable "examined" depth — only impression/viewed/
 * contacted/booked/completed exist in funnel_depth, plus rating as its
 * own field), never the seven-stage sketch a first read of the cascade
 * docstring might suggest.
 */
export function BehaviorFunnel({ counts, rates }: BehaviorFunnelProps) {
  const stages: Stage[] = [
    { key: 'exposed', label: 'Exposed', count: counts.exposedCount, overExposedRate: counts.exposedCount > 0 ? 1 : NaN, fromPreviousRate: null, fromPreviousLabel: '' },
    { key: 'viewed', label: 'Viewed', count: counts.viewedCount, overExposedRate: rates.viewRateOverExposed, fromPreviousRate: rates.viewRateOverExposed, fromPreviousLabel: 'exposed' },
    { key: 'contacted', label: 'Contacted', count: counts.contactedCount, overExposedRate: rates.contactRateOverExposed, fromPreviousRate: rates.contactRateAmongViewed, fromPreviousLabel: 'viewed' },
    { key: 'booked', label: 'Booked', count: counts.bookedCount, overExposedRate: rates.bookingRateOverExposed, fromPreviousRate: rates.bookingRateAmongContacted, fromPreviousLabel: 'contacted' },
    { key: 'completed', label: 'Completed', count: counts.completedCount, overExposedRate: rates.completionRateOverExposed, fromPreviousRate: rates.completionRateAmongBooked, fromPreviousLabel: 'booked' },
    {
      key: 'rated',
      label: 'Rated',
      count: counts.completedRatingCount,
      overExposedRate: safeRate(counts.completedRatingCount, counts.exposedCount),
      fromPreviousRate: safeRate(counts.completedRatingCount, counts.completedCount),
      fromPreviousLabel: 'completed',
    },
  ]

  const scale = counts.exposedCount || 1

  return (
    <ol className={styles.funnel}>
      {stages.map((stage) => {
        const ariaLabel = `${stage.label}: ${stage.count} candidate${stage.count === 1 ? '' : 's'}, ${formatPct(
          stage.overExposedRate,
        )} of exposed population${stage.fromPreviousRate !== null ? `, ${formatPct(stage.fromPreviousRate)} of ${stage.fromPreviousLabel}` : ''}.`
        return (
          <li key={stage.key} className={styles.stage}>
            <div className={styles.stageHead}>
              <span className={styles.stageLabel}>{stage.label}</span>
              <span className={styles.stageNumbers}>
                <span className="mono tabular-nums">{stage.count}</span>
                <span className={`${styles.rate} mono tabular-nums`}>{formatPct(stage.overExposedRate)} of exposed</span>
                {stage.fromPreviousRate !== null ? (
                  <span className={`${styles.rate} mono tabular-nums`}>
                    {formatPct(stage.fromPreviousRate)} of {stage.fromPreviousLabel}
                  </span>
                ) : null}
              </span>
            </div>
            <div className={styles.track} role="img" aria-label={ariaLabel}>
              <div className={styles.bar} style={{ width: `${Math.min(100, (stage.count / scale) * 100)}%` }} />
            </div>
          </li>
        )
      })}
    </ol>
  )
}
