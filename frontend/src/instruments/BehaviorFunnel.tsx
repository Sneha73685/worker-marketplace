import { pct } from '../lib/format'
import type { FunnelCounts, FunnelRates } from '../lib/types'
import { ScrollArea } from '../ui/ScrollArea'
import styles from './BehaviorFunnel.module.css'

interface Stage {
  key: string
  label: string
  count: number
  overExposed: number
  fromPrev: number | null
  prevLabel: string
  lost: number | null
}

const safe = (n: number, d: number) => (d === 0 ? NaN : n / d)

/**
 * The observed cascade with step drop-off built in — one instrument
 * instead of a funnel plus a repeated drop-off table. Rendered as a real
 * table (stage, count, share of exposed, step rate, lost at this step);
 * the bar only reinforces the count. Six observable stages: funnel_depth
 * records no separate "examined" level, so none is invented. Rates follow
 * evaluation/funnel_metrics.py exactly (view rate is over EXPOSED).
 */
export function BehaviorFunnel({ counts, rates, scopeLabel }: { counts: FunnelCounts; rates: FunnelRates; scopeLabel: string }) {
  const raw: Omit<Stage, 'lost'>[] = [
    { key: 'exposed', label: 'Exposed', count: counts.exposedCount, overExposed: counts.exposedCount ? 1 : NaN, fromPrev: null, prevLabel: '' },
    { key: 'viewed', label: 'Viewed', count: counts.viewedCount, overExposed: rates.viewRateOverExposed, fromPrev: rates.viewRateOverExposed, prevLabel: 'exposed' },
    { key: 'contacted', label: 'Contacted', count: counts.contactedCount, overExposed: rates.contactRateOverExposed, fromPrev: rates.contactRateAmongViewed, prevLabel: 'viewed' },
    { key: 'booked', label: 'Booked', count: counts.bookedCount, overExposed: rates.bookingRateOverExposed, fromPrev: rates.bookingRateAmongContacted, prevLabel: 'contacted' },
    { key: 'completed', label: 'Completed', count: counts.completedCount, overExposed: rates.completionRateOverExposed, fromPrev: rates.completionRateAmongBooked, prevLabel: 'booked' },
    {
      key: 'rated',
      label: 'Rated',
      count: counts.completedRatingCount,
      overExposed: safe(counts.completedRatingCount, counts.exposedCount),
      fromPrev: safe(counts.completedRatingCount, counts.completedCount),
      prevLabel: 'completed',
    },
  ]
  const stages: Stage[] = raw.map((s, i) => ({ ...s, lost: i === 0 ? null : raw[i - 1].count - s.count }))
  const maxLost = Math.max(0, ...stages.map((s) => s.lost ?? 0))
  const scale = counts.exposedCount || 1

  return (
    <ScrollArea label="Funnel table" className={styles.wrap}>
      <table className={styles.table}>
        <caption className={styles.caption}>
          {scopeLabel}. Observed outcomes under baseline_v1 — realized behavior, not a causal effect of the model.
        </caption>
        <thead>
          <tr>
            <th scope="col">Stage</th>
            <th scope="col" className={styles.barCol}>
              <span className="visually-hidden">Share of exposed (bar)</span>
            </th>
            <th scope="col" className={styles.num}>
              Count
            </th>
            <th scope="col" className={styles.num}>
              Of exposed
            </th>
            <th scope="col" className={styles.num}>
              Step rate
            </th>
            <th scope="col" className={styles.num}>
              Lost at step
            </th>
          </tr>
        </thead>
        <tbody>
          {stages.map((s) => (
            <tr key={s.key}>
              <th scope="row" className={styles.stage}>
                {s.label}
              </th>
              <td className={styles.barCol} aria-hidden="true">
                <span className={styles.track}>
                  <span className={styles.bar} style={{ width: `${Math.min(100, (s.count / scale) * 100)}%` }} />
                </span>
              </td>
              <td className={styles.num}>{s.count}</td>
              <td className={styles.num}>{pct(s.overExposed)}</td>
              <td className={styles.num}>{s.fromPrev === null ? '—' : `${pct(s.fromPrev)} of ${s.prevLabel}`}</td>
              <td className={styles.num} data-largest={s.lost !== null && s.lost > 0 && s.lost === maxLost}>
                {s.lost === null ? '—' : s.lost === 0 ? '0' : `−${s.lost}`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollArea>
  )
}
