import type { BehaviorCandidate } from '../lib/types'
import styles from './BehaviorJourney.module.css'

/**
 * One worker's realized cascade — an observed record, never a probability.
 * A stage is marked reached only from the worker's own funnel_depth;
 * nothing is inferred from a later stage. "Exposed, no observed
 * interaction" is its own state, not a row of blanks.
 */
export function BehaviorJourney({ candidate }: { candidate: BehaviorCandidate }) {
  const interaction = candidate.interaction
  const depth = interaction?.funnelDepth
  const rows = [
    { label: 'Exposed', reached: true },
    { label: 'Viewed', reached: depth !== undefined && depth >= 1 },
    { label: 'Contacted', reached: depth !== undefined && depth >= 2 },
    { label: 'Booked', reached: depth !== undefined && depth >= 3 },
    { label: 'Completed', reached: depth !== undefined && depth >= 4 },
  ]
  const rating = interaction?.rating ?? null
  return (
    <div className={styles.journey}>
      {!interaction ? <p className={styles.note}>Exposed — no observed interaction row was logged.</p> : null}
      {interaction?.bookingOutcome === 'not_completed' ? <p className={styles.note}>Booked, but the booking did not complete.</p> : null}
      <ol className={styles.list}>
        {rows.map((r) => (
          <li key={r.label} className={styles.row} data-reached={r.reached}>
            <svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true" className={styles.glyph}>
              {r.reached ? <rect x="0.5" y="0.5" width="9" height="9" /> : <rect x="1" y="1" width="8" height="8" fill="none" strokeWidth="1.2" />}
            </svg>
            <span>{r.label}</span>
            <span className="visually-hidden">{r.reached ? ': reached' : ': not reached'}</span>
          </li>
        ))}
        <li className={styles.row} data-reached={rating !== null}>
          <svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true" className={styles.glyph}>
            {rating !== null ? <rect x="0.5" y="0.5" width="9" height="9" /> : <rect x="1" y="1" width="8" height="8" fill="none" strokeWidth="1.2" />}
          </svg>
          <span>Rated</span>
          <span className={styles.rating}>{rating !== null ? rating.toFixed(1) : 'no rating'}</span>
        </li>
      </ol>
    </div>
  )
}
