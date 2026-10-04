import type { BehaviorCandidate } from '../../lib/types'
import styles from './BehaviorJourney.module.css'

interface BehaviorJourneyProps {
  candidate: BehaviorCandidate
}

interface JourneyRow {
  label: string
  reached: boolean
}

/**
 * One worker's realized cascade — an observed record, never a
 * probability. A row is only ever marked reached from the candidate's
 * own `funnelDepth`; nothing here is inferred from a later stage (e.g.
 * "booked" is never assumed from "rated"). Exposed-with-no-interaction
 * is rendered as its own honest state, not zeros across every row.
 */
export function BehaviorJourney({ candidate }: BehaviorJourneyProps) {
  const interaction = candidate.interaction
  const depth = interaction?.funnelDepth

  const rows: JourneyRow[] = [
    { label: 'Exposed', reached: true },
    { label: 'Viewed', reached: depth !== undefined && depth >= 1 },
    { label: 'Contacted', reached: depth !== undefined && depth >= 2 },
    { label: 'Booked', reached: depth !== undefined && depth >= 3 },
    { label: 'Completed', reached: depth !== undefined && depth >= 4 },
  ]

  const rating = interaction?.rating ?? null

  const summary = !interaction
    ? `Worker ${candidate.workerId}. Exposed at rank ${candidate.exposureRank}. No observed interaction.`
    : `Worker ${candidate.workerId}. Exposed at rank ${candidate.exposureRank}. ${rows
        .slice(1)
        .filter((r) => r.reached)
        .map((r) => r.label)
        .join('. ')}${rating !== null ? `. Rating ${rating}` : ''}.`

  return (
    <div className={styles.journey}>
      <p className="visually-hidden">{summary}</p>
      {!interaction ? <p className={styles.note}>Exposed — no observed interaction.</p> : null}
      {interaction?.bookingOutcome === 'not_completed' ? (
        <p className={styles.note}>Booked, but the booking did not complete.</p>
      ) : null}
      <ul className={styles.list} aria-hidden="true">
        {rows.map((row) => (
          <li key={row.label} className={styles.row} data-reached={row.reached}>
            <span className={styles.marker}>{row.reached ? '✓' : '—'}</span>
            <span className={styles.label}>{row.label}</span>
          </li>
        ))}
        <li className={styles.row} data-reached={rating !== null}>
          <span className={`${styles.marker} mono`}>{rating !== null ? rating.toFixed(1) : '—'}</span>
          <span className={styles.label}>Rated</span>
        </li>
      </ul>
    </div>
  )
}
