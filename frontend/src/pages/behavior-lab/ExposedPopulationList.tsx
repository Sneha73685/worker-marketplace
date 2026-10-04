import type { BehaviorCandidate } from '../../lib/types'
import { pad } from '../../components/instrument/ExposureLadder'
import styles from './ExposedPopulationList.module.css'

interface ExposedPopulationListProps {
  candidates: BehaviorCandidate[]
  selectedWorkerId: string | null
  onSelectWorker: (workerId: string) => void
}

function terminalTag(candidate: BehaviorCandidate): string {
  const interaction = candidate.interaction
  if (!interaction) return 'no interaction'
  if (interaction.funnelDepth === 4) return interaction.rating !== null ? `completed · rated ${interaction.rating}` : 'completed, no rating'
  if (interaction.funnelDepth === 3) return interaction.bookingOutcome === 'not_completed' ? 'booked, not completed' : 'booked'
  if (interaction.funnelDepth === 2) return 'contacted'
  if (interaction.funnelDepth === 1) return 'viewed'
  return 'impression only'
}

/** The exposed population, selectable one at a time — the entry point
 * into a single worker's observed journey. Exposure rank order, the
 * same order Exposure Observatory's "actual exposure" column already uses. */
export function ExposedPopulationList({ candidates, selectedWorkerId, onSelectWorker }: ExposedPopulationListProps) {
  return (
    <ol className={styles.list}>
      {candidates.map((candidate) => {
        const selected = candidate.workerId === selectedWorkerId
        const tag = terminalTag(candidate)
        return (
          <li key={candidate.workerId}>
            <button
              type="button"
              className={styles.row}
              data-selected={selected}
              onClick={() => onSelectWorker(candidate.workerId)}
              aria-pressed={selected}
              aria-label={`Worker ${candidate.workerId}, exposed at rank ${candidate.exposureRank}, ${tag}`}
            >
              <span className="mono tabular-nums">{pad(candidate.exposureRank)}</span>
              <span className="mono">{candidate.workerId}</span>
              <span className={styles.tag} data-empty={!candidate.interaction}>
                {tag}
              </span>
            </button>
          </li>
        )
      })}
    </ol>
  )
}
