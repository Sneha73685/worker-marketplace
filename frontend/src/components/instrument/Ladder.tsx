import styles from './Ladder.module.css'

export interface LadderCandidate {
  workerId: string
  rank: number
  score: number
}

interface LadderProps {
  modelId: string
  modelLabel: string
  /** Any order — the ladder sorts by rank itself, so callers never have to. */
  candidates: LadderCandidate[]
  selectedWorkerId: string | null
  onSelectWorker: (workerId: string) => void
  scoreLabel?: string
}

/** Stable id every row gets, so a sibling component (LadderPair) can find
 * a specific row via the DOM without either side hand-rolling a second
 * naming scheme. */
export function ladderRowId(modelId: string, workerId: string): string {
  return `ladder-row-${modelId}-${workerId}`
}

/**
 * A single model's rank ladder — position is the primary encoding, not a
 * badge or a bar. Reusable beyond Ranking Lab: Exposure Observatory will
 * pair this same component against actual-exposure data instead of a
 * second model (model intent vs. actual exposure is the same "two
 * ordered lists of the same pool" shape this component already handles).
 * Worker IDs and scores are always JetBrains Mono; the model identity is
 * IBM Plex Sans — set once in the header, never repeated per row.
 */
export function Ladder({ modelId, modelLabel, candidates, selectedWorkerId, onSelectWorker, scoreLabel = 'Score' }: LadderProps) {
  const rows = [...candidates].sort((a, b) => a.rank - b.rank)
  const maxRank = rows.length

  return (
    <div className={styles.ladder}>
      <div className={styles.header}>
        <span className={styles.modelLabel}>{modelLabel}</span>
        <span className={styles.columnLabels} aria-hidden="true">
          <span className={styles.colRank}>Rank</span>
          <span className={styles.colWorker}>Worker</span>
          <span className={styles.colScore}>{scoreLabel}</span>
        </span>
      </div>
      <ol className={styles.rows}>
        {rows.map((candidate) => {
          const selected = candidate.workerId === selectedWorkerId
          // Rank alone already carries hierarchy; a gentle opacity falloff
          // toward the bottom of the ladder reinforces it without a badge,
          // bar, or color that would compete with the selection treatment.
          const emphasis = maxRank > 1 ? 1 - (0.4 * (candidate.rank - 1)) / (maxRank - 1) : 1
          return (
            <li key={candidate.workerId}>
              <button
                type="button"
                id={ladderRowId(modelId, candidate.workerId)}
                className={styles.row}
                data-selected={selected}
                style={selected ? undefined : { opacity: emphasis }}
                onClick={() => onSelectWorker(candidate.workerId)}
                aria-pressed={selected}
                aria-label={`Worker ${candidate.workerId}, rank ${candidate.rank} of ${maxRank}, ${scoreLabel.toLowerCase()} ${candidate.score.toFixed(3)}, model ${modelLabel}`}
              >
                <svg className={styles.marker} viewBox="0 0 8 8" width="8" height="8" aria-hidden="true">
                  <circle cx="4" cy="4" r="3.3" />
                </svg>
                <span className={`${styles.rank} mono tabular-nums`}>{String(candidate.rank).padStart(2, '0')}</span>
                <span className={`${styles.workerId} mono`}>{candidate.workerId}</span>
                <span className={`${styles.score} mono tabular-nums`}>{candidate.score.toFixed(3)}</span>
              </button>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
