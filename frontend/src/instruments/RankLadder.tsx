import { SelectableList } from '../ui/SelectableList'
import { pad } from '../lib/format'
import { ladderRowDomId } from './helpers'
import styles from './RankLadder.module.css'

export interface LadderRow {
  workerId: string
  rank: number
  score: number
}

interface RankLadderProps {
  /** Stable prefix for row DOM ids (connector measurement). */
  ladderId: string
  modelLabel: string
  /** 'primary' = the selected recommender (signal accent on the header rule). */
  role: 'primary' | 'baseline' | 'compared'
  roleLabel: string
  rows: LadderRow[]
  /** Draw the top-N boundary after this rank (null = no boundary). */
  topN: number | null
  selectedWorkerId: string | null
  onSelect: (workerId: string | null) => void
  scoreLabel: string
  scoreDigits?: number
}

/**
 * One model's ranking of a pool — position is the primary encoding. One
 * tab stop (SelectableList): ↑/↓ move, Enter selects, Escape clears.
 * The top-N boundary is a structural rule between rank N and N+1.
 */
export function RankLadder({ ladderId, modelLabel, role, roleLabel, rows, topN, selectedWorkerId, onSelect, scoreLabel, scoreDigits = 3 }: RankLadderProps) {
  const sorted = [...rows].sort((a, b) => a.rank - b.rank)
  const n = sorted.length
  return (
    <div className={styles.ladder} data-role={role}>
      <div className={styles.header}>
        <span className={styles.model}>{modelLabel}</span>
        <span className={styles.role}>{roleLabel}</span>
      </div>
      <div className={styles.columns} aria-hidden="true">
        <span>Rank</span>
        <span>Worker</span>
        <span className={styles.right}>{scoreLabel}</span>
      </div>
      <SelectableList
        label={`${modelLabel} ranking, ${n} candidates`}
        items={sorted}
        getId={(r) => r.workerId}
        getDomId={(r) => ladderRowDomId(ladderId, r.workerId)}
        selectedId={selectedWorkerId}
        onSelect={onSelect}
        getItemLabel={(r) =>
          `${r.workerId}, rank ${r.rank} of ${n}${topN !== null ? (r.rank <= topN ? ', inside top-N' : ', outside top-N') : ''}, ${scoreLabel} ${r.score.toFixed(scoreDigits)}`
        }
        renderBefore={(r) =>
          topN !== null && r.rank === topN + 1 ? (
            <div className={styles.boundary} aria-hidden="true">
              <span>top-N = {topN}</span>
            </div>
          ) : null
        }
        renderItem={(r) => (
          <span className={styles.row} data-outside={topN !== null && r.rank > topN}>
            <span className={styles.rank}>{pad(r.rank)}</span>
            <span className={styles.worker}>{r.workerId}</span>
            <span className={styles.score}>{r.score.toFixed(scoreDigits)}</span>
          </span>
        )}
      />
    </div>
  )
}
