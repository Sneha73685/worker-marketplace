import type { ExperimentRun } from '../../lib/types'
import styles from './RunTicker.module.css'

interface RunTickerProps {
  runs: ExperimentRun[]
  selectedRunId: string
  onSelectRun: (runId: string) => void
}

/**
 * A laboratory run log, not an admin table — one row per real
 * `run_single(world_seed=..., model_config=...)` invocation. World seed is
 * the most prominent field on the row (reproducibility is the point); mean
 * test score is explicitly NOT bar-encoded, because b0's and b1's raw
 * score scales are not commensurable and a shared bar length would imply
 * a comparison that doesn't hold (see lib/mock-data/experimentLab.ts).
 */
export function RunTicker({ runs, selectedRunId, onSelectRun }: RunTickerProps) {
  return (
    <ol className={styles.ticker} aria-label="Experiment runs">
      {runs.map((run) => {
        const selected = run.runId === selectedRunId
        return (
          <li key={run.runId}>
            <button
              type="button"
              className={styles.row}
              data-selected={selected}
              aria-pressed={selected}
              aria-label={`${run.runId}. World seed ${run.worldSeed}. Model ${run.modelType.toUpperCase()}, model seed ${run.modelSeed}. Status ${run.status}. Mean test candidate pool size ${run.meanTestCandidatePoolSize.toFixed(2)}. Mean test score ${run.meanTestScore.toFixed(3)}.`}
              onClick={() => onSelectRun(run.runId)}
            >
              <span className={`${styles.runId} mono`}>{run.runId}</span>
              <span className={styles.seedBlock}>
                <span className={styles.seedLabel}>W</span>
                <span className={`${styles.seedValue} mono tabular-nums`}>{run.worldSeed}</span>
              </span>
              <span className={styles.seedBlock}>
                <span className={styles.seedLabel}>M</span>
                <span className={`${styles.seedValue} mono tabular-nums`}>{run.modelSeed}</span>
              </span>
              <span className={`${styles.modelTag} mono`} data-model={run.modelType}>
                {run.modelType.toUpperCase()}
              </span>
              <span className={styles.status}>
                <span className={styles.statusGlyph} aria-hidden="true" />
                completed
              </span>
              <span className={styles.metric}>
                <span className={`${styles.metricValue} mono tabular-nums`}>{run.meanTestCandidatePoolSize.toFixed(2)}</span>
                <span className={styles.metricLabel}>pool/task</span>
              </span>
              <span className={styles.metric}>
                <span className={`${styles.metricValue} mono tabular-nums`}>
                  {run.meanTestScore > 0 ? '+' : ''}
                  {run.meanTestScore.toFixed(3)}
                </span>
                <span className={styles.metricLabel}>mean score</span>
              </span>
            </button>
          </li>
        )
      })}
    </ol>
  )
}
