import type { PipelineStage } from '../../lib/types'
import { StatusMarker } from '../instrument/StatusMarker'
import styles from './StatusList.module.css'

interface StatusListProps {
  stages: PipelineStage[]
}

/**
 * A readiness instrument for the research pipeline, not a progress bar —
 * there is no fabricated "% complete" figure, only a plain count and a
 * per-module readout. Status is never conveyed by color alone: each row
 * pairs StatusMarker's shape (filled vs. dashed outline) with its own
 * text, and the summary line restates the same count in words.
 */
export function StatusList({ stages }: StatusListProps) {
  const implementedCount = stages.filter((stage) => stage.status === 'implemented').length

  return (
    <div>
      <p className={`${styles.summary} mono tabular-nums`}>
        {implementedCount} / {stages.length} modules implemented
      </p>
      <ul className={styles.list}>
        {stages.map((stage) => (
          <li className={styles.row} key={stage.id}>
            <span className={styles.label}>
              {stage.label}
              {stage.note ? <span className={styles.note}> — {stage.note}</span> : null}
            </span>
            <StatusMarker status={stage.status} />
          </li>
        ))}
      </ul>
    </div>
  )
}
