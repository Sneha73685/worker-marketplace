import { Link } from 'react-router-dom'
import { neighbours } from '../app/stages'
import { useStageHref } from '../state/useStageHref'
import styles from './StageStepper.module.css'

/**
 * Previous / next along the canonical chain — a labelled group, not a
 * second navigation landmark (the pipeline rail is the one <nav>). Links
 * restore each stage's remembered state, like the rail.
 */
export function StageStepper({ stageId, compact = false }: { stageId: string; compact?: boolean }) {
  const { prev, next } = neighbours(stageId)
  const hrefFor = useStageHref()
  return (
    <div className={styles.stepper} role="group" aria-label="Pipeline step" data-compact={compact}>
      {prev ? (
        <Link to={hrefFor(prev)} className={styles.step} rel="prev">
          <span aria-hidden="true">←</span>
          <span className={styles.stepText}>
            <span className={styles.stepIndex}>{prev.index}</span> {prev.label}
          </span>
          <span className="visually-hidden">, previous stage{compact ? `: ${prev.label}` : ''}</span>
        </Link>
      ) : (
        <span />
      )}
      {next ? (
        <Link to={hrefFor(next)} className={styles.step} rel="next">
          <span className={styles.stepText}>
            <span className={styles.stepIndex}>{next.index}</span> {next.label}
          </span>
          <span className="visually-hidden">, next stage{compact ? `: ${next.label}` : ''}</span>
          <span aria-hidden="true">→</span>
        </Link>
      ) : (
        <span />
      )}
    </div>
  )
}
