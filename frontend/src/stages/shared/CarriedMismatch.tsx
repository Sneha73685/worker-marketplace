import type { CarriedTask } from '../../state/StageContext'
import styles from './CarriedMismatch.module.css'

interface Props {
  carried: CarriedTask
  stageLabel: string
  nearest: { taskId: string; reason: string } | null
  onUseNearest: () => void
}

/**
 * Shown when a task carried from another stage does not exist in this
 * stage's data. Never silently replaced: the mismatch is stated, and the
 * nearest valid choice is offered — the reviewer decides.
 */
export function CarriedMismatch({ carried, stageLabel, nearest, onUseNearest }: Props) {
  return (
    <div className={styles.box} role="status">
      <p className={styles.title}>
        Task <span className="num">{carried.taskId}</span> ({carried.source}) is not part of {stageLabel}’s fixture.
      </p>
      <p className={styles.body}>
        This stage only has the six authored B0/B1 fixture tasks; the frozen backend serves no exposure or behavior data for live tasks.
      </p>
      {nearest ? (
        <button type="button" className={styles.action} onClick={onUseNearest}>
          Use nearest fixture task <span className="num">{nearest.taskId}</span>
          <span className={styles.reason}> — {nearest.reason}</span>
        </button>
      ) : null}
    </div>
  )
}
