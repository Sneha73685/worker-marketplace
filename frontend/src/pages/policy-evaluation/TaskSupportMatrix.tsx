import type { TaskIPSEstimate } from '../../lib/types'
import styles from './TaskSupportMatrix.module.css'

interface TaskSupportMatrixProps {
  taskEstimates: TaskIPSEstimate[]
}

type RowState = 'supported' | 'unsupported' | 'reward_undefined' | 'no_target'

function rowState(t: TaskIPSEstimate): RowState {
  if (!t.targetAction) return 'no_target'
  if (!t.supported) return 'unsupported'
  if (t.reward === null) return 'reward_undefined'
  return 'supported'
}

const STATE_LABEL: Record<RowState, string> = {
  supported: 'Supported',
  unsupported: 'Unsupported',
  reward_undefined: 'Reward undefined',
  no_target: 'No target',
}

function formatReward(reward: number | null): string {
  if (reward === null) return '—'
  return Number.isInteger(reward) ? String(reward) : reward.toFixed(1)
}

/**
 * Which tasks actually provide evidence for the target action — the
 * evidence base every estimator above is built from. "Logged @ rank 1"
 * repeats the target worker only when it was genuinely the one logged
 * there; a dash means literally that, never "someone else was."
 */
export function TaskSupportMatrix({ taskEstimates }: TaskSupportMatrixProps) {
  return (
    <div className={styles.tableWrap}>
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col">Task</th>
            <th scope="col">Target</th>
            <th scope="col">Logged @ rank 1</th>
            <th scope="col" className={styles.num}>
              Propensity
            </th>
            <th scope="col" className={styles.num}>
              Reward
            </th>
            <th scope="col">State</th>
          </tr>
        </thead>
        <tbody>
          {taskEstimates.map((t) => {
            const state = rowState(t)
            return (
              <tr key={t.taskId}>
                <td className="mono">{t.taskId}</td>
                <td className="mono">{t.targetAction?.workerId ?? '—'}</td>
                <td className="mono">{t.supported ? t.targetAction?.workerId : '—'}</td>
                <td className={`${styles.num} mono tabular-nums`}>{t.propensity !== null ? t.propensity.toFixed(3) : '—'}</td>
                <td className={`${styles.num} mono tabular-nums`}>{formatReward(t.reward)}</td>
                <td>
                  <span className={styles.stateTag} data-state={state}>
                    {STATE_LABEL[state]}
                  </span>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
