import styles from './TargetPolicyLane.module.css'

interface TargetPolicyLaneProps {
  targetPolicyName: string
  loggingPolicyId: string
  rewardLabel: string
  supportedCount: number
  evaluatedCount: number
}

/**
 * The conceptual relationship this whole screen is built on — not a
 * per-task fact (that's TaskSupportMatrix's job), just the shape of the
 * question: does the target policy's pick match what the logging policy
 * actually showed, and if so, what reward was observed. No Sankey, no
 * animation — three plain nodes and the aggregate support fraction.
 */
export function TargetPolicyLane({ targetPolicyName, loggingPolicyId, rewardLabel, supportedCount, evaluatedCount }: TargetPolicyLaneProps) {
  return (
    <div className={styles.lane}>
      <div className={styles.node}>
        <span className={styles.nodeLabel}>Target policy</span>
        <span className={`${styles.nodeValue} mono`}>{targetPolicyName}</span>
      </div>

      <div className={styles.connector}>
        <span className={styles.arrow} aria-hidden="true">
          →
        </span>
        <span className={styles.connectorLabel}>
          supported <span className="mono tabular-nums">{supportedCount} / {evaluatedCount}</span>
        </span>
      </div>

      <div className={styles.node}>
        <span className={styles.nodeLabel}>Logged action</span>
        <span className={`${styles.nodeValue} mono`}>{loggingPolicyId}</span>
      </div>

      <div className={styles.connector}>
        <span className={styles.arrow} aria-hidden="true">
          →
        </span>
      </div>

      <div className={styles.node}>
        <span className={styles.nodeLabel}>Observed reward</span>
        <span className={`${styles.nodeValue} mono`}>{rewardLabel}</span>
      </div>
    </div>
  )
}
