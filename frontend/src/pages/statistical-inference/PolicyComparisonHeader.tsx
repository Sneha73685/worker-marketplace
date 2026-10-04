import { ReadoutStrip } from '../../components/instrument/ReadoutStrip'
import type { ReadoutField } from '../../components/instrument/ReadoutStrip'
import styles from './PolicyComparisonHeader.module.css'

interface PolicyComparisonHeaderProps {
  policyAName: string
  policyBName: string
  loggingPolicyId: string
  rewardLabel: string
  onSwap: () => void
}

/**
 * The comparison identity header — two TARGET policies (never "treatment"
 * / "control", never the logging policy) separated by a literal Δ, with
 * an explicit swap control rather than two independent selectors: only
 * two target policies exist this milestone (B0, B1), so a swap button
 * makes an invalid "A vs A" selection structurally impossible instead of
 * something the UI has to validate against.
 */
export function PolicyComparisonHeader({ policyAName, policyBName, loggingPolicyId, rewardLabel, onSwap }: PolicyComparisonHeaderProps) {
  const fields: ReadoutField[] = [
    { label: 'Logging policy', value: loggingPolicyId },
    { label: 'Reward', value: rewardLabel },
  ]

  return (
    <div className={styles.wrap}>
      <div className={styles.comparisonRow}>
        <div className={styles.policyBlock} data-role="a">
          <span className={styles.policyLabel}>Policy A</span>
          <span className={`${styles.policyName} mono`}>{policyAName}</span>
        </div>

        <div className={styles.deltaColumn}>
          <span className={styles.delta} aria-hidden="true">
            Δ
          </span>
          <button type="button" className={styles.swapButton} onClick={onSwap}>
            Swap A ↔ B
          </button>
        </div>

        <div className={styles.policyBlock} data-role="b">
          <span className={styles.policyLabel}>Policy B</span>
          <span className={`${styles.policyName} mono`}>{policyBName}</span>
        </div>
      </div>

      <p className={styles.equation}>
        Δ = Policy A <span className="mono">({policyAName})</span> − Policy B <span className="mono">({policyBName})</span>
      </p>

      <ReadoutStrip fields={fields} aria-label="Comparison configuration" />
    </div>
  )
}
