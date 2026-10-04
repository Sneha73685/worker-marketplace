import { MetricReadout } from '../metric-readout/MetricReadout'
import styles from './SupportStrip.module.css'

interface SupportStripProps {
  evaluatedCount: number
  supportedCount: number
  unsupportedCount: number
  rewardUndefinedCount: number
  effectiveSampleSize: number
  maximumWeight: number
}

function formatPct(value: number): string {
  return Number.isNaN(value) ? '—' : `${(value * 100).toFixed(1)}%`
}

function formatNumber(value: number): string {
  return Number.isNaN(value) ? '—' : value.toFixed(2)
}

/**
 * "How much evidence do we actually have?" — shown before any estimator
 * value, not after. Effective sample size is explicitly labeled as an
 * inverse-propensity-weighting diagnostic, never "number of observations."
 */
export function SupportStrip({
  evaluatedCount,
  supportedCount,
  unsupportedCount,
  rewardUndefinedCount,
  effectiveSampleSize,
  maximumWeight,
}: SupportStripProps) {
  const supportRate = evaluatedCount === 0 ? NaN : supportedCount / evaluatedCount

  return (
    <div className={styles.metricsRow}>
      <MetricReadout label="Tasks evaluated" value={evaluatedCount} />
      <MetricReadout label="Target supported" value={supportedCount} />
      <MetricReadout label="Target unsupported" value={unsupportedCount} />
      <MetricReadout label="Reward undefined" value={rewardUndefinedCount} />
      <MetricReadout label="Support rate" value={formatPct(supportRate)} />
      <MetricReadout
        label="Effective sample size"
        value={formatNumber(effectiveSampleSize)}
        detail="under inverse-propensity weighting"
      />
      <MetricReadout label="Max weight" value={formatNumber(maximumWeight)} detail="1 / propensity" />
    </div>
  )
}
