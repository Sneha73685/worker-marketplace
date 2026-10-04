import { ConfidenceInterval } from '../../components/instrument/ConfidenceInterval'
import type { ComparisonEstimator, PolicyComparisonResult } from '../../lib/types'
import styles from './EstimatorStrip.module.css'

interface EstimatorStripProps {
  selected: ComparisonEstimator
  onSelect: (estimator: ComparisonEstimator) => void
  comparisons: Record<ComparisonEstimator, PolicyComparisonResult>
}

const ESTIMATOR_LABEL: Record<ComparisonEstimator, string> = { ips: 'IPS', snips: 'SNIPS', dr: 'DR' }
const ORDER: ComparisonEstimator[] = ['ips', 'snips', 'dr']

/**
 * IPS / SNIPS / DR side by side, each its own point + CI on its OWN
 * scale (never a shared axis — IPS's ~[-1, 21] and SNIPS's [0, 1] would
 * make one or the other unreadable together). Selecting one drives the
 * large BootstrapDistribution instrument below; this strip itself stays
 * compact on purpose ("not three giant equal cards").
 */
export function EstimatorStrip({ selected, onSelect, comparisons }: EstimatorStripProps) {
  return (
    <div className={styles.strip} role="tablist" aria-label="Estimator">
      {ORDER.map((estimator) => {
        const comparison = comparisons[estimator]
        const sig = comparison.significance
        const values = [sig.estimate, sig.confidenceIntervalLow, sig.confidenceIntervalHigh, 0].filter((v) => Number.isFinite(v))
        const lo = values.length ? Math.min(...values) : -1
        const hi = values.length ? Math.max(...values) : 1
        const pad = (hi - lo || 1) * 0.12

        return (
          <button
            key={estimator}
            type="button"
            role="tab"
            aria-selected={estimator === selected}
            className={styles.tab}
            data-active={estimator === selected}
            onClick={() => onSelect(estimator)}
          >
            <span className={styles.name}>{ESTIMATOR_LABEL[estimator]}</span>
            <span className={`${styles.estimate} mono tabular-nums`}>
              {Number.isFinite(sig.estimate) ? (sig.estimate > 0 ? '+' : '') + sig.estimate.toFixed(2) : '—'}
            </span>
            {Number.isFinite(sig.confidenceIntervalLow) && Number.isFinite(sig.confidenceIntervalHigh) ? (
              <ConfidenceInterval
                domainMin={lo - pad}
                domainMax={hi + pad}
                estimate={sig.estimate}
                ciLow={sig.confidenceIntervalLow}
                ciHigh={sig.confidenceIntervalHigh}
                compact
              />
            ) : (
              <span className={styles.undefinedCi}>CI undefined</span>
            )}
          </button>
        )
      })}
    </div>
  )
}
