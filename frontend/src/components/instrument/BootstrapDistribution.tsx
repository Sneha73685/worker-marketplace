import { ConfidenceInterval } from './ConfidenceInterval'
import styles from './BootstrapDistribution.module.css'

interface BootstrapDistributionProps {
  /** The FULL bootstrap replicate array the backend algorithm produced —
   * `null` entries are SNIPS's individually-undefined (NaN) replicates.
   * Binned for rendering, but every finite value here is real backend
   * output, never a fabricated/smoothed shape. */
  replicates: (number | null)[]
  estimate: number
  ciLow: number
  ciHigh: number
  confidenceLevel: number
  nBootstrap: number
  nanReplicateCount: number
  metricLabel: string
  policyALabel: string
  policyBLabel: string
}

const BIN_COUNT = 44

function computeBins(values: number[], domainMin: number, domainMax: number): number[] {
  const bins = new Array(BIN_COUNT).fill(0)
  const span = domainMax - domainMin || 1
  for (const v of values) {
    const idx = Math.min(BIN_COUNT - 1, Math.max(0, Math.floor(((v - domainMin) / span) * BIN_COUNT)))
    bins[idx] += 1
  }
  return bins
}

/**
 * The primary Statistical Inference visual — a paired-task bootstrap
 * replicate distribution, never a KPI card. Every replicate plotted is
 * real backend output (see lib/mock-data/significance.ts): binned into a
 * fixed number of columns for legibility at 2,000 points, never smoothed
 * into an invented density curve. The zero reference line
 * (--color-structural), confidence bracket (--color-uncertainty) and
 * point estimate (--color-signal) share one domain with the histogram so
 * their horizontal positions are directly comparable.
 */
export function BootstrapDistribution({
  replicates,
  estimate,
  ciLow,
  ciHigh,
  confidenceLevel,
  nBootstrap,
  nanReplicateCount,
  metricLabel,
  policyALabel,
  policyBLabel,
}: BootstrapDistributionProps) {
  const valid = replicates.filter((r): r is number => r !== null && Number.isFinite(r))

  if (valid.length === 0) {
    return (
      <p className={styles.empty}>
        Every bootstrap replicate was undefined for {metricLabel} — no distribution to draw (see the NaN-replicate note below).
      </p>
    )
  }

  const rawMin = Math.min(...valid, ciLow, estimate, 0)
  const rawMax = Math.max(...valid, ciHigh, estimate, 0)
  const span = rawMax - rawMin || 1
  const pad = span * 0.06
  const domainMin = rawMin - pad
  const domainMax = rawMax + pad

  const bins = computeBins(valid, domainMin, domainMax)
  const maxCount = Math.max(...bins, 1)
  const zeroInDomain = domainMin <= 0 && 0 <= domainMax
  const zeroPct = ((0 - domainMin) / (domainMax - domainMin)) * 100

  const spansZero = ciLow <= 0 && 0 <= ciHigh
  const zeroSentence = spansZero
    ? 'The bootstrap interval spans zero.'
    : ciLow > 0
      ? 'The point estimate lies above zero — the bootstrap interval does not include zero.'
      : 'The point estimate lies below zero — the bootstrap interval does not include zero.'

  const confidencePct = Math.round(confidenceLevel * 100)
  const summarySentence =
    `${metricLabel} policy difference, ${policyALabel} minus ${policyBLabel}: point estimate ${estimate.toFixed(3)}. ` +
    `${confidencePct} percent percentile bootstrap interval from ${ciLow.toFixed(3)} to ${ciHigh.toFixed(3)}, ` +
    `from ${valid.length} of ${nBootstrap} bootstrap replicates` +
    (nanReplicateCount > 0 ? ` (${nanReplicateCount} replicate${nanReplicateCount === 1 ? '' : 's'} undefined and excluded)` : '') +
    `. ${spansZero ? 'Zero lies inside the interval.' : 'Zero lies outside the interval.'}`

  return (
    <div className={styles.wrap}>
      <div className={styles.field}>
        {zeroInDomain ? <span className={styles.zeroLine} style={{ left: `${zeroPct}%` }} aria-hidden="true" /> : null}
        <div className={styles.histogram} aria-hidden="true">
          {bins.map((count, i) => (
            <span
              key={i}
              className={styles.bar}
              style={{
                left: `${(i / BIN_COUNT) * 100}%`,
                width: `${100 / BIN_COUNT}%`,
                height: count === 0 ? 0 : `${Math.max(6, (count / maxCount) * 100)}%`,
              }}
            />
          ))}
        </div>
      </div>

      <div className={styles.baseline}>
        <ConfidenceInterval domainMin={domainMin} domainMax={domainMax} estimate={estimate} ciLow={ciLow} ciHigh={ciHigh} />
      </div>

      <div className={styles.axis} aria-hidden="true">
        <span className="mono">{domainMin.toFixed(2)}</span>
        {zeroInDomain ? <span className={styles.axisZero}>0</span> : null}
        <span className="mono">{domainMax.toFixed(2)}</span>
      </div>

      <p className={styles.summary}>{summarySentence}</p>
      <p className={styles.zeroNote}>{zeroSentence}</p>
      {nanReplicateCount > 0 ? (
        <p className={styles.nanNote}>
          {nanReplicateCount} of {nBootstrap} replicates ({((nanReplicateCount / nBootstrap) * 100).toFixed(1)}%) had a zero resampled
          weight for one policy and are undefined — excluded from the interval above, never coerced to zero.
        </p>
      ) : null}
    </div>
  )
}
