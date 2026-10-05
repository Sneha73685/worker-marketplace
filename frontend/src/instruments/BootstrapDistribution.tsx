import { useId } from 'react'
import { niceTicks } from './ticks'
import { BIN_COUNT, binReplicates, bootstrapDomain } from './helpers'
import { ScrollArea } from '../ui/ScrollArea'
import styles from './BootstrapDistribution.module.css'

interface Props {
  replicates: (number | null)[]
  estimate: number
  ciLow: number
  ciHigh: number
  confidenceLevel: number
  nBootstrap: number
  nanReplicateCount: number
  metricLabel: string
  aLabel: string
  bLabel: string
}

const W = 720
const H = 260
const PX = 12
const TOP = 12
const HIST_H = 150
const CI_Y = TOP + HIST_H + 26
const AXIS_Y = CI_Y + 24

/**
 * The paired task-level bootstrap replicate distribution of Δ = A − B.
 * Bar height is exactly proportional to the replicate count (a non-empty
 * bin narrower than 1px is drawn at 1px so it is not invisible — no other
 * minimum). Zero line, confidence bracket and point estimate share one
 * axis. Never smoothed, never "significant", never a p-value.
 */
export function BootstrapDistribution({ replicates, estimate, ciLow, ciHigh, confidenceLevel, nBootstrap, nanReplicateCount, metricLabel, aLabel, bLabel }: Props) {
  const id = useId()
  const valid = replicates.filter((r): r is number => r !== null && Number.isFinite(r))
  if (valid.length === 0) {
    return <p className={styles.empty}>Every bootstrap replicate was undefined for {metricLabel} — there is no distribution to draw.</p>
  }
  const [d0, d1] = bootstrapDomain(valid, estimate, ciLow, ciHigh)
  const bins = binReplicates(valid, d0, d1)
  const peak = Math.max(1, ...bins.map((b) => b.count))
  const x = (v: number) => PX + ((v - d0) / (d1 - d0)) * (W - PX * 2)
  const bw = (W - PX * 2) / BIN_COUNT
  const ticks = niceTicks(d0, d1)
  const spansZero = ciLow <= 0 && 0 <= ciHigh
  const cl = Math.round(confidenceLevel * 100)
  const summary =
    `${metricLabel} Δ, ${aLabel} − ${bLabel}: point estimate ${estimate.toFixed(3)}; ${cl}% percentile bootstrap interval ${ciLow.toFixed(3)} to ${ciHigh.toFixed(3)}, ` +
    `from ${valid.length} of ${nBootstrap} replicates${nanReplicateCount ? ` (${nanReplicateCount} undefined, excluded)` : ''}. ` +
    (spansZero ? 'The interval spans zero.' : ciLow > 0 ? 'The interval lies above zero.' : 'The interval lies below zero.')

  return (
    <figure className={styles.figure}>
      <ScrollArea label="Bootstrap distribution" className={styles.scroll}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={`${id}-sum`} className={styles.svg}>
          {ticks.map((t) => (
            <line key={`g${t}`} x1={x(t)} x2={x(t)} y1={TOP} y2={AXIS_Y} className={styles.grid} />
          ))}
          {bins.map((b, i) =>
            b.count > 0 ? (
              <rect key={i} x={PX + i * bw + 0.5} width={Math.max(1, bw - 1)} y={TOP + HIST_H - Math.max(1, (b.count / peak) * HIST_H)} height={Math.max(1, (b.count / peak) * HIST_H)} className={styles.bar} />
            ) : null,
          )}
          <line x1={PX} x2={W - PX} y1={TOP + HIST_H} y2={TOP + HIST_H} className={styles.base} />
          {d0 <= 0 && 0 <= d1 ? (
            <g>
              <line x1={x(0)} x2={x(0)} y1={TOP - 4} y2={AXIS_Y} className={styles.zero} />
              <text x={x(0) + 4} y={TOP + 8} className={styles.zeroLabel}>
                Δ = 0
              </text>
            </g>
          ) : null}
          {/* confidence bracket + point estimate */}
          <line x1={x(ciLow)} x2={x(ciHigh)} y1={CI_Y} y2={CI_Y} className={styles.ci} />
          <line x1={x(ciLow)} x2={x(ciLow)} y1={CI_Y - 7} y2={CI_Y + 7} className={styles.ci} />
          <line x1={x(ciHigh)} x2={x(ciHigh)} y1={CI_Y - 7} y2={CI_Y + 7} className={styles.ci} />
          <circle cx={x(estimate)} cy={CI_Y} r={5} className={styles.point} />
          <text x={x(ciLow)} y={CI_Y - 11} textAnchor={x(ciHigh) - x(ciLow) < 70 ? 'end' : 'middle'} className={styles.ciLabel}>
            {ciLow.toFixed(2)}
          </text>
          <text x={x(ciHigh)} y={CI_Y - 11} textAnchor={x(ciHigh) - x(ciLow) < 70 ? 'start' : 'middle'} className={styles.ciLabel}>
            {ciHigh.toFixed(2)}
          </text>
          <line x1={PX} x2={W - PX} y1={AXIS_Y} y2={AXIS_Y} className={styles.axis} />
          {ticks.map((t) => (
            <text key={`t${t}`} x={x(t)} y={AXIS_Y + 16} textAnchor="middle" className={styles.tick}>
              {t}
            </text>
          ))}
        </svg>
      </ScrollArea>
      <figcaption className={styles.caption}>
        <span id={`${id}-sum`}>{summary}</span>{' '}
        <span className={styles.key}>Bars: replicate counts in {BIN_COUNT} equal bins. Bracket: {cl}% interval. Dot: point estimate.</span>
        {nanReplicateCount > 0 ? (
          <span className={styles.nan}>
            {' '}
            {nanReplicateCount} of {nBootstrap} replicates ({((nanReplicateCount / nBootstrap) * 100).toFixed(1)}%) had a zero resampled weight for one policy and are undefined — excluded, never coerced to zero.
          </span>
        ) : null}
      </figcaption>
    </figure>
  )
}
