import { useId } from 'react'
import { niceTicks } from './ticks'
import { ScrollArea } from '../ui/ScrollArea'
import styles from './EstimateScale.module.css'

export interface EstimateRow {
  key: string
  label: string
  /** null = not available (reason shown instead of a mark — never a fabricated 0). */
  value: number | null
  unavailableReason?: string
}

interface EstimateScaleProps {
  estimates: EstimateRow[]
  /** Observed logged behavior — a different quantity, drawn as a reference, never as an estimate. */
  observed: { label: string; value: number } | null
  /** The estimand's natural range, shaded. Marks outside it are shown at their true position. */
  naturalRange: [number, number]
}

const W = 680
const LABEL_W = 132
const VALUE_W = 72
const ROW = 34
const TOP = 12

/**
 * IPS, SNIPS and DR as series on ONE shared estimate axis — one row each,
 * so values never overlap and are directly comparable — with the observed
 * logged rate below a divider as a hollow reference mark (a different
 * question, not a fourth estimator). The domain covers the natural range
 * and every actual value; nothing is clipped or rescaled.
 */
export function EstimateScale({ estimates, observed, naturalRange }: EstimateScaleProps) {
  const id = useId()
  const values = [...estimates.map((e) => e.value), observed?.value ?? null].filter((v): v is number => v !== null && Number.isFinite(v))
  const lo = Math.min(naturalRange[0], ...values)
  const hi = Math.max(naturalRange[1], ...values)
  const pad = (hi - lo || 1) * 0.06
  const d0 = lo - pad
  const d1 = hi + pad
  const plotX0 = LABEL_W
  const plotX1 = W - VALUE_W
  const x = (v: number) => plotX0 + ((v - d0) / (d1 - d0)) * (plotX1 - plotX0)
  const rows = estimates.length
  const dividerY = TOP + rows * ROW + 6
  const obsY = dividerY + 22
  const axisY = (observed ? obsY + 18 : dividerY) + 4
  const H = axisY + 28
  const ticks = niceTicks(d0, d1)
  const outside = estimates.filter((e) => e.value !== null && (e.value < naturalRange[0] || e.value > naturalRange[1]))

  const summary =
    estimates.map((e) => `${e.label} ${e.value === null ? 'unavailable' : e.value.toFixed(3)}`).join('; ') +
    (observed ? `. ${observed.label} ${observed.value.toFixed(3)} (observed, not an estimate)` : '') +
    `. Natural range ${naturalRange[0]} to ${naturalRange[1]}.` +
    (outside.length ? ` ${outside.map((e) => e.label).join(', ')} fall${outside.length === 1 ? 's' : ''} outside the natural range — shown at the true position.` : '')

  return (
    <figure className={styles.figure}>
      <ScrollArea label="Estimate scale" className={styles.scroll}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={`${id}-sum`} className={styles.svg}>
          <rect x={x(naturalRange[0])} y={TOP - 6} width={x(naturalRange[1]) - x(naturalRange[0])} height={axisY - TOP + 6} className={styles.band} />
          {ticks.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={TOP - 6} y2={axisY} className={styles.grid} />
              <text x={x(t)} y={axisY + 16} textAnchor="middle" className={styles.tick}>
                {Math.abs(t) < 1e-9 ? '0' : t}
              </text>
            </g>
          ))}
          <line x1={plotX0} x2={plotX1} y1={axisY} y2={axisY} className={styles.axis} />
          {estimates.map((e, i) => {
            const y = TOP + i * ROW + ROW / 2
            return (
              <g key={e.key}>
                <text x={0} y={y + 4} className={styles.rowLabel}>
                  {e.label}
                </text>
                <line x1={plotX0} x2={plotX1} y1={y} y2={y} className={styles.rowLine} />
                {e.value !== null && Number.isFinite(e.value) ? (
                  <>
                    <circle cx={x(e.value)} cy={y} r={6} className={styles.mark} />
                    <text x={W} y={y + 4} textAnchor="end" className={styles.value}>
                      {e.value.toFixed(3)}
                    </text>
                  </>
                ) : (
                  <text x={plotX0 + 8} y={y + 4} className={styles.unavailable}>
                    unavailable{e.unavailableReason ? ` — ${e.unavailableReason}` : ''}
                  </text>
                )}
              </g>
            )
          })}
          {observed ? (
            <g>
              <line x1={0} x2={W} y1={dividerY} y2={dividerY} className={styles.divider} />
              <text x={0} y={obsY + 4} className={styles.obsLabel}>
                Observed
              </text>
              <line x1={plotX0} x2={plotX1} y1={obsY} y2={obsY} className={styles.rowLine} />
              <rect x={x(observed.value) - 5} y={obsY - 5} width={10} height={10} transform={`rotate(45 ${x(observed.value)} ${obsY})`} className={styles.obsMark} />
              <text x={W} y={obsY + 4} textAnchor="end" className={styles.value}>
                {observed.value.toFixed(3)}
              </text>
            </g>
          ) : null}
        </svg>
      </ScrollArea>
      <figcaption id={`${id}-sum`} className={styles.caption}>
        {summary} Shaded band = natural range; filled circles = estimates of the target policy’s value; hollow diamond = observed logged behavior.
      </figcaption>
    </figure>
  )
}
