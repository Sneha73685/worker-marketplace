import { useId } from 'react'
import { minMedianMax } from '../lib/derive'
import { ScrollArea } from '../ui/ScrollArea'
import styles from './PropensityDots.module.css'

export interface PropensityPoint {
  id: string
  value: number
}

const W = 640
const PAD_X = 16
const DOT = 7
const ROW_H = 9

/**
 * Logged propensities π(w,r|q) as the actual points on their natural
 * [0, 1] support, with min / median / max marked — what a handful of
 * values can honestly support (never labeled as percentiles). Uncertainty
 * accent throughout: propensity is a probability/support dimension.
 */
export function PropensityDots({ points, highlightId, populationLabel }: { points: PropensityPoint[]; highlightId?: string | null; populationLabel: string }) {
  const id = useId()
  if (points.length === 0) return <p className={styles.empty}>No exposed candidates in this population — no logged propensity to show.</p>
  const x = (v: number) => PAD_X + Math.max(0, Math.min(1, v)) * (W - PAD_X * 2)
  // Deterministic stacking: a dot that would overlap one already placed in
  // its row moves up a row. Position on the axis is never altered.
  const sorted = [...points].sort((a, b) => a.value - b.value)
  const rowsEnd: number[] = []
  const placed = sorted.map((p) => {
    const cx = x(p.value)
    let row = rowsEnd.findIndex((end) => cx - end >= DOT + 1)
    if (row === -1) {
      row = rowsEnd.length
      rowsEnd.push(cx)
    } else rowsEnd[row] = cx
    return { ...p, cx, row }
  })
  const rows = Math.max(1, rowsEnd.length)
  const axisY = 22 + rows * ROW_H
  const H = axisY + 72
  const s = minMedianMax(points.map((p) => p.value))
  const marks = [
    { k: 'min', v: s.min },
    { k: 'median', v: s.median },
    { k: 'max', v: s.max },
  ]
  return (
    <figure className={styles.figure}>
      <ScrollArea label={`Propensity chart, ${populationLabel}`} className={styles.scroll}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={`${id}-cap`} className={styles.svg}>
          <line x1={PAD_X} x2={W - PAD_X} y1={axisY} y2={axisY} className={styles.axis} />
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={axisY} y2={axisY + 4} className={styles.axis} />
              <text x={x(t)} y={axisY + 16} textAnchor="middle" className={styles.tick}>
                {t}
              </text>
            </g>
          ))}
          {placed.map((p) => (
            <circle key={p.id} cx={p.cx} cy={axisY - 8 - p.row * ROW_H} r={p.id === highlightId ? 5 : DOT / 2} className={styles.dot} data-highlight={p.id === highlightId} />
          ))}
          {marks.map((m, i) => (
            <g key={m.k}>
              {/* one label row per mark, so close values never collide */}
              <line x1={x(m.v)} x2={x(m.v)} y1={axisY + 20} y2={axisY + 26 + i * 14} className={styles.mark} />
              <text
                x={x(m.v) > W - 120 ? x(m.v) - 4 : x(m.v) + 4}
                y={axisY + 36 + i * 14}
                textAnchor={x(m.v) > W - 120 ? 'end' : 'start'}
                className={styles.markLabel}
              >
                {m.k}
              </text>
            </g>
          ))}
        </svg>
      </ScrollArea>
      <figcaption id={`${id}-cap`} className={styles.caption}>
        {populationLabel}: {s.n} logged propensit{s.n === 1 ? 'y' : 'ies'} on [0, 1] — min {s.min.toFixed(3)}, median {s.median.toFixed(3)}, max {s.max.toFixed(3)}. Every dot is one exposed candidate.
      </figcaption>
    </figure>
  )
}
