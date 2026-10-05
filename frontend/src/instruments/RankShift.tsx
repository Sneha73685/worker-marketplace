import { useId, useState } from 'react'
import { ScrollArea } from '../ui/ScrollArea'
import styles from './RankShift.module.css'

export interface ShiftRow {
  workerId: string
  /** Rank under the left (primary) model. */
  a: number
  /** Rank under the right (baseline) model. */
  b: number
}

interface RankShiftProps {
  rows: ShiftRow[]
  aLabel: string
  bLabel: string
  topN: number | null
  selectedWorkerId: string | null
  onSelect: (workerId: string | null) => void
  /** Drawing width in px (labels stay 12px at any width). */
  width?: number
}

const ROW = 18
const PAD_Y = 28
const LEFT_X = 132
const RIGHT_X_FROM_END = 132

/**
 * Rank-shift (slope) view of the WHOLE pool: every worker's rank under the
 * primary model (left axis) joined to its rank under the baseline (right
 * axis). Shows at once what the ladders only show one worker at a time.
 *
 * Keyboard: the chart is one tab stop; ↑/↓ step through workers in
 * left-axis order and select them (announced), Escape clears. Clicking a
 * line selects it. The exact values live in the stage's table view.
 */
export function RankShift({ rows, aLabel, bLabel, topN, selectedWorkerId, onSelect, width: WIDTH = 640 }: RankShiftProps) {
  const id = useId()
  const [focused, setFocused] = useState(false)
  const n = rows.length
  const height = PAD_Y * 2 + Math.max(0, n - 1) * ROW
  const rightX = WIDTH - RIGHT_X_FROM_END
  const y = (rank: number) => PAD_Y + (rank - 1) * ROW
  const byA = [...rows].sort((p, q) => p.a - q.a)
  const selected = rows.find((r) => r.workerId === selectedWorkerId) ?? null

  const bothTop = topN === null ? 0 : rows.filter((r) => r.a <= topN && r.b <= topN).length
  const enter = topN === null ? 0 : rows.filter((r) => r.a <= topN && r.b > topN).length
  const meanShift = n ? rows.reduce((s, r) => s + Math.abs(r.a - r.b), 0) / n : NaN
  const summary =
    `${n} candidates ranked by ${aLabel} (left) and ${bLabel} (right). ` +
    (topN !== null
      ? `${bothTop} ${bothTop === 1 ? 'is' : 'are'} inside the top ${topN} under both models; ${enter} ${enter === 1 ? 'enters' : 'enter'} ${aLabel}'s top ${topN} from outside ${bLabel}'s. `
      : '') +
    `Mean absolute rank shift ${Number.isFinite(meanShift) ? meanShift.toFixed(1) : '—'} positions.`

  function step(delta: number) {
    if (!byA.length) return
    const index = selected ? byA.findIndex((r) => r.workerId === selected.workerId) : -1
    const next = byA[Math.min(byA.length - 1, Math.max(0, index + delta))]
    onSelect(next.workerId)
  }

  return (
    <figure className={styles.figure}>
      <ScrollArea label="Rank-shift chart" className={styles.scroll}>
        <svg
          className={styles.svg}
          viewBox={`0 0 ${WIDTH} ${height}`}
          width={WIDTH}
          height={height}
          role="img"
          aria-labelledby={`${id}-summary`}
          tabIndex={0}
          data-focused={focused}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={(event) => {
            if (event.key === 'ArrowDown') {
              event.preventDefault()
              step(1)
            } else if (event.key === 'ArrowUp') {
              event.preventDefault()
              step(-1)
            } else if (event.key === 'Escape') {
              onSelect(null)
            }
          }}
        >
          <text x={LEFT_X} y={14} className={styles.axisTitle} textAnchor="middle">
            {aLabel}
          </text>
          <text x={rightX} y={14} className={styles.axisTitle} textAnchor="middle">
            {bLabel}
          </text>
          <line x1={LEFT_X} x2={LEFT_X} y1={PAD_Y - 6} y2={height - PAD_Y + 6} className={styles.axis} />
          <line x1={rightX} x2={rightX} y1={PAD_Y - 6} y2={height - PAD_Y + 6} className={styles.axis} />
          {topN !== null && topN < n ? (
            <g>
              <line x1={LEFT_X - 40} x2={rightX + 40} y1={y(topN) + ROW / 2} y2={y(topN) + ROW / 2} className={styles.boundary} />
              <text x={rightX + 44} y={y(topN) + ROW / 2 + 4} className={styles.boundaryLabel}>
                top-N {topN}
              </text>
            </g>
          ) : null}
          {rows.map((r) => {
            const isSel = r.workerId === selectedWorkerId
            return (
              <g key={r.workerId} className={styles.worker} data-selected={isSel} onClick={() => onSelect(isSel ? null : r.workerId)}>
                <line x1={LEFT_X} y1={y(r.a)} x2={rightX} y2={y(r.b)} className={styles.hit} />
                <line x1={LEFT_X} y1={y(r.a)} x2={rightX} y2={y(r.b)} className={styles.slope} />
                <circle cx={LEFT_X} cy={y(r.a)} r={isSel ? 3.5 : 2.5} className={styles.dotA} />
                <circle cx={rightX} cy={y(r.b)} r={isSel ? 3.5 : 2.5} className={styles.dotB} />
                <text x={LEFT_X - 10} y={y(r.a) + 4} textAnchor="end" className={styles.label}>
                  {String(r.a).padStart(2, '0')} {r.workerId}
                </text>
                <text x={rightX + 10} y={y(r.b) + 4} className={styles.label}>
                  {String(r.b).padStart(2, '0')}
                </text>
              </g>
            )
          })}
        </svg>
      </ScrollArea>
      <figcaption className={styles.caption} id={`${id}-summary`}>
        {summary}
      </figcaption>
      <p className="visually-hidden" role="status" aria-live="polite">
        {focused && selected ? `${selected.workerId}: rank ${selected.a} under ${aLabel}, rank ${selected.b} under ${bLabel}.` : ''}
      </p>
    </figure>
  )
}
