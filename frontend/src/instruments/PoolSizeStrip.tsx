import { useId, useState } from 'react'
import { ScrollArea } from '../ui/ScrollArea'
import styles from './PoolSizeStrip.module.css'

interface PoolSizeStripProps {
  /** Every task's W(q) size, as served. */
  sizes: number[]
  /** The selected task's size, marked. */
  markedSize: number | null
  /** Size currently used to filter the task table (null = no filter). */
  filterSize: number | null
  onFilter: (size: number | null) => void
}

const BAR_W = 18
const GAP = 4
const H = 140
const PAD_B = 22
const PAD_T = 20

/**
 * Distribution of candidate-pool sizes |W(q)| across every task in the
 * live world — one bar per integer size (a discrete count, never a smoothed
 * density). Height is the exact task count. One tab stop: ←/→ step through
 * sizes, Enter filters the task table to that size, Escape clears.
 */
export function PoolSizeStrip({ sizes, markedSize, filterSize, onFilter }: PoolSizeStripProps) {
  const id = useId()
  const max = Math.max(0, ...sizes)
  const counts = Array.from({ length: max + 1 }, (_, k) => sizes.filter((s) => s === k).length)
  const peak = Math.max(1, ...counts)
  const [cursor, setCursor] = useState<number>(markedSize ?? 0)
  const width = (max + 1) * (BAR_W + GAP) + GAP
  const plotH = H - PAD_B - PAD_T
  const empty = counts[0] ?? 0
  const median = [...sizes].sort((a, b) => a - b)[Math.floor((sizes.length - 1) / 2)]

  const summary = `${sizes.length} tasks. Candidate-pool sizes range from 0 to ${max}; median ${median ?? '—'}. ${empty} task${empty === 1 ? '' : 's'} have an empty pool.`

  return (
    <figure className={styles.figure}>
      <ScrollArea label="Pool-size chart" className={styles.scroll}>
        <svg
          className={styles.svg}
          width={width}
          height={H}
          viewBox={`0 0 ${width} ${H}`}
          role="img"
          aria-labelledby={`${id}-sum`}
          tabIndex={0}
          onKeyDown={(event) => {
            if (event.key === 'ArrowRight') {
              event.preventDefault()
              setCursor((c) => Math.min(max, c + 1))
            } else if (event.key === 'ArrowLeft') {
              event.preventDefault()
              setCursor((c) => Math.max(0, c - 1))
            } else if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault()
              onFilter(filterSize === cursor ? null : cursor)
            } else if (event.key === 'Escape') {
              onFilter(null)
            }
          }}
        >
          <line x1={0} x2={width} y1={H - PAD_B} y2={H - PAD_B} className={styles.axis} />
          {counts.map((count, size) => {
            const x = GAP + size * (BAR_W + GAP)
            const h = count === 0 ? 0 : (count / peak) * plotH
            const isMarked = size === markedSize
            const isFilter = size === filterSize
            const isCursor = size === cursor
            return (
              <g
                key={size}
                className={styles.bin}
                data-marked={isMarked}
                data-filter={isFilter}
                data-cursor={isCursor}
                onClick={() => {
                  setCursor(size)
                  onFilter(isFilter ? null : size)
                }}
              >
                <rect x={x - GAP / 2} y={PAD_T} width={BAR_W + GAP} height={plotH} className={styles.hit} />
                <rect x={x} y={H - PAD_B - h} width={BAR_W} height={h} className={styles.bar} />
                {count > 0 ? (
                  <text x={x + BAR_W / 2} y={H - PAD_B - h - 3} textAnchor="middle" className={styles.count}>
                    {count}
                  </text>
                ) : null}
                {size % 2 === 0 || size === max ? (
                  <text x={x + BAR_W / 2} y={H - 6} textAnchor="middle" className={styles.tick}>
                    {size}
                  </text>
                ) : null}
              </g>
            )
          })}
        </svg>
      </ScrollArea>
      <figcaption id={`${id}-sum`} className={styles.caption}>
        {summary} Bar height = number of tasks with that |W(q)|.
        {markedSize !== null ? ` The selected task’s size (${markedSize}) is outlined.` : ''}
      </figcaption>
      <p className="visually-hidden" role="status" aria-live="polite">
        {`|W(q)| = ${cursor}: ${counts[cursor] ?? 0} task${counts[cursor] === 1 ? '' : 's'}.${filterSize !== null ? ` Task table filtered to size ${filterSize}.` : ''}`}
      </p>
    </figure>
  )
}

