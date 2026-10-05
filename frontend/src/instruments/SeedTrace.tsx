import { niceTicks } from './ticks'
import styles from './SeedTrace.module.css'

export interface TraceSeries {
  key: string
  title: string
  /** e.g. "own raw scale — not comparable with B1" */
  scaleNote: string
  points: { seed: number; value: number }[]
  digits: number
}

const W = 260
const H = 150
const L = 44
const R = 16
const T = 22
const B = 28

/**
 * World seed → observed metric as small multiples: every series on its
 * OWN y-scale, because B0's and B1's raw scores are not commensurable and
 * a shared axis would imply a comparison that does not hold. Seeds are the
 * x-axis; the selected run's seed is ringed. With only 2–3 ticks per
 * chart, every plotted point is labelled with its exact value.
 */
export function SeedTrace({ series, seeds, selectedSeed, layout = 'wrap' }: { series: TraceSeries[]; seeds: number[]; selectedSeed: number | null; layout?: 'wrap' | 'stack' }) {
  return (
    <div className={styles.grid} data-layout={layout}>
      {series.map((s) => {
        const vals = s.points.map((p) => p.value)
        const lo = Math.min(...vals)
        const hi = Math.max(...vals)
        const pad = (hi - lo || Math.abs(hi) || 1) * 0.25
        const y0 = lo - pad
        const y1 = hi + pad
        const x = (seed: number) => L + (seeds.indexOf(seed) / Math.max(1, seeds.length - 1)) * (W - L - R)
        const y = (v: number) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B)
        const ticks = niceTicks(y0, y1, 3)
        const path = s.points.map((p, i) => `${i ? 'L' : 'M'}${x(p.seed)},${y(p.value)}`).join(' ')
        return (
          <figure key={s.key} className={styles.cell}>
            <figcaption className={styles.title}>
              {s.title}
              <span className={styles.note}>{s.scaleNote}</span>
            </figcaption>
            <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${s.title}: ${s.points.map((p) => `seed ${p.seed} ${p.value.toFixed(s.digits)}`).join(', ')}`} className={styles.svg}>
              {ticks.map((t) => (
                <g key={t}>
                  <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className={styles.gridline} />
                  <text x={L - 6} y={y(t) + 4} textAnchor="end" className={styles.tick}>
                    {t}
                  </text>
                </g>
              ))}
              <path d={path} className={styles.line} />
              {s.points.map((p) => (
                <g key={p.seed}>
                  {p.seed === selectedSeed ? <circle cx={x(p.seed)} cy={y(p.value)} r={7} className={styles.ring} /> : null}
                  <circle cx={x(p.seed)} cy={y(p.value)} r={3.5} className={styles.dot} />
                  <text
                    x={x(p.seed)}
                    y={y(p.value) - 9}
                    textAnchor={p.seed === seeds[0] ? 'start' : p.seed === seeds[seeds.length - 1] ? 'end' : 'middle'}
                    className={styles.value}
                  >
                    {p.value.toFixed(s.digits)}
                  </text>
                </g>
              ))}
              {seeds.map((seed) => (
                <text key={seed} x={x(seed)} y={H - 8} textAnchor="middle" className={styles.tick}>
                  {seed}
                </text>
              ))}
            </svg>
          </figure>
        )
      })}
    </div>
  )
}
