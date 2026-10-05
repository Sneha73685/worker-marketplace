import type { RatingDistribution } from '../lib/types'
import styles from './RatingBars.module.css'

const VALUES = [1, 2, 3, 4, 5] as const

/** Discrete count per rating value — never a smoothed curve. n is stated. */
export function RatingBars({ distribution, highlighted }: { distribution: RatingDistribution; highlighted?: number | null }) {
  const total = VALUES.reduce((s, v) => s + distribution[v], 0)
  if (total === 0) return <p className={styles.empty}>No rated completions in this population.</p>
  const max = Math.max(...VALUES.map((v) => distribution[v]))
  const hi = highlighted != null ? Math.round(highlighted) : null
  return (
    <figure className={styles.figure}>
      <ol className={styles.bars} aria-label="Rating distribution">
        {VALUES.map((v) => (
          <li key={v} className={styles.row} data-highlighted={hi === v}>
            <span className={styles.value}>{v}</span>
            <span className={styles.track} aria-hidden="true">
              <span className={styles.bar} style={{ width: `${(distribution[v] / max) * 100}%` }} />
            </span>
            <span className={styles.count}>
              {distribution[v]}
              <span className="visually-hidden"> rated {v}</span>
            </span>
          </li>
        ))}
      </ol>
      <figcaption className={styles.caption}>
        n = {total} rated completion{total === 1 ? '' : 's'} — too few to read as a population estimate.
        {hi !== null ? ` The selected worker’s rating (${hi}) is outlined.` : ''}
      </figcaption>
    </figure>
  )
}
