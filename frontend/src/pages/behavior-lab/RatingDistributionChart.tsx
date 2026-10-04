import type { RatingDistribution } from '../../lib/types'
import styles from './RatingDistributionChart.module.css'

interface RatingDistributionChartProps {
  distribution: RatingDistribution
  /** The selected worker's own rating, if it has one — marked, never
   * implying the population itself is large enough for real density. */
  highlightedRating?: number | null
}

const VALUES = [1, 2, 3, 4, 5] as const

/**
 * A tick/bar count per rating value — never a smoothed curve or KDE,
 * which would fabricate precision this small, discrete population
 * doesn't have. Honest about n: the population size is stated in plain
 * text, not left for the reader to sum from the bars.
 */
export function RatingDistributionChart({ distribution, highlightedRating }: RatingDistributionChartProps) {
  const total = VALUES.reduce((sum, v) => sum + distribution[v], 0)

  if (total === 0) {
    return <p className={styles.empty}>No rated completions in this population.</p>
  }

  const max = Math.max(...VALUES.map((v) => distribution[v]))
  const highlightedValue = highlightedRating != null ? Math.round(highlightedRating) : null

  return (
    <div className={styles.wrap}>
      <ol className={styles.bars}>
        {VALUES.map((value) => {
          const count = distribution[value]
          const isHighlighted = highlightedValue === value && count > 0
          return (
            <li key={value} className={styles.row} data-highlighted={isHighlighted}>
              <span className="mono">{value}</span>
              <div
                className={styles.track}
                role="img"
                aria-label={`Rating ${value}: ${count} completion${count === 1 ? '' : 's'}`}
              >
                <div className={styles.bar} style={{ width: max > 0 ? `${(count / max) * 100}%` : '0%' }} />
              </div>
              <span className="mono tabular-nums">{count}</span>
            </li>
          )
        })}
      </ol>
      <p className={styles.population}>n = {total} rated completion{total === 1 ? '' : 's'} — too few to read as a population estimate.</p>
    </div>
  )
}
