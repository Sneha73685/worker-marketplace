import { dateTime } from '../lib/format'
import type { JobRating } from '../lib/types'
import { scoreText } from './ratings'
import styles from './Marketplace.module.css'

/**
 * One stored rating (Marketplace M9): its score, its comment and when it
 * was given — never who gave it. The comment is the customer's own,
 * untrusted text: rendered only as a React text child, so it is escaped,
 * never markup. Shared by the customer (their own rating) and the worker
 * (a rating of their completed job).
 */
export function RatingSummary({ rating, title }: { rating: JobRating; title: string }) {
  return (
    <div className={styles.ratingSummary}>
      <p className={styles.ratingTitle}>{title}</p>
      <p className={styles.ratingScore}>
        <span className={styles.ratingStars} aria-hidden="true">
          {'★'.repeat(rating.score)}
          {'☆'.repeat(5 - rating.score)}
        </span>{' '}
        {scoreText(rating.score)}
      </p>
      {rating.comment !== null ? <p className={styles.ratingComment}>{rating.comment}</p> : null}
      <p className={styles.detailNote}>Rated {dateTime(rating.createdAt)}</p>
    </div>
  )
}
