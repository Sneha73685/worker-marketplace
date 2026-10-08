import { useId, useState } from 'react'
import { Link } from 'react-router-dom'
import { categoryLabel, zoneName } from '../lib/derive'
import { rupees, shortDate } from '../lib/format'
import type { LiveRankedCandidate } from '../lib/derive/ranking'
import type { Category, Zone } from '../lib/types'
import { fitReasons, tagLabel, workerDisplayName } from './signals'
import styles from './Marketplace.module.css'

const VISIBLE_TAGS = 3

interface WorkerCardProps {
  candidate: LiveRankedCandidate
  taskId: string
  /** The matched request's own budget (null when it states none). */
  budget: number | null
  topMatch: boolean
  zones: Zone[]
  categories: Category[]
}

/**
 * One recommended worker as a customer meets them: who they are, what they
 * charge, and plain-language reasons they fit the request — every value
 * the served value. The list order is the recommender's; no score, model
 * name or feature vector is shown here (those live in the Workbench, one
 * small "Inspect" link away). "Request worker" is a demo affordance that
 * says so: nothing is sent.
 */
export function WorkerCard({ candidate, taskId, budget, topMatch, zones, categories }: WorkerCardProps) {
  const id = useId()
  const [open, setOpen] = useState(false)
  const [requested, setRequested] = useState(false)
  const worker = candidate.worker
  if (!worker) return null

  const name = workerDisplayName(candidate.workerId)
  const trade = categoryLabel(categories, worker.declaredCategory)
  const reasons = fitReasons(candidate.features, worker, budget, trade)
  const tags = worker.declaredSubskillTags
  const overBudget = budget !== null && worker.declaredPrice !== null && worker.declaredPrice > budget
  const rating = candidate.features.smoothedReputation
  const headingId = `${id}-name`
  const detailsId = `${id}-details`

  return (
    <article className={styles.card} data-top={topMatch} aria-labelledby={headingId}>
      <header className={styles.cardHead}>
        <div className={styles.who}>
          {topMatch ? <span className={styles.topBadge}>Top match</span> : null}
          <h3 className={styles.workerName} id={headingId}>
            {name}
          </h3>
          <p className={styles.trade}>
            {trade ?? 'General services'} <span aria-hidden="true">·</span> {zoneName(zones, worker.zoneId)}
          </p>
        </div>
        {worker.verificationFlag ? <span className={styles.verified}>Verified</span> : null}
      </header>

      <dl className={styles.facts}>
        <div>
          <dt>Rating</dt>
          <dd title="Average customer rating, adjusted toward the marketplace average while a worker has few reviews">
            <span aria-hidden="true">★ </span>
            {rating.toFixed(1)}
            <span className="visually-hidden"> out of 5</span>
          </dd>
        </div>
        <div>
          <dt>Experience</dt>
          <dd>
            {worker.yearsExperience} {worker.yearsExperience === 1 ? 'year' : 'years'}
          </dd>
        </div>
        <div>
          <dt>Price</dt>
          <dd>
            {rupees(worker.declaredPrice)}
            {overBudget ? <span className={styles.priceNote}>above budget</span> : null}
          </dd>
        </div>
      </dl>

      <p className={styles.bio} data-open={open}>
        {worker.bioText}
      </p>

      {reasons.length > 0 ? (
        <div className={styles.why}>
          <h4 className={styles.whyTitle}>Why they fit</h4>
          <ul className={styles.reasons}>
            {reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {!open && tags.length > 0 ? (
        <ul className={styles.tags} aria-label={`${name}’s skills`}>
          {tags.slice(0, VISIBLE_TAGS).map((t) => (
            <li key={t}>{tagLabel(t)}</li>
          ))}
          {tags.length > VISIBLE_TAGS ? <li className={styles.tagMore}>+{tags.length - VISIBLE_TAGS} more</li> : null}
        </ul>
      ) : null}

      <div className={styles.details} id={detailsId} hidden={!open}>
        <dl className={styles.detailList}>
          <div>
            <dt>Service radius</dt>
            <dd>{worker.serviceRadiusKm.toFixed(1)} km</dd>
          </div>
          <div>
            <dt>On the marketplace since</dt>
            <dd>{shortDate(worker.joinedAt)}</dd>
          </div>
          <div>
            <dt>Worker ID</dt>
            <dd className="num">{candidate.workerId}</dd>
          </div>
        </dl>
        {tags.length > 0 ? (
          <ul className={styles.tags} aria-label={`All of ${name}’s skills`}>
            {tags.map((t) => (
              <li key={t}>{tagLabel(t)}</li>
            ))}
          </ul>
        ) : null}
      </div>

      {requested ? (
        <p className={styles.requestNote} role="status">
          This is a demo marketplace, so no request was sent. In a live marketplace, {name} would receive your request now.
        </p>
      ) : null}

      <footer className={styles.cardFoot}>
        <div className={styles.actions}>
          <button type="button" className={styles.primaryButton} onClick={() => setRequested(true)} aria-describedby={headingId}>
            Request worker
          </button>
          <button type="button" className={styles.secondaryButton} aria-expanded={open} aria-controls={detailsId} onClick={() => setOpen((o) => !o)}>
            {open ? 'Hide details' : 'View worker'}
            <span className="visually-hidden">: {name}</span>
          </button>
        </div>
        <Link to={`/ranking?task=${encodeURIComponent(taskId)}&worker=${encodeURIComponent(candidate.workerId)}`} className={styles.inspect}>
          Inspect<span className="visually-hidden"> {name} in the research Workbench</span>
        </Link>
      </footer>
    </article>
  )
}
