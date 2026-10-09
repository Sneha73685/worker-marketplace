import { useId, useState } from 'react'
import { categoryLabel, zoneName } from '../lib/derive'
import { rupees } from '../lib/format'
import type { Category, MarketplaceServiceRequest, PublicWorkerProfile, Zone } from '../lib/types'
import { matchFacts, tagLabel } from './signals'
import styles from './Marketplace.module.css'

const VISIBLE_TAGS = 3

interface WorkerCardProps {
  worker: PublicWorkerProfile
  request: MarketplaceServiceRequest
  topMatch: boolean
  zones: Zone[]
  categories: Category[]
  /** This worker's request is being sent right now. */
  submitting: boolean
  /** Requesting is not possible right now (another request in flight, or the request is no longer OPEN). */
  requestDisabled: boolean
  /** The backend's message from this worker's last failed request, if any. */
  requestError: string | null
  onRequest: (workerId: string) => void
}

/**
 * One recommended worker as a customer meets them: the public profile the
 * backend returns (never a phone number), in the recommender's order. No
 * rating is shown — the marketplace has no ratings yet — and no score or
 * model detail. "Request worker" asks the backend to send this worker the
 * request; it does not mean they have accepted.
 */
export function WorkerCard({ worker, request, topMatch, zones, categories, submitting, requestDisabled, requestError, onRequest }: WorkerCardProps) {
  const id = useId()
  const [open, setOpen] = useState(false)
  const trade = categoryLabel(categories, worker.categoryId)
  const facts = matchFacts(worker, request, categoryLabel(categories, request.categoryId))
  const tags = worker.skills
  const overBudget = request.budget !== null && worker.price > request.budget
  const isRequested = request.requestedWorkerId === worker.id && request.status !== 'OPEN'
  const verified = worker.verificationStatus === 'verified'
  const headingId = `${id}-name`
  const detailsId = `${id}-details`
  const errorId = `${id}-error`

  return (
    <article className={styles.card} data-top={topMatch} data-requested={isRequested} aria-labelledby={headingId}>
      <header className={styles.cardHead}>
        <div className={styles.who}>
          {topMatch ? <span className={styles.topBadge}>Top match</span> : null}
          <h3 className={styles.workerName} id={headingId}>
            {worker.name}
          </h3>
          <p className={styles.trade}>
            {trade ?? 'General services'} <span aria-hidden="true">·</span> {zoneName(zones, worker.zoneId)}
          </p>
        </div>
        <span className={verified ? styles.verified : styles.unverified}>{verified ? 'Verified' : 'Not yet verified'}</span>
      </header>

      <dl className={styles.facts}>
        <div>
          <dt>Experience</dt>
          <dd>
            {worker.yearsExperience} {worker.yearsExperience === 1 ? 'year' : 'years'}
          </dd>
        </div>
        <div>
          <dt>Price</dt>
          <dd>
            {rupees(worker.price)}
            {overBudget ? <span className={styles.priceNote}>above budget</span> : null}
          </dd>
        </div>
        <div>
          <dt>Travels</dt>
          <dd>up to {worker.serviceRadiusKm.toLocaleString('en-IN', { maximumFractionDigits: 1 })} km</dd>
        </div>
      </dl>

      {worker.bio ? (
        <p className={styles.bio} data-open={open}>
          {worker.bio}
        </p>
      ) : null}

      {facts.length > 0 ? (
        <div className={styles.why}>
          <h4 className={styles.whyTitle}>How they match your request</h4>
          <ul className={styles.reasons}>
            {facts.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {!open && tags.length > 0 ? (
        <ul className={styles.tags} aria-label={`${worker.name}’s skills`}>
          {tags.slice(0, VISIBLE_TAGS).map((t) => (
            <li key={t}>{tagLabel(t)}</li>
          ))}
          {tags.length > VISIBLE_TAGS ? <li className={styles.tagMore}>+{tags.length - VISIBLE_TAGS} more</li> : null}
        </ul>
      ) : null}

      <div className={styles.details} id={detailsId} hidden={!open}>
        {tags.length > 0 ? (
          <ul className={styles.tags} aria-label={`All of ${worker.name}’s skills`}>
            {tags.map((t) => (
              <li key={t}>{tagLabel(t)}</li>
            ))}
          </ul>
        ) : (
          <p className={styles.detailNote}>No specific skills listed yet.</p>
        )}
      </div>

      {isRequested ? (
        <p className={styles.requestNote}>
          {request.status === 'REQUESTED'
            ? `Requested — waiting for ${worker.name} to accept.`
            : request.status === 'ACCEPTED'
              ? `${worker.name} accepted this job.`
              : request.status === 'COMPLETED'
                ? `${worker.name} completed this job.`
                : `This request was cancelled.`}
        </p>
      ) : null}

      {requestError ? (
        <p className={styles.cardError} id={errorId} role="alert">
          {requestError}
        </p>
      ) : null}

      <footer className={styles.cardFoot}>
        <div className={styles.actions}>
          {isRequested ? null : (
            <button
              type="button"
              className={styles.primaryButton}
              onClick={() => onRequest(worker.id)}
              disabled={requestDisabled}
              aria-describedby={requestError ? errorId : headingId}
            >
              {submitting ? 'Sending request…' : 'Request worker'}
              <span className="visually-hidden">: {worker.name}</span>
            </button>
          )}
          <button type="button" className={styles.secondaryButton} aria-expanded={open} aria-controls={detailsId} onClick={() => setOpen((o) => !o)}>
            {open ? 'Hide details' : 'View worker'}
            <span className="visually-hidden">: {worker.name}</span>
          </button>
        </div>
      </footer>
    </article>
  )
}
