import { useEffect, useId, useRef, useState } from 'react'
import { EmptyState, ErrorState, LoadingState } from '../ui/StateViews'
import { categoryLabel, zoneName } from '../lib/derive'
import { dateTime, rupees } from '../lib/format'
import type { Category, WorkerJob, Zone } from '../lib/types'
import { jobOutcome, loadJobHistory, SESSION_LOST_TEXT } from './jobHandoff'
import type { JobHistoryState } from './jobHandoff'
import { URGENCY_OPTIONS } from './labels'
import { RatingSummary } from './RatingSummary'
import type { WorkerActions } from './workerInbox'
import styles from './Marketplace.module.css'

/**
 * Past jobs: the signed-in worker's completed jobs and jobs cancelled
 * while assigned to them (GET /workers/<id>/jobs), in the backend's order,
 * most recently finished first. Only the job's own fields are shown: the
 * endpoint returns nothing about the customer, and nothing is added from
 * anywhere else. Loaded when the inbox opens; the inbox remounts it (a new
 * key) to reload after a completion or Refresh. A completed job the
 * customer rated shows that rating (Marketplace M9) — its score, comment
 * and time, never who gave it; an unrated one shows nothing about ratings.
 */
export function WorkerJobHistory({
  actions,
  session,
  zones,
  categories,
}: {
  actions: Pick<WorkerActions, 'loadJobHistory'>
  session: { verify(): boolean }
  zones: Zone[]
  categories: Category[]
}) {
  const headingId = useId()
  const [state, setState] = useState<JobHistoryState>({ status: 'loading' })
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => {
    void load()
    return () => controllerRef.current?.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  async function load() {
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setState({ status: 'loading' })
    const next = await loadJobHistory(actions, session, controller.signal)
    if (next) setState(next)
  }

  return (
    <section className={styles.results} aria-labelledby={headingId}>
      <div className={styles.resultsHead}>
        <h2 className={styles.resultsTitle} id={headingId}>
          Past jobs
        </h2>
        <p className={styles.resultsSub}>Completed, or cancelled while assigned to you</p>
      </div>
      {state.status === 'loading' ? <LoadingState label="Loading your past jobs…" minHeight={120} /> : null}
      {state.status === 'session-lost' ? <p className={styles.notice}>{SESSION_LOST_TEXT}</p> : null}
      {state.status === 'error' ? <ErrorState title="We couldn’t load your past jobs." message={state.message} onRetry={() => void load()} minHeight={120} /> : null}
      {state.status === 'ready' && state.jobs.length === 0 ? (
        <EmptyState title="No past jobs yet.">Jobs you complete, and jobs a customer cancels while assigned to you, will appear here.</EmptyState>
      ) : null}
      {state.status === 'ready' && state.jobs.length > 0 ? (
        <ul className={styles.inboxList} aria-label="Past jobs, most recently finished first">
          {state.jobs.map((job) => (
            <li key={job.id}>
              <PastJob job={job} zones={zones} categories={categories} />
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  )
}

function PastJob({ job, zones, categories }: { job: WorkerJob; zones: Zone[]; categories: Category[] }) {
  const headingId = useId()
  const outcome = jobOutcome(job)
  const urgency = URGENCY_OPTIONS.find((o) => o.value === job.urgency)?.label
  return (
    <article className={styles.card} aria-labelledby={headingId}>
      <header className={styles.cardHead}>
        <h3 className={styles.inboxDescription} id={headingId}>
          {job.description}
        </h3>
        <span className={styles.statusBadge} data-status={job.status}>
          {job.status === 'COMPLETED' ? 'Completed' : 'Cancelled'}
        </span>
      </header>
      <p className={styles.summaryMeta}>
        {categoryLabel(categories, job.categoryId) ?? 'Any service'} <span aria-hidden="true">·</span> {zoneName(zones, job.zoneId)}{' '}
        <span aria-hidden="true">·</span> {job.budget === null ? 'No budget stated' : `Budget ${rupees(job.budget)}`}
        {urgency ? (
          <>
            {' '}
            <span aria-hidden="true">·</span> {urgency}
          </>
        ) : null}
      </p>
      <dl className={styles.detailList}>
        {job.requestedAt ? (
          <div>
            <dt>Sent to you</dt>
            <dd>{dateTime(job.requestedAt)}</dd>
          </div>
        ) : null}
        {job.acceptedAt ? (
          <div>
            <dt>You accepted</dt>
            <dd>{dateTime(job.acceptedAt)}</dd>
          </div>
        ) : null}
        <div>
          <dt>{outcome.label}</dt>
          <dd>{outcome.at ? dateTime(outcome.at) : 'Time not recorded'}</dd>
        </div>
      </dl>
      {job.status === 'COMPLETED' && job.rating !== null ? <RatingSummary rating={job.rating} title="The customer’s rating" /> : null}
    </article>
  )
}
