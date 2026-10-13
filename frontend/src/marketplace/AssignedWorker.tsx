import { useEffect, useId, useRef, useState } from 'react'
import { categoryLabel, zoneName } from '../lib/derive'
import { rupees } from '../lib/format'
import type { Category, ServiceRequestStatus, Zone } from '../lib/types'
import { assignmentPresentation, loadAssignment } from './jobHandoff'
import type { AssignmentCalls, AssignmentState } from './jobHandoff'
import styles from './Marketplace.module.css'

const SESSION_LOST =
  'Your sign-in may have changed, so the worker’s details weren’t loaded. We’re checking who’s signed in — if you’re still signed in, use Refresh status.'

/**
 * The customer's view of their request's assigned worker
 * (GET /service-requests/<id>/assignment): the worker's public profile,
 * and their contact phone only when that response gives one. Rendered by
 * the Marketplace page keyed by the request's ID and status, so a status
 * change (a refresh, a cancel) always starts from nothing: no phone from
 * an earlier answer is ever shown for a job that has since changed. Read
 * once per mount; never retried on its own.
 */
export function AssignedWorker({
  calls,
  session,
  requestId,
  status,
  zones,
  categories,
}: {
  calls: AssignmentCalls
  session: { verify(): boolean }
  requestId: string
  status: ServiceRequestStatus
  zones: Zone[]
  categories: Category[]
}) {
  const headingId = useId()
  const [state, setState] = useState<AssignmentState>({ status: 'loading' })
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
    const next = await loadAssignment(calls, session, requestId, controller.signal)
    if (next) setState(next)
  }

  if (state.status === 'loading') {
    return (
      <p className={styles.notice} role="status">
        Loading the worker’s details…
      </p>
    )
  }
  if (state.status === 'session-lost') return <p className={styles.notice}>{SESSION_LOST}</p>
  if (state.status === 'error') {
    return (
      <p className={styles.cardError}>
        {state.message}{' '}
        <button type="button" className={styles.secondaryButton} onClick={() => void load()}>
          Try again
        </button>
      </p>
    )
  }

  const view = assignmentPresentation(state.assignment, status)
  if (view.kind === 'none') return null
  if (view.kind === 'stale') {
    return <p className={styles.notice}>This request has changed since it was shown. Use Refresh status to see the latest.</p>
  }
  if (view.kind === 'no-worker') return <p className={styles.notice}>{view.note}</p>

  const { worker } = view
  return (
    <section className={styles.statusPanel} aria-labelledby={headingId}>
      <h3 className={styles.statusLabel} id={headingId}>
        Your worker
      </h3>
      <dl className={styles.detailList}>
        <div>
          <dt>Name</dt>
          <dd>{worker.name}</dd>
        </div>
        <div>
          <dt>Service</dt>
          <dd>{categoryLabel(categories, worker.categoryId) ?? worker.categoryId}</dd>
        </div>
        <div>
          <dt>Area</dt>
          <dd>{zoneName(zones, worker.zoneId)}</dd>
        </div>
        <div>
          <dt>Experience</dt>
          <dd>
            {worker.yearsExperience} {worker.yearsExperience === 1 ? 'year' : 'years'}
          </dd>
        </div>
        <div>
          <dt>Price per visit</dt>
          <dd>{rupees(worker.price)}</dd>
        </div>
        <div>
          <dt>Verification</dt>
          <dd>{worker.verificationStatus === 'verified' ? 'Verified' : 'Not verified'}</dd>
        </div>
        {view.phone !== null ? (
          <div>
            <dt>Contact phone</dt>
            <dd>
              <a href={`tel:${view.phone.replace(/[^\d+]/g, '')}`}>{view.phone}</a>
            </dd>
          </div>
        ) : null}
      </dl>
      {view.phone !== null ? (
        <p className={styles.fieldHint}>
          {worker.name} agreed to share their profile contact phone when accepting your request. It is shown only while the job is in progress; if they change it, you’ll see the new number here.
        </p>
      ) : null}
      {view.note ? <p className={styles.fieldHint}>{view.note}</p> : null}
    </section>
  )
}
