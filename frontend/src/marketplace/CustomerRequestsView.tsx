import { useEffect, useId, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { MARKETPLACE } from '../app/stages'
import { EmptyState, ErrorState, LoadingState } from '../ui/StateViews'
import { categoryLabel, zoneName } from '../lib/derive'
import { dateTime, rupees } from '../lib/format'
import type { Category, MarketplaceServiceRequest, Zone } from '../lib/types'
import { useReference } from '../stages/shared/useReference'
import { readAccountRecovery, recoveryOwner } from './accountRecovery'
import type { CustomerAccount } from './accountRecovery'
import { CustomerRating } from './CustomerRating'
import { bindCustomerHistory, loadHistory, OPEN_BLOCK_MESSAGE, openBlock, openFromHistory, requestTimeline, STATUS_DETAIL } from './customerHistory'
import type { OpenBlock } from './customerHistory'
import { STATUS_LABEL, URGENCY_OPTIONS } from './labels'
import { useMarketplaceSession } from './sessionContext'
import styles from './Marketplace.module.css'

type HistoryState =
  | { status: 'loading' }
  | { status: 'ready'; requests: MarketplaceServiceRequest[] }
  | { status: 'error'; message: string }
  /** The session was lost mid-page: the list is gone and the session is
   * being re-checked; Retry is the customer's choice, never automatic. */
  | { status: 'session-lost' }

/**
 * Your requests — the signed-in customer's own service requests, newest
 * first, with each one's current status and the lifecycle times it holds
 * (customerHistory.ts). Read-only: "Open" hands a request to the
 * Marketplace page through this account's saved-request record, and that
 * page's existing restore, status and cancellation flow does the rest.
 *
 * It is the signed-in customer's own list (`account`, from RequireRole):
 * the customer ID sent is always the session's, and the page is keyed by
 * account, so nothing carries over to another account. A session lost
 * mid-page (sessionLost) clears the list and re-checks the session.
 *
 * A COMPLETED request also shows its rating (Marketplace M9): the stored
 * one, or the form to give it (CustomerRating). Rating is the one thing
 * done here; it never changes the request.
 */
export function CustomerRequestsView({ account }: { account: CustomerAccount }) {
  const { zones, categories } = useReference()
  const session = useMarketplaceSession()
  const navigate = useNavigate()
  const [history] = useState(() => bindCustomerHistory(account))
  const [owner] = useState(() => recoveryOwner(account))
  const [state, setState] = useState<HistoryState>({ status: 'loading' })
  const [refreshing, setRefreshing] = useState(false)
  // Read-only look at this tab's records: can a request be opened from here?
  const [blocked, setBlocked] = useState<OpenBlock | null>(() => openBlock(readAccountRecovery(owner)))
  const [openError, setOpenError] = useState<{ requestId: string; message: string } | null>(null)
  const [announcement, setAnnouncement] = useState('')
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => () => controllerRef.current?.abort(), [])

  useEffect(() => {
    void load(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  /** Load the list; a newer load (or leaving the page) aborts the older
   * one, whose answer is then never applied. */
  async function load(keepList: boolean) {
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setOpenError(null)
    if (keepList) setRefreshing(true)
    else setState({ status: 'loading' })
    const outcome = await loadHistory(history, session, controller.signal)
    if (!outcome) return
    setRefreshing(false)
    setBlocked(openBlock(readAccountRecovery(owner)))
    switch (outcome.kind) {
      case 'ready': {
        const count = outcome.requests.length
        setState({ status: 'ready', requests: outcome.requests })
        setAnnouncement(count === 0 ? 'You haven’t made any requests yet.' : `${count} ${count === 1 ? 'request' : 'requests'}.`)
        break
      }
      case 'session-lost':
        setState({ status: 'session-lost' })
        setAnnouncement('Checking your sign-in…')
        break
      case 'failed':
        setState({ status: 'error', message: outcome.message })
        setAnnouncement('')
        break
    }
  }

  function open(request: MarketplaceServiceRequest) {
    if (state.status !== 'ready') return
    const outcome = openFromHistory(owner, request.id, state.requests)
    if (outcome === 'opened') {
      navigate(MARKETPLACE.path)
      return
    }
    // A block found only now is explained once, by the page notice.
    if (outcome === 'pending-first' || outcome === 'storage-unavailable') setBlocked(outcome)
    else setOpenError({ requestId: request.id, message: OPEN_BLOCK_MESSAGE[outcome] })
  }

  const busy = refreshing || state.status === 'loading'

  return (
    <>
      <title>Your requests — Worker Marketplace</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Development preview</span>
            <nav className={styles.heroLinks} aria-label="Other views">
              <Link to={MARKETPLACE.path} className={styles.workbenchLink}>
                Find workers <span aria-hidden="true">→</span>
              </Link>
            </nav>
          </div>
          <h1 className={styles.title}>Your requests</h1>
          <p className={styles.lede}>Every request you’ve made, newest first. Open one to see its workers, check its status or cancel it.</p>
        </header>

        <p className="visually-hidden" role="status" aria-live="polite">
          {announcement}
        </p>

        <section className={styles.results} aria-labelledby="cr-heading">
          <div className={styles.resultsHead}>
            <h2 className={styles.resultsTitle} id="cr-heading">
              Requests
            </h2>
            <p className={styles.resultsSub}>Signed in as {account.profile.name}</p>
          </div>

          {blocked && state.status === 'ready' && state.requests.length > 0 ? (
            <p className={styles.notice} role="note">
              {OPEN_BLOCK_MESSAGE[blocked]}{' '}
              {blocked === 'pending-first' ? <Link to={MARKETPLACE.path}>Go to the Marketplace page</Link> : null}
            </p>
          ) : null}

          <HistoryBody
            state={state}
            zones={zones}
            categories={categories}
            canOpen={blocked === null && !busy}
            openError={openError}
            onOpen={open}
            onRetry={() => void load(false)}
            session={session}
          />

          {state.status === 'ready' ? (
            <div className={styles.resultsActions}>
              <button type="button" className={styles.secondaryButton} onClick={() => void load(true)} disabled={busy} aria-busy={refreshing}>
                {refreshing ? 'Refreshing…' : 'Refresh'}
              </button>
              <span className={styles.poolNote}>Statuses are as the marketplace had them when this list was loaded.</span>
            </div>
          ) : null}
        </section>
      </div>
    </>
  )
}

function HistoryBody({
  state,
  zones,
  categories,
  canOpen,
  openError,
  onOpen,
  onRetry,
  session,
}: {
  state: HistoryState
  zones: Zone[]
  categories: Category[]
  canOpen: boolean
  openError: { requestId: string; message: string } | null
  onOpen: (request: MarketplaceServiceRequest) => void
  onRetry: () => void
  session: { verify(): boolean }
}) {
  if (state.status === 'loading') return <LoadingState label="Loading your requests…" minHeight={160} />
  if (state.status === 'session-lost') {
    return (
      <ErrorState
        title="Your sign-in may have changed."
        message="Your requests aren’t shown while we check who’s signed in. If you’re still signed in, try again."
        onRetry={onRetry}
        minHeight={160}
      />
    )
  }
  if (state.status === 'error') return <ErrorState title="We couldn’t load your requests." message={state.message} onRetry={onRetry} minHeight={160} />
  if (state.requests.length === 0) {
    return (
      <EmptyState title="You haven’t made any requests yet.">
        Tell us what you need done on the <Link to={MARKETPLACE.path}>Marketplace page</Link>, and your requests will be listed here.
      </EmptyState>
    )
  }
  return (
    <ul className={styles.inboxList} aria-label="Your requests, newest first">
      {state.requests.map((request) => (
        <li key={request.id}>
          <HistoryItem
            request={request}
            zones={zones}
            categories={categories}
            canOpen={canOpen}
            error={openError?.requestId === request.id ? openError.message : null}
            onOpen={onOpen}
            session={session}
          />
        </li>
      ))}
    </ul>
  )
}

function HistoryItem({
  request,
  zones,
  categories,
  canOpen,
  error,
  onOpen,
  session,
}: {
  request: MarketplaceServiceRequest
  zones: Zone[]
  categories: Category[]
  canOpen: boolean
  error: string | null
  onOpen: (request: MarketplaceServiceRequest) => void
  session: { verify(): boolean }
}) {
  const headingId = useId()
  const urgency = URGENCY_OPTIONS.find((o) => o.value === request.urgency)?.label
  return (
    <article className={styles.card} aria-labelledby={headingId}>
      <header className={styles.cardHead}>
        <h3 className={styles.inboxDescription} id={headingId}>
          {request.description}
        </h3>
        <span className={styles.statusBadge} data-status={request.status}>
          {STATUS_LABEL[request.status]}
        </span>
      </header>
      <p className={styles.summaryMeta}>
        {categoryLabel(categories, request.categoryId) ?? 'Any service'} <span aria-hidden="true">·</span> {zoneName(zones, request.zoneId)}{' '}
        <span aria-hidden="true">·</span> {request.budget === null ? 'No budget stated' : `Budget ${rupees(request.budget)}`}
        {urgency ? (
          <>
            {' '}
            <span aria-hidden="true">·</span> {urgency}
          </>
        ) : null}
      </p>
      <p className={styles.summaryMeta}>{STATUS_DETAIL[request.status]}</p>
      <dl className={styles.detailList}>
        {requestTimeline(request).map(({ label, at }) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{dateTime(at)}</dd>
          </div>
        ))}
      </dl>
      {request.status === 'COMPLETED' ? <CustomerRating requestId={request.id} session={session} /> : null}
      <footer className={styles.cardFoot}>
        <div className={styles.actions}>
          <button type="button" className={styles.secondaryButton} onClick={() => onOpen(request)} disabled={!canOpen} aria-describedby={headingId}>
            Open
          </button>
        </div>
      </footer>
      {error ? (
        <p className={styles.cardError} role="alert">
          {error}
        </p>
      ) : null}
    </article>
  )
}
