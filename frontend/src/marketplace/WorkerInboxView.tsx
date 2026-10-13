import { useEffect, useId, useRef, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { Link } from 'react-router-dom'
import { WORKER_PROFILE } from '../app/stages'
import { EmptyState, ErrorState, LoadingState } from '../ui/StateViews'
import { MarketplaceApiError } from '../lib/api'
import { categoryLabel, zoneName } from '../lib/derive'
import { dateTime, rupees } from '../lib/format'
import type { AcceptAnswer, Category, MarketplaceServiceRequest, ServiceRequestStatus, Zone } from '../lib/types'
import { useReference } from '../stages/shared/useReference'
import { STATUS_LABEL, URGENCY_OPTIONS } from './labels'
import {
  CONSENT_TEXT,
  CUSTOMER_DETAILS_TEXT,
  loadConsentPhone,
  loadCustomerDetails,
  offeredAnswer,
  offeredChoice,
  SESSION_LOST_TEXT,
  stepAfterFailure,
  submitAccept,
} from './jobHandoff'
import type { AcceptChoice, ConsentStep, CustomerDetails } from './jobHandoff'
import { useMarketplaceSession } from './sessionContext'
import { bindWorkerActions } from './workerInbox'
import { WorkerJobHistory } from './WorkerJobHistory'
import { AVAILABILITY_SCOPE, AVAILABILITY_TEXT, availabilityStatus, INBOX_AVAILABILITY_TEXT } from './workerProfile'
import type { WorkerAccount } from './workerInbox'
import styles from './Marketplace.module.css'

/** The statuses the backend's inbox query returns (db.WORKER_INBOX_STATUSES). */
const INBOX_STATUSES: readonly ServiceRequestStatus[] = ['REQUESTED', 'ACCEPTED']

type Action = 'accept' | 'decline' | 'complete'

/** Actions that change the request irreversibly for this worker: the
 * page asks for an inline confirmation first. Accept has its own
 * confirmation: the worker's consent to share their contact phone. */
type ConfirmedAction = 'decline' | 'complete'

/** The status each action is valid from (marketplace/db.py). */
const VALID_FROM: Record<Action, ServiceRequestStatus> = { accept: 'REQUESTED', decline: 'REQUESTED', complete: 'ACCEPTED' }

const CONFIRM: Record<ConfirmedAction, { question: string; detail: string; confirm: string }> = {
  decline: {
    question: 'Decline this request?',
    detail: 'This will return the request to the available marketplace and remove it from your inbox.',
    confirm: 'Confirm decline',
  },
  complete: {
    question: 'Mark this job as completed?',
    detail: 'This will mark the request as completed and remove it from your inbox.',
    confirm: 'Confirm completion',
  },
}

const ACTION = {
  accept: { label: 'Accept', pending: 'Accepting…', verb: 'accepted' },
  decline: { label: 'Decline', pending: 'Declining…', verb: 'declined' },
  complete: { label: 'Mark as completed', pending: 'Completing…', verb: 'completed' },
} as const

type InboxState =
  | { status: 'loading' }
  | { status: 'ready'; requests: MarketplaceServiceRequest[] }
  | { status: 'error'; message: string; notFound: boolean; offline: boolean }

type Feedback = { kind: 'success' | 'error'; text: string }

function shortText(text: string): string {
  return text.length > 60 ? `${text.slice(0, 57).trimEnd()}…` : text
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.'
}

/** What a successful action means, in the inbox's own terms. */
function successText(action: Action, request: MarketplaceServiceRequest, shared = true): string {
  const job = `“${shortText(request.description)}”`
  if (action === 'accept') {
    return shared
      ? `You accepted ${job}. The customer can now see your contact phone. It stays in your inbox until you mark it as completed.`
      : `You accepted ${job} without sharing contact details. It stays in your inbox until you mark it as completed.`
  }
  if (action === 'decline') return `You declined ${job}. It’s open for the customer again and has left your inbox.`
  return `You marked ${job} as completed. It has moved to your past jobs.`
}

/** One open accept: the request and where its consent stands. */
type Consent = { requestId: string; step: ConsentStep }

/**
 * Worker Inbox — the requests customers have sent to one worker (REQUESTED)
 * and the jobs they've accepted (ACCEPTED), with the backend's accept /
 * decline / complete actions. Actions are offered only for the statuses
 * the backend allows them from; the page shows a change only once the
 * backend returns the updated request.
 *
 * It is the signed-in worker's own inbox (`account`, from RequireRole):
 * every call carries the session's worker profile ID (workerInbox.ts),
 * never one typed, stored or picked. The page is keyed by account, so
 * nothing carries over from one account to the next.
 *
 * Binding the page to the signed-in worker is not itself authorization:
 * the backend enforces it, acting only for the session's own worker.
 */
export function WorkerInboxView({ account }: { account: WorkerAccount }) {
  const { zones, categories } = useReference()
  const session = useMarketplaceSession()
  const [actions] = useState(() => bindWorkerActions(account))
  const [inbox, setInbox] = useState<InboxState>({ status: 'loading' })
  const [refreshing, setRefreshing] = useState(false)
  const [acting, setActing] = useState<{ requestId: string; action: Action } | null>(null)
  const [feedback, setFeedback] = useState<Feedback | null>(null)
  const [announcement, setAnnouncement] = useState('')
  // At most one open confirmation, scoped to one request and one action.
  const [confirming, setConfirming] = useState<{ requestId: string; action: ConfirmedAction } | null>(null)
  // At most one open accept (consent), never alongside a decline/complete confirmation.
  const [consent, setConsent] = useState<Consent | null>(null)
  // An accept whose answer never arrived, per request: the answer it sent
  // (its choice, and the phone it named). Until the inbox shows the request
  // is no longer waiting, Accept offers only that same answer again — a
  // retry never changes the choice or the phone.
  const [unresolved, setUnresolved] = useState<Record<string, AcceptAnswer>>({})
  // The customer's name for each accepted job, as its endpoint answered.
  const [customers, setCustomers] = useState<Record<string, CustomerDetails>>({})
  // Bumped to reload the past jobs (after a completion, or Refresh).
  const [historyKey, setHistoryKey] = useState(0)

  const actingRef = useRef(false)
  const controllerRef = useRef<AbortController | null>(null)
  const phoneControllerRef = useRef<AbortController | null>(null)
  const customerControllers = useRef(new Map<string, AbortController>())
  const headingRef = useRef<HTMLHeadingElement>(null)
  const focusHeading = useRef(false)

  useEffect(
    () => () => {
      controllerRef.current?.abort()
      phoneControllerRef.current?.abort()
      for (const controller of customerControllers.current.values()) controller.abort()
    },
    [],
  )

  // Open the signed-in worker's inbox. Focus stays where it is on first
  // load (the shell's skip link), as on any page.
  useEffect(() => {
    void load({ keepList: false, focus: false })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // After an action or a newly opened inbox, move focus to the inbox
  // heading (the acted-on buttons may have just disappeared).
  useEffect(() => {
    if (focusHeading.current && inbox.status === 'ready') {
      focusHeading.current = false
      headingRef.current?.focus()
    }
  }, [inbox, feedback])

  function begin(): AbortSignal {
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    return controller.signal
  }

  async function load({ keepList, focus }: { keepList: boolean; focus: boolean }) {
    const signal = begin()
    setConfirming(null)
    if (keepList) setRefreshing(true)
    else setInbox({ status: 'loading' })
    try {
      const result = await actions.loadInbox(signal)
      applyInbox(result.serviceRequests)
      if (focus) focusHeading.current = true
      setAnnouncement(
        result.count === 0 ? 'Your inbox is empty.' : `${result.count} ${result.count === 1 ? 'request' : 'requests'} in your inbox.`,
      )
    } catch (error) {
      if (signal.aborted) return
      const api = error instanceof MarketplaceApiError ? error : null
      setInbox({
        status: 'error',
        message: errorMessage(error),
        notFound: api?.code === 'worker_not_found',
        offline: api !== null && api.status === null,
      })
      setAnnouncement('')
    } finally {
      if (!signal.aborted) setRefreshing(false)
    }
  }

  /** Show a freshly read inbox. An accept that is no longer possible (the
   * request left REQUESTED, or the inbox) is closed and forgotten; every
   * accepted job's customer name is read again, so none outlives its job. */
  function applyInbox(requests: MarketplaceServiceRequest[]) {
    setInbox({ status: 'ready', requests })
    const waiting = new Set(requests.filter((r) => r.status === 'REQUESTED').map((r) => r.id))
    setConsent((c) => (c && waiting.has(c.requestId) ? c : null))
    setUnresolved((u) => Object.fromEntries(Object.entries(u).filter(([id]) => waiting.has(id))))
    loadCustomers(requests.filter((r) => r.status === 'ACCEPTED').map((r) => r.id))
  }

  /** (Re)load the customer's name for these accepted jobs, dropping every
   * other one: a name is only ever shown for a job the inbox shows as ACCEPTED. */
  function loadCustomers(requestIds: string[]) {
    for (const controller of customerControllers.current.values()) controller.abort()
    customerControllers.current.clear()
    setCustomers(Object.fromEntries(requestIds.map((id) => [id, { status: 'loading' } as CustomerDetails])))
    for (const id of requestIds) void loadCustomer(id)
  }

  async function loadCustomer(requestId: string) {
    customerControllers.current.get(requestId)?.abort()
    const controller = new AbortController()
    customerControllers.current.set(requestId, controller)
    setCustomers((c) => ({ ...c, [requestId]: { status: 'loading' } }))
    const details = await loadCustomerDetails(actions, session, requestId, controller.signal)
    if (details) setCustomers((c) => (requestId in c ? { ...c, [requestId]: details } : c))
  }

  /** Re-read the inbox after a refused action. The backend deliberately
   * doesn't say why a request that is no longer this worker's was refused
   * (it answers "not found"), so the message doesn't claim to know its
   * state: the reloaded inbox shows what is still assigned. */
  async function explainConflict(action: Action, signal: AbortSignal) {
    let text = `This request can’t be ${ACTION[action].verb} any more. It may have changed, or may no longer be assigned to you.`
    try {
      const fresh = await actions.loadInbox(signal)
      applyInbox(fresh.serviceRequests)
      text += ' Your inbox has been updated.'
    } catch {
      if (signal.aborted) return
      text += ' Use Refresh to update your inbox.'
    }
    setFeedback({ kind: 'error', text })
  }

  async function act(request: MarketplaceServiceRequest, action: ConfirmedAction) {
    if (actingRef.current) return
    // Only an open, still-valid confirmation for this exact request may submit.
    const current = inbox.status === 'ready' ? inbox.requests.find((r) => r.id === request.id) : undefined
    if (confirming?.requestId !== request.id || confirming.action !== action || current?.status !== VALID_FROM[action]) {
      setConfirming(null)
      return
    }
    actingRef.current = true
    const signal = begin()
    setActing({ requestId: request.id, action })
    setFeedback(null)
    setAnnouncement(`${ACTION[action].pending.replace('…', '')} request…`)
    try {
      const updated = await actions.act(action, request.id, signal)
      // Apply the server's record the way the backend inbox would: keep it
      // while REQUESTED/ACCEPTED, drop it otherwise (declined → OPEN,
      // completed → COMPLETED).
      setInbox((state) =>
        state.status !== 'ready'
          ? state
          : {
              status: 'ready',
              requests: INBOX_STATUSES.includes(updated.status)
                ? state.requests.map((r) => (r.id === updated.id ? updated : r))
                : state.requests.filter((r) => r.id !== updated.id),
            },
      )
      const text = successText(action, updated)
      setFeedback({ kind: 'success', text })
      setAnnouncement(text)
      focusHeading.current = true
      // A completed job leaves the inbox for the past jobs, and its customer's name goes with it.
      setCustomers((c) => Object.fromEntries(Object.entries(c).filter(([id]) => id !== updated.id)))
      if (action === 'complete') setHistoryKey((k) => k + 1)
    } catch (error) {
      if (signal.aborted) return
      setAnnouncement('')
      const api = error instanceof MarketplaceApiError ? error : null
      if (api && (api.status === 409 || api.code === 'service_request_not_found')) {
        focusHeading.current = true
        await explainConflict(action, signal)
      } else {
        setFeedback({ kind: 'error', text: `Couldn’t ${ACTION[action].label.toLowerCase()} “${shortText(request.description)}”: ${errorMessage(error)}` })
      }
    } finally {
      actingRef.current = false
      if (!signal.aborted) {
        setActing(null)
        setConfirming(null)
      }
    }
  }

  function openConfirm(request: MarketplaceServiceRequest, action: ConfirmedAction) {
    if (actingRef.current || request.status !== VALID_FROM[action]) return
    setFeedback(null)
    closeConsent()
    setConfirming({ requestId: request.id, action })
  }

  // -- Accepting, with consent -----------------------------------------------

  function closeConsent() {
    phoneControllerRef.current?.abort()
    setConsent((c) => (c?.step.step === 'submitting' ? c : null))
  }

  /** Open Accept for a waiting request. After an accept whose answer never
   * arrived it goes straight back to that same answer; otherwise it first
   * reads the contact phone a consent would share — nothing can be sent
   * until the worker has seen it. */
  async function openAccept(request: MarketplaceServiceRequest) {
    if (actingRef.current || request.status !== 'REQUESTED') return
    setConfirming(null)
    setFeedback(null)
    const pendingAnswer = unresolved[request.id]
    if (pendingAnswer !== undefined) {
      setConsent({ requestId: request.id, step: { step: 'outcome-unknown', answer: pendingAnswer, message: CONSENT_TEXT.unresolved } })
      return
    }
    await readConsentPhone(request.id, false)
  }

  /** Read the profile phone a consent would share and show it for
   * confirmation. `phoneChanged`: the backend refused the number shown
   * before, so the worker is told why they are asked again. */
  async function readConsentPhone(requestId: string, phoneChanged: boolean) {
    phoneControllerRef.current?.abort()
    const controller = new AbortController()
    phoneControllerRef.current = controller
    setConsent({ requestId, step: { step: 'checking-phone', phoneChanged } })
    const next = await loadConsentPhone(actions, session, controller.signal, phoneChanged)
    if (!next) return
    if (next.step === 'session-lost') {
      setConsent(null)
      setFeedback({ kind: 'error', text: SESSION_LOST_TEXT })
      return
    }
    setConsent((c) => (c?.requestId === requestId && c.step.step === 'checking-phone' ? { requestId, step: next } : c))
  }

  /** Send the one answer the open step offers, for this exact request,
   * while the inbox still shows it waiting. Never retried on its own. */
  async function submitConsent(request: MarketplaceServiceRequest, choice: AcceptChoice) {
    if (actingRef.current || consent?.requestId !== request.id || offeredChoice(consent.step) !== choice) return
    const answer = offeredAnswer(consent.step)
    if (answer === null) return
    const current = inbox.status === 'ready' ? inbox.requests.find((r) => r.id === request.id) : undefined
    if (current?.status !== 'REQUESTED') {
      setConsent(null)
      return
    }
    actingRef.current = true
    const signal = begin()
    setActing({ requestId: request.id, action: 'accept' })
    setConsent({ requestId: request.id, step: { step: 'submitting', answer } })
    setFeedback(null)
    setAnnouncement('Accepting request…')
    try {
      const outcome = await submitAccept(actions, session, request.id, answer, signal)
      if (!outcome) return
      const forget = () => setUnresolved((u) => Object.fromEntries(Object.entries(u).filter(([id]) => id !== request.id)))
      switch (outcome.kind) {
        case 'accepted': {
          forget()
          setConsent(null)
          setInbox((state) =>
            state.status !== 'ready'
              ? state
              : { status: 'ready', requests: state.requests.map((r) => (r.id === outcome.request.id ? outcome.request : r)) },
          )
          if (outcome.request.status === 'ACCEPTED') void loadCustomer(outcome.request.id)
          const text = successText('accept', outcome.request, outcome.shared)
          setFeedback({ kind: 'success', text })
          setAnnouncement(text)
          focusHeading.current = true
          return
        }
        case 'unknown':
          // Remember what was sent: a retry sends exactly this again.
          setUnresolved((u) => ({ ...u, [request.id]: answer }))
          setConsent({ requestId: request.id, step: stepAfterFailure(outcome, answer)! })
          setAnnouncement('')
          return
        case 'phone-changed':
          // Definite: nothing was accepted. Show the profile's number now and
          // ask again; nothing is sent until the worker confirms it.
          forget()
          setAnnouncement(CONSENT_TEXT.phoneChanged)
          if (stepAfterFailure(outcome, answer) === null) {
            setConsent(null)
            return
          }
          await readConsentPhone(request.id, true)
          return
        case 'no-sharing-possible': {
          forget()
          const next = stepAfterFailure(outcome, answer)
          setConsent(next ? { requestId: request.id, step: next } : null)
          setAnnouncement(next ? CONSENT_TEXT.noShareQuestion : '')
          return
        }
        case 'conflict':
          forget()
          setConsent(null)
          setAnnouncement('')
          focusHeading.current = true
          await explainConflict('accept', signal)
          return
        case 'session-lost':
          forget()
          setConsent(null)
          setAnnouncement('')
          setFeedback({ kind: 'error', text: SESSION_LOST_TEXT })
          return
        case 'consent-required':
          forget()
          setConsent(null)
          setAnnouncement('')
          setFeedback({ kind: 'error', text: CONSENT_TEXT.consentRequired })
          return
        case 'refused':
          forget()
          setConsent(null)
          setAnnouncement('')
          setFeedback({ kind: 'error', text: `Couldn’t accept “${shortText(request.description)}”: ${outcome.message}` })
          return
      }
    } finally {
      actingRef.current = false
      if (!signal.aborted) setActing(null)
    }
  }

  const busy = acting !== null || refreshing || inbox.status === 'loading'

  return (
    <>
      <title>Worker inbox — Worker Marketplace</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Development preview</span>
            <nav className={styles.heroLinks} aria-label="Other views">
              <Link to={WORKER_PROFILE.path} className={styles.workbenchLink}>
                Your profile <span aria-hidden="true">→</span>
              </Link>
            </nav>
          </div>
          <h1 className={styles.title}>Worker inbox</h1>
          <p className={styles.lede}>Requests customers have sent you, and the jobs you’ve accepted.</p>
        </header>

        <AvailabilityIndicator availability={account.profile.availability} />

        <p className="visually-hidden" role="status" aria-live="polite">
          {announcement}
        </p>

        <section className={styles.results} aria-labelledby="wi-heading">
          <div className={styles.resultsHead}>
            <h2 className={styles.resultsTitle} id="wi-heading" ref={headingRef} tabIndex={-1}>
              Your requests
            </h2>
            <p className={styles.resultsSub}>Signed in as {account.profile.name}</p>
          </div>

          {feedback ? (
            <p className={feedback.kind === 'error' ? styles.cardError : styles.statusPanel} role={feedback.kind === 'error' ? 'alert' : undefined}>
              {feedback.text}
            </p>
          ) : null}

          <InboxBody
            inbox={inbox}
            zones={zones}
            categories={categories}
            acting={acting}
            busy={busy}
            onAct={act}
            confirming={confirming}
            onOpenConfirm={openConfirm}
            onCloseConfirm={() => setConfirming(null)}
            consent={consent}
            onOpenAccept={(request) => void openAccept(request)}
            onSubmitConsent={(request, choice) => void submitConsent(request, choice)}
            onCloseConsent={closeConsent}
            customers={customers}
            onRetryCustomer={(requestId) => void loadCustomer(requestId)}
            onRetry={() => void load({ keepList: false, focus: true })}
          />

          {inbox.status === 'ready' ? (
            <div className={styles.resultsActions}>
              <button
                type="button"
                className={styles.secondaryButton}
                onClick={() => {
                  setFeedback(null)
                  setHistoryKey((k) => k + 1)
                  void load({ keepList: true, focus: false })
                }}
                disabled={busy}
                aria-busy={refreshing}
              >
                {refreshing ? 'Refreshing…' : 'Refresh'}
              </button>
              <span className={styles.poolNote}>Only requests waiting for you and jobs you’ve accepted are shown here. Finished jobs are under Past jobs.</span>
            </div>
          ) : null}
        </section>

        <WorkerJobHistory key={historyKey} actions={actions} session={session} zones={zones} categories={categories} />
      </div>
    </>
  )
}

/** The signed-in worker's availability, as the session last confirmed it
 * (no extra request: the session is re-checked after a change on the
 * profile page). Said in words; 'unknown' rather than a guess. It never
 * hides or disables anything below: existing work is unaffected. */
function AvailabilityIndicator({ availability }: { availability: unknown }) {
  const status = availabilityStatus(availability)
  return (
    <section className={styles.notice} aria-labelledby="wi-availability-heading">
      <p>
        <span className={styles.statusLabel} id="wi-availability-heading">
          Your availability:
        </span>{' '}
        <span className={styles.statusBadge} data-availability={status}>
          {status === 'unknown' ? 'Not known' : AVAILABILITY_TEXT[status].label}
        </span>{' '}
        {INBOX_AVAILABILITY_TEXT[status]}
      </p>
      <p className={styles.fieldHint}>
        {AVAILABILITY_SCOPE}{' '}
        <Link to={WORKER_PROFILE.path}>Change it on your profile</Link>
      </p>
    </section>
  )
}

function InboxBody({
  inbox,
  zones,
  categories,
  acting,
  busy,
  onAct,
  onRetry,
  confirming,
  onOpenConfirm,
  onCloseConfirm,
  consent,
  onOpenAccept,
  onSubmitConsent,
  onCloseConsent,
  customers,
  onRetryCustomer,
}: {
  inbox: InboxState
  zones: Zone[]
  categories: Category[]
  acting: { requestId: string; action: Action } | null
  busy: boolean
  onAct: (request: MarketplaceServiceRequest, action: ConfirmedAction) => void
  onRetry: () => void
  confirming: { requestId: string; action: ConfirmedAction } | null
  onOpenConfirm: (request: MarketplaceServiceRequest, action: ConfirmedAction) => void
  onCloseConfirm: () => void
  consent: Consent | null
  onOpenAccept: (request: MarketplaceServiceRequest) => void
  onSubmitConsent: (request: MarketplaceServiceRequest, choice: AcceptChoice) => void
  onCloseConsent: () => void
  customers: Record<string, CustomerDetails>
  onRetryCustomer: (requestId: string) => void
}) {
  if (inbox.status === 'loading') return <LoadingState label="Loading your inbox…" minHeight={160} />
  if (inbox.status === 'error') {
    if (inbox.notFound) {
      return (
        <EmptyState title="Your worker profile wasn’t found.">
          The marketplace no longer has the worker profile for this account. Sign out and back in, or contact support.
        </EmptyState>
      )
    }
    return (
      <ErrorState
        title="We couldn’t load this inbox."
        message={inbox.offline ? `${inbox.message} For developers: start the backend with python -m demo.app.` : inbox.message}
        onRetry={onRetry}
        minHeight={160}
      />
    )
  }
  if (inbox.requests.length === 0) {
    return (
      <EmptyState title="Your inbox is empty.">
        No customer has sent you a request yet, and you have no accepted jobs in progress. Use Refresh to check again.
      </EmptyState>
    )
  }
  return (
    <ul className={styles.inboxList} aria-label="Requests in your inbox, most recent first">
      {inbox.requests.map((request) => (
        <li key={request.id}>
          <InboxItem
            request={request}
            zones={zones}
            categories={categories}
            pending={acting?.requestId === request.id ? acting.action : null}
            disabled={busy}
            onAct={onAct}
            // A confirmation shows only while the request still has the
            // status its action is valid from (a stale one never renders).
            confirmAction={
              confirming?.requestId === request.id && request.status === VALID_FROM[confirming.action] ? confirming.action : null
            }
            onOpenConfirm={onOpenConfirm}
            onCloseConfirm={onCloseConfirm}
            // Consent shows only while the request is still waiting for this worker.
            consentStep={consent?.requestId === request.id && request.status === 'REQUESTED' ? consent.step : null}
            onOpenAccept={onOpenAccept}
            onSubmitConsent={onSubmitConsent}
            onCloseConsent={onCloseConsent}
            // A customer's name only for a job shown as ACCEPTED, as its own endpoint answered.
            customer={request.status === 'ACCEPTED' ? (customers[request.id] ?? null) : null}
            onRetryCustomer={onRetryCustomer}
          />
        </li>
      ))}
    </ul>
  )
}

function InboxItem({
  request,
  zones,
  categories,
  pending,
  disabled,
  onAct,
  confirmAction,
  onOpenConfirm,
  onCloseConfirm,
  consentStep,
  onOpenAccept,
  onSubmitConsent,
  onCloseConsent,
  customer,
  onRetryCustomer,
}: {
  request: MarketplaceServiceRequest
  zones: Zone[]
  categories: Category[]
  pending: Action | null
  disabled: boolean
  onAct: (request: MarketplaceServiceRequest, action: ConfirmedAction) => void
  confirmAction: ConfirmedAction | null
  onOpenConfirm: (request: MarketplaceServiceRequest, action: ConfirmedAction) => void
  onCloseConfirm: () => void
  consentStep: ConsentStep | null
  onOpenAccept: (request: MarketplaceServiceRequest) => void
  onSubmitConsent: (request: MarketplaceServiceRequest, choice: AcceptChoice) => void
  onCloseConsent: () => void
  customer: CustomerDetails | null
  onRetryCustomer: (requestId: string) => void
}) {
  const headingId = useId()
  const questionId = useId()
  const detailId = useId()
  const keepRef = useRef<HTMLButtonElement>(null)
  const triggerRefs = useRef<Partial<Record<Action, HTMLButtonElement | null>>>({})
  // Which trigger to give focus back to after "Keep request" / Escape.
  const restoreFocusTo = useRef<Action | null>(null)
  const confirmPending = confirmAction !== null && pending === confirmAction
  const consentOpen = consentStep !== null

  // Opening a confirmation moves focus to the non-destructive choice;
  // closing it without submitting returns focus to the button that opened it.
  useEffect(() => {
    if (confirmAction) {
      keepRef.current?.focus()
    } else if (!consentOpen && restoreFocusTo.current) {
      triggerRefs.current[restoreFocusTo.current]?.focus()
      restoreFocusTo.current = null
    }
  }, [confirmAction, consentOpen])

  function closeConsent() {
    if (consentStep?.step === 'submitting') return
    restoreFocusTo.current = 'accept'
    onCloseConsent()
  }

  function keep() {
    if (confirmPending || !confirmAction) return
    restoreFocusTo.current = confirmAction
    onCloseConfirm()
  }

  function onConfirmKeyDown(event: KeyboardEvent) {
    if (event.key === 'Escape') {
      event.stopPropagation()
      keep()
    }
  }

  const urgency = URGENCY_OPTIONS.find((o) => o.value === request.urgency)?.label
  // Only the transitions the backend allows from this status.
  const actions: Action[] = request.status === 'REQUESTED' ? ['accept', 'decline'] : request.status === 'ACCEPTED' ? ['complete'] : []
  return (
    <article className={styles.card} aria-labelledby={headingId}>
      <header className={styles.cardHead}>
        <h3 className={styles.inboxDescription} id={headingId}>
          {request.description}
        </h3>
        <span className={styles.statusBadge} data-status={request.status}>
          {request.status === 'REQUESTED' ? 'Waiting for you' : STATUS_LABEL[request.status]}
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
      <dl className={styles.detailList}>
        {customer ? <CustomerName requestId={request.id} details={customer} onRetry={onRetryCustomer} /> : null}
        {request.requestedAt ? (
          <div>
            <dt>Sent to you</dt>
            <dd>{dateTime(request.requestedAt)}</dd>
          </div>
        ) : null}
        {request.acceptedAt ? (
          <div>
            <dt>You accepted</dt>
            <dd>{dateTime(request.acceptedAt)}</dd>
          </div>
        ) : null}
      </dl>
      {consentStep ? (
        <ConsentPanel
          request={request}
          step={consentStep}
          disabled={disabled}
          onSubmit={onSubmitConsent}
          onClose={closeConsent}
          onRetryPhone={onOpenAccept}
        />
      ) : confirmAction ? (
        <div
          className={`${styles.statusActions} ${styles.inlineConfirm}`}
          role="group"
          aria-labelledby={questionId}
          aria-describedby={detailId}
          onKeyDown={onConfirmKeyDown}
        >
          <p className={styles.confirmQuestion} id={questionId}>
            {CONFIRM[confirmAction].question}
          </p>
          <p className={styles.confirmDetail} id={detailId}>
            {CONFIRM[confirmAction].detail}
          </p>
          <button
            type="button"
            className={styles.primaryButton}
            onClick={() => onAct(request, confirmAction)}
            disabled={disabled}
            aria-busy={confirmPending}
          >
            {confirmPending ? ACTION[confirmAction].pending : CONFIRM[confirmAction].confirm}
          </button>
          <button type="button" className={styles.secondaryButton} onClick={keep} disabled={confirmPending} ref={keepRef}>
            Keep request
          </button>
        </div>
      ) : actions.length > 0 ? (
        <footer className={styles.cardFoot}>
          <div className={styles.actions}>
            {actions.map((action) => (
              <button
                key={action}
                type="button"
                className={action === 'decline' ? styles.secondaryButton : styles.primaryButton}
                ref={(el) => {
                  triggerRefs.current[action] = el
                }}
                // Every action asks first (no request sent yet): accept for consent to share the contact phone.
                onClick={() => (action === 'accept' ? onOpenAccept(request) : onOpenConfirm(request, action))}
                disabled={disabled}
                aria-busy={pending === action}
                aria-describedby={headingId}
              >
                {pending === action ? ACTION[action].pending : ACTION[action].label}
              </button>
            ))}
          </div>
        </footer>
      ) : null}
    </article>
  )
}

/** The accepted job's customer name: shown only from its endpoint's
 * success; every other answer shows no name. */
function CustomerName({ requestId, details, onRetry }: { requestId: string; details: CustomerDetails; onRetry: (requestId: string) => void }) {
  return (
    <div>
      <dt>Customer</dt>
      <dd>
        {details.status === 'ready' ? (
          details.name
        ) : details.status === 'error' ? (
          <>
            {details.message}{' '}
            <button type="button" className={styles.secondaryButton} onClick={() => onRetry(requestId)}>
              Try again
            </button>
          </>
        ) : (
          CUSTOMER_DETAILS_TEXT[details.status]
        )}
      </dd>
    </div>
  )
}

/** Accepting a job: the worker sees the exact phone that would be shared
 * and agrees to it, or — only after the backend said sharing isn't
 * possible for this job — accepts without sharing. One choice per step;
 * nothing is sent until its button is pressed. */
function ConsentPanel({
  request,
  step,
  disabled,
  onSubmit,
  onClose,
  onRetryPhone,
}: {
  request: MarketplaceServiceRequest
  step: ConsentStep
  disabled: boolean
  onSubmit: (request: MarketplaceServiceRequest, choice: AcceptChoice) => void
  onClose: () => void
  onRetryPhone: (request: MarketplaceServiceRequest) => void
}) {
  const questionId = useId()
  const detailId = useId()
  const firstRef = useRef<HTMLButtonElement>(null)
  const submitting = step.step === 'submitting'
  const choice = offeredChoice(step)

  // Each new step moves focus into the panel (its safe choice first: "Not now").
  useEffect(() => {
    firstRef.current?.focus()
  }, [step.step])

  let question: string
  let detail: string | null = null
  if (step.step === 'checking-phone') question = step.phoneChanged ? CONSENT_TEXT.phoneChanged : 'Checking the contact phone on your profile…'
  else if (step.step === 'phone-error') {
    question = 'Your contact phone couldn’t be checked'
    detail = step.message
  } else if (step.step === 'confirm') {
    question = CONSENT_TEXT.question
    detail = CONSENT_TEXT.detail(step.phone)
  } else if (step.step === 'no-sharing-possible') {
    question = CONSENT_TEXT.noShareQuestion
    detail = CONSENT_TEXT.noShareDetail
  } else if (step.step === 'outcome-unknown') {
    question = 'We couldn’t confirm this acceptance'
    detail = `${step.message} ${CONSENT_TEXT.retry(step.answer)}`
  } else {
    question = step.answer.shareContact ? 'Accepting and sharing your contact phone…' : 'Accepting without sharing…'
  }

  const label = choice === null ? null : step.step === 'outcome-unknown' ? 'Try again' : choice === 'share' ? CONSENT_TEXT.confirm : CONSENT_TEXT.noShareConfirm

  return (
    <div
      className={`${styles.statusActions} ${styles.inlineConfirm}`}
      role="group"
      aria-labelledby={questionId}
      aria-describedby={detail ? detailId : undefined}
      aria-busy={submitting || step.step === 'checking-phone'}
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          event.stopPropagation()
          onClose()
        }
      }}
    >
      {step.step === 'confirm' && step.phoneChanged ? (
        <p className={styles.cardError} role="alert">
          {CONSENT_TEXT.phoneChanged}
        </p>
      ) : null}
      <p className={styles.confirmQuestion} id={questionId}>
        {question}
      </p>
      {detail ? (
        <p className={styles.confirmDetail} id={detailId}>
          {detail}
        </p>
      ) : null}
      {step.step === 'confirm' ? <p className={styles.fieldHint}>{CONSENT_TEXT.phoneNote}</p> : null}
      {step.step === 'phone-error' ? (
        <button type="button" className={styles.primaryButton} onClick={() => onRetryPhone(request)} disabled={disabled}>
          Check again
        </button>
      ) : null}
      {choice !== null && label !== null ? (
        <button type="button" className={styles.primaryButton} onClick={() => onSubmit(request, choice)} disabled={disabled}>
          {label}
        </button>
      ) : null}
      <button type="button" className={styles.secondaryButton} onClick={onClose} disabled={submitting} ref={firstRef}>
        Not now
      </button>
    </div>
  )
}
