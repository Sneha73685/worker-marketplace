import { useEffect, useId, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'
import { Link } from 'react-router-dom'
import { EmptyState, ErrorState, LoadingState } from '../ui/StateViews'
import {
  acceptServiceRequest,
  completeServiceRequest,
  declineServiceRequest,
  getServiceRequest,
  getWorkerInbox,
  listDemoWorkers,
  MarketplaceApiError,
} from '../lib/api'
import { categoryLabel, zoneName } from '../lib/derive'
import { dateTime, rupees } from '../lib/format'
import type { Category, MarketplaceServiceRequest, PublicWorkerProfile, ServiceRequestStatus, Zone } from '../lib/types'
import { useReference } from '../stages/shared/useReference'
import { MARKETPLACE } from '../app/stages'
import { STATUS_LABEL, URGENCY_OPTIONS } from './labels'
import styles from './Marketplace.module.css'

/** Marketplace worker IDs are UUIDs (marketplace/db.py). */
const WORKER_ID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

/** The statuses the backend's inbox query returns (db.WORKER_INBOX_STATUSES). */
const INBOX_STATUSES: readonly ServiceRequestStatus[] = ['REQUESTED', 'ACCEPTED']

type Action = 'accept' | 'decline' | 'complete'

/** Actions that change the request irreversibly for this worker: the
 * page asks for an inline confirmation first. Accept stays direct. */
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
  accept: { call: acceptServiceRequest, label: 'Accept', pending: 'Accepting…', verb: 'accepted' },
  decline: { call: declineServiceRequest, label: 'Decline', pending: 'Declining…', verb: 'declined' },
  complete: { call: completeServiceRequest, label: 'Mark as completed', pending: 'Completing…', verb: 'completed' },
} as const

type InboxState =
  | { status: 'idle' }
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
function successText(action: Action, request: MarketplaceServiceRequest): string {
  const job = `“${shortText(request.description)}”`
  if (action === 'accept') return `You accepted ${job}. It stays in your inbox until you mark it as completed.`
  if (action === 'decline') return `You declined ${job}. It’s open for the customer again and has left your inbox.`
  return `You marked ${job} as completed. Completed jobs leave your inbox.`
}

/**
 * Worker Inbox — the requests customers have sent to one worker (REQUESTED)
 * and the jobs they've accepted (ACCEPTED), with the backend's accept /
 * decline / complete actions. Actions are offered only for the statuses
 * the backend allows them from; the page shows a change only once the
 * backend returns the updated request.
 *
 * TEMPORARY, UNAUTHENTICATED: there is no worker sign-in. The worker is
 * chosen by typing their worker ID, which is kept in component state only
 * (never in the URL), and nothing verifies that the person typing it is
 * that worker.
 */
export function WorkerInboxView() {
  const { zones, categories } = useReference()
  const [idInput, setIdInput] = useState('')
  const [idError, setIdError] = useState<string | null>(null)
  const [workerId, setWorkerId] = useState<string | null>(null)
  const [inbox, setInbox] = useState<InboxState>({ status: 'idle' })
  const [refreshing, setRefreshing] = useState(false)
  const [acting, setActing] = useState<{ requestId: string; action: Action } | null>(null)
  const [feedback, setFeedback] = useState<Feedback | null>(null)
  const [announcement, setAnnouncement] = useState('')
  // At most one open confirmation, scoped to one request and one action.
  const [confirming, setConfirming] = useState<{ requestId: string; action: ConfirmedAction } | null>(null)

  const actingRef = useRef(false)
  const controllerRef = useRef<AbortController | null>(null)
  const headingRef = useRef<HTMLHeadingElement>(null)
  const focusHeading = useRef(false)
  const ids = { workerId: useId(), hint: useId(), error: useId() }

  useEffect(() => () => controllerRef.current?.abort(), [])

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

  async function load(id: string, { keepList }: { keepList: boolean }) {
    const signal = begin()
    setConfirming(null)
    if (keepList) setRefreshing(true)
    else setInbox({ status: 'loading' })
    try {
      const result = await getWorkerInbox(id, signal)
      setInbox({ status: 'ready', requests: result.serviceRequests })
      if (!keepList) focusHeading.current = true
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

  function openInbox(event: FormEvent) {
    event.preventDefault()
    const id = idInput.trim()
    if (!WORKER_ID_PATTERN.test(id)) {
      setIdError('Enter a worker ID like 3f2b8c1e-4a5d-4e6f-9a7b-1c2d3e4f5a6b (32 letters and digits with hyphens).')
      document.getElementById(ids.workerId)?.focus()
      return
    }
    openFor(id)
  }

  function openFor(id: string) {
    setIdInput(id)
    setIdError(null)
    setFeedback(null)
    setWorkerId(id)
    void load(id, { keepList: false })
  }

  /** Re-read the inbox and the acted-on request after a refused action, and
   * say what state the request is actually in now. */
  async function explainConflict(request: MarketplaceServiceRequest, action: Action, signal: AbortSignal, id: string) {
    let text = `This request can’t be ${ACTION[action].verb} any more.`
    try {
      const current = await getServiceRequest(request.id, signal)
      text =
        current.requestedWorkerId !== id
          ? `This request is no longer assigned to you (its status is now “${STATUS_LABEL[current.status]}”).`
          : `This request is now “${STATUS_LABEL[current.status]}”, so it can’t be ${ACTION[action].verb}.`
    } catch (error) {
      if (signal.aborted) return
      if (error instanceof MarketplaceApiError && error.code === 'service_request_not_found') text = 'This request no longer exists.'
    }
    try {
      const fresh = await getWorkerInbox(id, signal)
      setInbox({ status: 'ready', requests: fresh.serviceRequests })
      text += ' Your inbox has been updated.'
    } catch {
      if (signal.aborted) return
      text += ' Use Refresh to update your inbox.'
    }
    setFeedback({ kind: 'error', text })
  }

  async function act(request: MarketplaceServiceRequest, action: Action) {
    if (!workerId || actingRef.current) return
    if (action !== 'accept') {
      // Only an open, still-valid confirmation for this exact request may submit.
      const current = inbox.status === 'ready' ? inbox.requests.find((r) => r.id === request.id) : undefined
      if (confirming?.requestId !== request.id || confirming.action !== action || current?.status !== VALID_FROM[action]) {
        setConfirming(null)
        return
      }
    } else {
      setConfirming(null)
    }
    actingRef.current = true
    const id = workerId
    const signal = begin()
    setActing({ requestId: request.id, action })
    setFeedback(null)
    setAnnouncement(`${ACTION[action].pending.replace('…', '')} request…`)
    try {
      const updated = await ACTION[action].call(request.id, id, signal)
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
    } catch (error) {
      if (signal.aborted) return
      setAnnouncement('')
      const api = error instanceof MarketplaceApiError ? error : null
      if (api && (api.status === 409 || api.code === 'service_request_not_found')) {
        focusHeading.current = true
        await explainConflict(request, action, signal, id)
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
    setConfirming({ requestId: request.id, action })
  }

  const busy = acting !== null || refreshing || inbox.status === 'loading'

  return (
    <>
      <title>Worker inbox — Worker Marketplace</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Development preview</span>
            <Link to={MARKETPLACE.path} className={styles.workbenchLink}>
              <span aria-hidden="true">← </span>Customer marketplace
            </Link>
          </div>
          <h1 className={styles.title}>Worker inbox</h1>
          <p className={styles.lede}>Requests customers have sent you, and the jobs you’ve accepted.</p>
        </header>

        {import.meta.env.DEV ? (
          <DemoWorkerPicker zones={zones} categories={categories} selectedId={workerId} disabled={busy} onSelect={openFor} />
        ) : null}

        <form className={styles.requestForm} onSubmit={openInbox} noValidate aria-label="Open a worker inbox">
          <div className={styles.field}>
            <label htmlFor={ids.workerId} className={styles.label}>
              Worker ID
            </label>
            <div className={styles.inlineForm}>
              <input
                id={ids.workerId}
                className={styles.input}
                type="text"
                autoComplete="off"
                spellCheck={false}
                value={idInput}
                onChange={(e) => {
                  setIdInput(e.target.value)
                  if (idError) setIdError(null)
                }}
                aria-invalid={idError ? true : undefined}
                aria-describedby={idError ? `${ids.error} ${ids.hint}` : ids.hint}
                required
              />
              <button type="submit" className={styles.submit} disabled={busy}>
                Open inbox
              </button>
            </div>
            {idError ? (
              <p className={styles.fieldError} id={ids.error}>
                {idError}
              </p>
            ) : null}
            <p className={styles.fieldHint} id={ids.hint}>
              Temporary: there’s no worker sign-in yet, so the inbox is opened with the worker ID returned when the worker profile was created. It isn’t
              verified — anyone with an ID can open that inbox. The ID isn’t saved or put in the page address.
            </p>
          </div>
        </form>

        <p className="visually-hidden" role="status" aria-live="polite">
          {announcement}
        </p>

        {workerId && inbox.status !== 'idle' ? (
          <section className={styles.results} aria-labelledby="wi-heading">
            <div className={styles.resultsHead}>
              <h2 className={styles.resultsTitle} id="wi-heading" ref={headingRef} tabIndex={-1}>
                Your requests
              </h2>
              <p className={styles.resultsSub}>
                Worker <span className="num">{workerId.slice(0, 8)}…</span>
              </p>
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
              onRetry={() => void load(workerId, { keepList: false })}
            />

            {inbox.status === 'ready' ? (
              <div className={styles.resultsActions}>
                <button
                  type="button"
                  className={styles.secondaryButton}
                  onClick={() => {
                    setFeedback(null)
                    void load(workerId, { keepList: true })
                  }}
                  disabled={busy}
                  aria-busy={refreshing}
                >
                  {refreshing ? 'Refreshing…' : 'Refresh'}
                </button>
                <span className={styles.poolNote}>Only requests waiting for you and jobs you’ve accepted are shown.</span>
              </div>
            ) : null}
          </section>
        ) : null}
      </div>
    </>
  )
}

type DemoWorkersState =
  | { status: 'loading' }
  | { status: 'ready'; workers: PublicWorkerProfile[] }
  | { status: 'error'; message: string }

/**
 * DEVELOPMENT ONLY (rendered under import.meta.env.DEV): the fictional
 * demo workers seeded by
 * `python -m marketplace.demo_seed --allow-demo-data`, from the backend's
 * /dev/demo-workers — so their inboxes can be opened without copying a
 * UUID. Choosing one is not signing in as them.
 */
function DemoWorkerPicker({
  zones,
  categories,
  selectedId,
  disabled,
  onSelect,
}: {
  zones: Zone[]
  categories: Category[]
  selectedId: string | null
  disabled: boolean
  onSelect: (workerId: string) => void
}) {
  const [state, setState] = useState<DemoWorkersState>({ status: 'loading' })
  const ids = { select: useId(), hint: useId() }

  useEffect(() => {
    const controller = new AbortController()
    listDemoWorkers(controller.signal).then(
      (workers) => setState({ status: 'ready', workers }),
      (error) => {
        if (!controller.signal.aborted) setState({ status: 'error', message: errorMessage(error) })
      },
    )
    return () => controller.abort()
  }, [])

  let body
  if (state.status === 'loading') {
    body = <p className={styles.fieldHint}>Loading demo workers…</p>
  } else if (state.status === 'error') {
    body = <p className={styles.fieldHint}>Demo workers couldn’t be loaded ({state.message}). You can still enter a worker ID below.</p>
  } else if (state.workers.length === 0) {
    body = (
      <p className={styles.fieldHint}>
        No demo workers in this database yet. From the repository root run <code>python -m marketplace.demo_seed --allow-demo-data</code>, then reload this page.
      </p>
    )
  } else {
    const selected = state.workers.some((w) => w.id === selectedId) ? selectedId! : ''
    body = (
      <>
        <select
          id={ids.select}
          className={styles.select}
          value={selected}
          disabled={disabled}
          aria-describedby={ids.hint}
          onChange={(e) => {
            if (e.target.value) onSelect(e.target.value)
          }}
        >
          <option value="">Choose a demo worker…</option>
          {state.workers.map((w) => (
            <option key={w.id} value={w.id}>
              {w.name} — {categoryLabel(categories, w.categoryId)}, {zoneName(zones, w.zoneId)}
              {w.availability === 'unavailable' ? ' (unavailable)' : ''}
            </option>
          ))}
        </select>
        <p className={styles.fieldHint} id={ids.hint}>
          Fictional profiles from the development seed. Choosing one opens their real inbox; it doesn’t sign you in as them.
        </p>
      </>
    )
  }

  return (
    <div className={styles.field}>
      <label htmlFor={state.status === 'ready' && state.workers.length > 0 ? ids.select : undefined} className={styles.label}>
        Demo worker <span className={styles.demoBadge}>Development only</span>
      </label>
      {body}
    </div>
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
}: {
  inbox: InboxState
  zones: Zone[]
  categories: Category[]
  acting: { requestId: string; action: Action } | null
  busy: boolean
  onAct: (request: MarketplaceServiceRequest, action: Action) => void
  onRetry: () => void
  confirming: { requestId: string; action: ConfirmedAction } | null
  onOpenConfirm: (request: MarketplaceServiceRequest, action: ConfirmedAction) => void
  onCloseConfirm: () => void
}) {
  if (inbox.status === 'idle') return null
  if (inbox.status === 'loading') return <LoadingState label="Loading your inbox…" minHeight={160} />
  if (inbox.status === 'error') {
    if (inbox.notFound) {
      return (
        <EmptyState title="No worker has this ID.">
          Check the worker ID and try again. Worker IDs are returned when a worker profile is created.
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
}: {
  request: MarketplaceServiceRequest
  zones: Zone[]
  categories: Category[]
  pending: Action | null
  disabled: boolean
  onAct: (request: MarketplaceServiceRequest, action: Action) => void
  confirmAction: ConfirmedAction | null
  onOpenConfirm: (request: MarketplaceServiceRequest, action: ConfirmedAction) => void
  onCloseConfirm: () => void
}) {
  const headingId = useId()
  const questionId = useId()
  const detailId = useId()
  const keepRef = useRef<HTMLButtonElement>(null)
  const triggerRefs = useRef<Partial<Record<Action, HTMLButtonElement | null>>>({})
  // Which trigger to give focus back to after "Keep request" / Escape.
  const restoreFocusTo = useRef<ConfirmedAction | null>(null)
  const confirmPending = confirmAction !== null && pending === confirmAction

  // Opening a confirmation moves focus to the non-destructive choice;
  // closing it without submitting returns focus to the button that opened it.
  useEffect(() => {
    if (confirmAction) {
      keepRef.current?.focus()
    } else if (restoreFocusTo.current) {
      triggerRefs.current[restoreFocusTo.current]?.focus()
      restoreFocusTo.current = null
    }
  }, [confirmAction])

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
      {confirmAction ? (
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
                // Accept is direct; decline and complete ask first (no request sent yet).
                onClick={() => (action === 'accept' ? onAct(request, action) : onOpenConfirm(request, action))}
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
