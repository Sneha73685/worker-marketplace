import { useEffect, useId, useRef, useState } from 'react'
import type { FormEvent, ReactNode, RefObject } from 'react'
import { Link } from 'react-router-dom'
import { CUSTOMER_REQUESTS } from '../app/stages'
import { EmptyState, ErrorState, LoadingState } from '../ui/StateViews'
import {
  cancelServiceRequest,
  createServiceRequest,
  getLatestRecommendations,
  getServiceRequest,
  getServiceRequestByIdempotencyKey,
  MarketplaceApiError,
  requestWorker,
} from '../lib/api'
import { categoryLabel, zoneName } from '../lib/derive'
import { dateTime, rupees } from '../lib/format'
import type {
  Category,
  MarketplaceRecommendations,
  MarketplaceServiceRequest,
  Zone,
} from '../lib/types'
import { useReference } from '../stages/shared/useReference'
import { STATUS_LABEL, URGENCY_OPTIONS } from './labels'
import { DESCRIPTION_MAX, FIELD_ORDER, initialForm, NOT_SURE, validate } from './requestForm'
import type { FieldErrors, FormState, ValidRequest } from './requestForm'
import { canSearchAgain, generateOnce, loadStoredSet, recommendationApi, resultAfterSearch, searchAgain } from './recommendationActions'
import { submitAction } from './pendingSubmission'
import type { PendingState, Resolution, SubmissionApi } from './pendingSubmission'
import type { PendingRequestPayload } from './requestRecovery'
import { readAccountRecovery, recoveryOwner, restoreOwnedRequest, settleOwnedPending, startSubmission } from './accountRecovery'
import type { CustomerAccount, RestoreApi, SavedRequest, Settled } from './accountRecovery'
import { customerSessionLost } from './access'
import { useMarketplaceSession } from './sessionContext'
import { AssignedWorker } from './AssignedWorker'
import { bindAssignment } from './jobHandoff'
import { WorkerCard } from './WorkerCard'
import styles from './Marketplace.module.css'

type RecommendationsState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'ready'; data: MarketplaceRecommendations }
  | { status: 'error'; message: string }

/** Restoring this tab's saved request after a reload (see requestRecovery). */
type RecoveryState =
  | { status: 'none' }
  | { status: 'restoring' }
  /** Transient failure: the saved record is kept and the customer can retry. */
  | { status: 'failed'; message: string; offline: boolean }
  /** The saved request no longer exists or isn't this customer's: record cleared. */
  | { status: 'lost' }

/** This account's own pending record can't be read, and is never overwritten. */
/** This tab's request records can't be read or written: the page fails
 * closed. Fixed wording — never a stored value or a raw error. */
const STORAGE_MESSAGE =
  'This tab can’t read or save your request records right now, so sending is paused to avoid a duplicate request. Don’t send this request again from this tab until that’s fixed: allow this site’s storage in your browser, then reload the page.'

const BLOCKED_MESSAGE =
  'New requests are paused in this tab: an unfinished request saved here couldn’t be read, and it won’t be replaced. Open the marketplace in a new tab to start over.'

const OFFLINE_HINT = 'For developers: start the backend from the repository root with python -m demo.app.'

/** A call refused because the session was lost (access.ts
 * customerSessionLost): the session is being re-checked, and nothing is
 * retried or sent again on its own. Fixed wording. */
const SESSION_LOST_MESSAGE =
  'Your sign-in may have changed, so this wasn’t done and nothing was sent again. We’re checking who’s signed in — if you’re still signed in, try again.'

/** The same, for a submission that stays pending (same key, same payload). */
const PENDING_SESSION_LOST_MESSAGE =
  'Your sign-in may have changed, so your request couldn’t be confirmed. It’s still saved in this tab, unchanged, and won’t be sent again until you press “Retry sending request”. We’re checking who’s signed in.'

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.'
}

/** A failed recommendation load. The recommender being unavailable (503)
 * is a different outcome from a successful run that found no eligible
 * workers, which is rendered as an empty result, not an error. */
function recommendationErrorMessage(error: unknown): string {
  if (error instanceof MarketplaceApiError && error.code === 'recommender_unavailable') {
    const message = 'Worker recommendations are temporarily unavailable. Your request is saved — try again in a moment.'
    return import.meta.env.DEV
      ? `${message} For developers: the recommender is installed once the research context is built; start the backend with python -m demo.app.`
      : message
  }
  return errorMessage(error)
}

/** A failed request-worker call, in words a customer can act on. */
function requestErrorMessage(error: unknown): string {
  if (!(error instanceof MarketplaceApiError)) return errorMessage(error)
  switch (error.code) {
    case 'worker_not_available':
      return 'This worker isn’t available right now. Refresh the recommendations or choose another worker.'
    case 'worker_not_eligible':
      return 'This worker no longer covers this request (their service or area changed). Refresh the recommendations or choose another worker.'
    case 'worker_not_found':
      return 'This worker’s profile is no longer on the marketplace. Choose another worker.'
    case 'request_not_open':
      return 'This request already has a worker, or is no longer open, so another worker can’t be requested.'
    case 'worker_not_requestable':
      return 'This worker can’t receive requests right now. Choose another worker.'
    case 'worker_request_cooldown':
      return 'This worker recently declined this request. Choose another worker.'
    case 'daily_worker_request_limit':
      return 'You’ve requested the most workers allowed for today. Please try again later.'
    case 'recommender_unavailable':
      return 'The marketplace can’t check worker availability right now. Please try again in a moment.'
    default:
      return error.message
  }
}

/** Why a submission was refused for good, in words a customer can act on. */
function rejectionMessage(error: MarketplaceApiError): string {
  // The signed-in customer's profile is gone from the marketplace (400).
  if (error.code === 'unknown_customer') return 'The marketplace no longer has your customer profile, so the request wasn’t sent. Sign out and back in, or contact support.'
  return error.message
}

function isOffline(error: unknown): boolean {
  return error instanceof MarketplaceApiError && error.status === null
}

/** The backend calls the submission protocol makes (pendingSubmission.ts). */
const SUBMISSION_API: SubmissionApi = { lookup: getServiceRequestByIdempotencyKey, create: createServiceRequest }

/** The statuses the backend lets a customer cancel from (marketplace/db.py
 * CUSTOMER_CANCELLABLE_STATUSES): every one that is not final, so a worker
 * who never answers or never finishes cannot strand a request. */
const CANCELLABLE_STATUSES: readonly MarketplaceServiceRequest['status'][] = ['OPEN', 'REQUESTED', 'ACCEPTED']

/** Why a submission is still unconfirmed, in words a customer can act on. */
function unresolvedMessage(resolution: Extract<Resolution, { kind: 'unresolved' }>): { message: string; offline: boolean } {
  switch (resolution.reason) {
    case 'orphaned':
      return {
        message:
          'An unfinished request saved in this tab could not be read, and the marketplace hasn’t received it yet. To avoid sending a duplicate, this tab won’t send a new request until it is found. Press “Check again” in a moment, or open the marketplace in a new tab to start over.',
        offline: false,
      }
    case 'storage-unavailable':
      // The notice above the form explains; this only says what happened.
      return { message: 'Nothing was sent: this tab can’t save request records right now.', offline: false }
    case 'not-owned':
      return {
        message:
          'An unfinished request saved in this tab couldn’t be confirmed as yours, so it hasn’t been shown or sent again. It has been left as it was.',
        offline: false,
      }
    case 'inconsistent':
      return {
        message:
          'The marketplace’s answer doesn’t match the request saved in this tab, so it isn’t shown. To avoid sending a duplicate, this tab won’t send a new request. Try again in a moment, or open the marketplace in a new tab to start over.',
        offline: false,
      }
    case 'ambiguous':
      return {
        message: `${errorMessage(resolution.error)} We couldn’t confirm whether your request was received, so it is kept in this tab: press “Retry sending request” to finish sending it. It won’t be sent twice.`,
        offline: isOffline(resolution.error),
      }
  }
}

function samePayload(a: PendingRequestPayload, b: PendingRequestPayload): boolean {
  return a.description === b.description && a.zoneId === b.zoneId && a.categoryId === b.categoryId && a.budget === b.budget && a.urgency === b.urgency
}


/**
 * The Marketplace — the customer-facing product surface, on REAL
 * marketplace records (marketplace.db), not the research world's simulated
 * tasks, for the signed-in customer (`account`, from RequireRole).
 * Submitting creates a service request for that customer, then asks
 * the backend for a new stored recommendation set; Refresh re-reads the
 * request and the latest stored set (it does not re-rank). Requesting a
 * worker sends them the request (REQUESTED); it is not an acceptance.
 *
 * The customer ID sent is ALWAYS the session's customer profile ID — never
 * one typed or read from storage. IDs live in component state — never in
 * the URL. The current request is also kept in this tab's sessionStorage
 * so a reload restores it from the backend, and so is an unconfirmed
 * submission; both are scoped to the signed-in account
 * (accountRecovery.ts): another account's records are never read, used,
 * replaced or removed here. The page is keyed by account, so nothing in
 * memory carries over from one account to the next.
 *
 * Creation is idempotent (pendingSubmission.ts): each new submission gets
 * an Idempotency-Key, stored with its exact payload before the POST is
 * sent. Until its outcome is known it stays pending — across failures,
 * reloads and sign-outs — and Submit (and recovery after a reload)
 * re-sends that same key and payload instead of anything new, so a lost
 * response or a retry can never create a second request.
 *
 * Binding the page to the signed-in customer is not itself authorization:
 * the backend enforces it, acting only for the session's own customer.
 */
export function MarketplaceView({ account }: { account: CustomerAccount }) {
  const { zones, categories } = useReference()
  // The shared sign-in session (not `session` below, which is this page's
  // request): only asked to re-check who is signed in — after a lost
  // session, or before a 404 may release this account's saved request.
  const auth = useMarketplaceSession()
  const [assignmentCalls] = useState(() => bindAssignment(account))
  // Who this page acts for: from the session, fixed for this mount (the
  // page is keyed by account).
  const [owner] = useState(() => recoveryOwner(account))
  const [form, setForm] = useState<FormState>(() => initialForm(account.profile.zoneId, zones.map((z) => z.zoneId)))
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({})
  // 'confirming': finishing an earlier, unconfirmed submission.
  const [submitting, setSubmitting] = useState<null | 'request' | 'confirming' | 'recommendations'>(null)
  const [formError, setFormError] = useState<{ message: string; offline: boolean } | null>(null)
  // The real records this page is working with: component state only.
  const [session, setSession] = useState<{ customerId: string; request: MarketplaceServiceRequest } | null>(null)
  const serviceRequest = session?.request ?? null
  const [recs, setRecs] = useState<RecommendationsState>({ status: 'idle' })
  const [refreshing, setRefreshing] = useState(false)
  const [refreshError, setRefreshError] = useState<string | null>(null)
  // Search again: a fresh POST for an empty result (refresh stays read-only).
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState<{ message: string; uncertain: boolean } | null>(null)
  const [requesting, setRequesting] = useState<string | null>(null)
  const [requestError, setRequestError] = useState<{ workerId: string; message: string } | null>(null)
  const [announcement, setAnnouncement] = useState('')
  // Customer cancellation: 'confirming' shows the inline confirmation;
  // 'cancelling' while the backend call is in flight.
  const [cancelStep, setCancelStep] = useState<'idle' | 'confirming' | 'cancelling'>('idle')
  const [cancelError, setCancelError] = useState<string | null>(null)
  // What this tab holds for THIS account, read once on mount — reading
  // changes nothing. Other accounts' records and unlinked legacy ones are
  // not in it (at most `unlinked` says some exist).
  const [stored] = useState(() => readAccountRecovery(owner))
  // This account's saved request; cleared from the ref once restored or found gone.
  const pendingRecovery = useRef<SavedRequest | null>(stored.current)
  // This account's unconfirmed submission (pendingSubmission.ts), if any:
  // kept here — in memory too, so it still works when storage is
  // unavailable. The ref is what the async operations read; the state
  // re-renders the notice and the button.
  const [pending, setPendingState] = useState<PendingState | null>(stored.pending)
  // This tab's records can't be read or written: nothing is sent or
  // recovered (fail closed) until the page is reloaded with storage
  // working. Any submission already pending stays in memory, same key.
  const [storageDown, setStorageDown] = useState(stored.storageUnavailable)
  const pendingRef = useRef<PendingState | null>(pending)
  const [recovery, setRecovery] = useState<RecoveryState>(() =>
    stored.current !== null || pending !== null ? { status: 'restoring' } : { status: 'none' },
  )
  const statusRef = useRef<HTMLDivElement>(null)
  const keepRequestRef = useRef<HTMLButtonElement>(null)
  const cancelButtonRef = useRef<HTMLButtonElement>(null)
  // Set when the confirmation closes without cancelling (Keep request,
  // Escape, or a failed cancel): focus goes back to "Cancel request".
  const restoreCancelFocus = useRef(false)

  const resultsRef = useRef<HTMLHeadingElement>(null)
  const focusResults = useRef(false)
  // The one backend operation in flight (submit, refresh/retry, request
  // worker, cancel). A new operation is refused while one runs — it never
  // aborts it: an aborted POST may already have committed, and the aborted
  // operation's cleanup would be skipped. Only unmounting aborts.
  const opRef = useRef<AbortController | null>(null)

  const ids = {
    description: useId(),
    category: useId(),
    zoneId: useId(),
    budget: useId(),
    urgency: useId(),
    formError: useId(),
  }

  // Cancel any in-flight call when the page goes away. React Fast Refresh
  // also runs this cleanup (then re-runs the effect) on a page that stays
  // mounted with its state, so an aborted operation's `finally` resets its
  // flags whenever the page is still mounted — not only when it wasn't
  // aborted — and releases the slot itself (end), never this cleanup.
  const mountedRef = useRef(false)
  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      opRef.current?.abort()
    }
  }, [])

  // Resolve this tab's pending submission and restore its saved request
  // once, after mount. Deferred so StrictMode's dev-only mount → unmount →
  // mount starts it exactly once (the first timer is cleared before it
  // fires).
  useEffect(() => {
    if (!pendingRecovery.current && !pendingRef.current) return
    const timer = setTimeout(() => void recover(), 0)
    return () => clearTimeout(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Opening the cancel confirmation moves focus into it (to the safe choice);
  // closing it without cancelling returns focus to "Cancel request" — or to
  // the status panel if the request is no longer OPEN, so focus is never lost.
  useEffect(() => {
    if (cancelStep === 'confirming') keepRequestRef.current?.focus()
    else if (cancelStep === 'idle' && restoreCancelFocus.current) {
      restoreCancelFocus.current = false
      ;(cancelButtonRef.current ?? statusRef.current)?.focus()
    }
  }, [cancelStep])

  // Move focus to the results once a new recommendation set is on screen.
  useEffect(() => {
    if (recs.status === 'ready' && focusResults.current) {
      focusResults.current = false
      resultsRef.current?.focus()
    }
  }, [recs])

  /** Whether `error` says the session was lost; if so the session is
   * re-checked (once, however many calls report it). The caller shows
   * SESSION_LOST_MESSAGE and stops: the failed call is never retried, and
   * no record is changed — a pending submission keeps its key and payload,
   * the saved request stays saved. Call it once per error. */
  function lostSession(error: unknown): boolean {
    return customerSessionLost(error, auth)
  }

  /** An unconfirmed submission's message (it stays pending either way). */
  function unresolvedFeedback(resolution: Extract<Resolution, { kind: 'unresolved' }>): { message: string; offline: boolean } {
    if (resolution.reason === 'ambiguous' && lostSession(resolution.error)) return { message: PENDING_SESSION_LOST_MESSAGE, offline: false }
    return unresolvedMessage(resolution)
  }

  /** A failed load of workers, in words a customer can act on. */
  function workersErrorMessage(error: unknown): string {
    return lostSession(error) ? SESSION_LOST_MESSAGE : recommendationErrorMessage(error)
  }

  /** Claim the single operation slot; null if another operation holds it. */
  function begin(): AbortController | null {
    if (opRef.current) return null
    const controller = new AbortController()
    opRef.current = controller
    return controller
  }

  function end(op: AbortController) {
    if (opRef.current === op) opRef.current = null
  }

  /** An interrupted load must not leave a spinner with no way out: show the
   * error state, whose Retry reads the stored set before generating one. */
  function settleInterruptedLoad() {
    setRecs((r) => (r.status === 'loading' ? { status: 'error', message: 'Loading workers was interrupted.' } : r))
  }

  /** Replace the request in the current session with a newer read of it. */
  function setServiceRequest(request: MarketplaceServiceRequest) {
    setSession((s) => (s && s.request.id === request.id ? { ...s, request } : s))
  }

  function update<K extends keyof FormState>(key: K, value: FormState[K]) {
    setForm((f) => ({ ...f, [key]: value }))
    if (key in fieldErrors) setFieldErrors((e) => ({ ...e, [key]: undefined }))
  }

  function setPending(next: PendingState | null) {
    pendingRef.current = next
    setPendingState(next)
  }

  /** Start a NEW logical submission for the signed-in customer: a fresh
   * Idempotency-Key, stored as this account's record with its exact
   * payload before the POST goes out. Only ever called with no submission
   * pending — an unresolved one is resolved, never replaced. If it can't
   * be stored first, nothing is sent. Null if the page went away mid-way
   * (it stays pending). */
  async function sendNew(input: ValidRequest, signal: AbortSignal): Promise<Resolution | null> {
    if (pendingRef.current || stored.pendingSlotBlocked) throw new Error('An earlier request is still unconfirmed; it must be resolved first.')
    const begun = startSubmission(owner, input)
    if (!begun.ok) {
      setStorageDown(true)
      return { kind: 'unresolved', reason: 'storage-unavailable', error: null }
    }
    const started = begun.pending
    setPending(started)
    const settled = await settleOwnedPending(owner, started, SUBMISSION_API, signal, { lookupFirst: false })
    if (!settled) return null
    applySettled(settled)
    return settled.resolution
  }

  /** Apply a settled submission to page state (accountRecovery.ts has
   * already updated this account's records). Adopted: the request becomes
   * this account's current request. Rejected: the submission is over and
   * nothing was created. Unresolved: the same key and payload are kept for
   * the next try (unless an adopted legacy record turned out not to be
   * this customer's: it is no longer this page's to resolve). */
  function applySettled(settled: Settled) {
    setPending(settled.pending)
    const { resolution } = settled
    // Storage failed on the way (a copy that couldn't be stored, or an
    // adopted request that couldn't be saved): pause until reloaded.
    if ((resolution.kind === 'unresolved' && resolution.reason === 'storage-unavailable') || (resolution.kind === 'adopted' && !settled.recoveryWritten)) {
      setStorageDown(true)
    }
    if (resolution.kind === 'adopted') {
      pendingRecovery.current = null
      setRecovery({ status: 'none' })
      setSession({ customerId: owner.customerId, request: resolution.request })
    }
  }

  /** Resolve the pending submission — same key, stored payload: look it up
   * first, and only if nothing is committed yet send the same POST again.
   * Null if the page went away mid-way (everything stays pending). */
  async function settlePending(signal: AbortSignal): Promise<Resolution | null> {
    const current = pendingRef.current
    if (!current) return null
    const settled = await settleOwnedPending(owner, current, SUBMISSION_API, signal, { lookupFirst: true })
    if (!settled) return null
    applySettled(settled)
    return settled.resolution
  }

  /** The workers for an adopted request: its latest stored set, or — only
   * if none was ever stored and it is still OPEN — a newly generated one. */
  async function loadWorkers(request: MarketplaceServiceRequest, signal: AbortSignal): Promise<'ready' | 'idle' | 'error' | 'aborted'> {
    setRecs({ status: 'loading' })
    try {
      let latest: MarketplaceRecommendations
      try {
        latest = await getLatestRecommendations(request.id, signal)
      } catch (error) {
        const noneStored = error instanceof MarketplaceApiError && error.code === 'recommendation_not_found'
        if (!noneStored) throw error
        if (request.status !== 'OPEN') {
          setRecs({ status: 'idle' })
          return 'idle'
        }
        latest = await generateOnce(recommendationApi, request.id, signal)
      }
      setServiceRequest(latest.request)
      setRecs({ status: 'ready', data: latest })
      focusResults.current = true
      return 'ready'
    } catch (error) {
      if (signal.aborted) return 'aborted'
      setRecs({ status: 'error', message: workersErrorMessage(error) })
      return 'error'
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (opRef.current) return
    // Fail closed: neither a new submission nor a retry while this tab's
    // records can't be read or written.
    if (storageDown) return
    // While an earlier submission is unconfirmed, Submit finishes THAT one
    // — whatever the form now says. A new submission waits until it is.
    if (submitAction(pendingRef.current) !== 'new-submission') {
      void finishPending()
      return
    }
    if (stored.pendingSlotBlocked) {
      setFormError({ message: BLOCKED_MESSAGE, offline: false })
      return
    }
    const { errors, input } = validate(form)
    setFieldErrors(errors)
    if (!input) {
      setFormError(null)
      const first = FIELD_ORDER.find((f) => errors[f])
      if (first) document.getElementById(ids[first])?.focus()
      return
    }

    const op = begin()
    if (!op) return
    const { signal } = op
    setFormError(null)
    setRequestError(null)
    setRefreshError(null)
    setSearchError(null)
    setCancelStep('idle')
    setCancelError(null)
    setSubmitting('request')
    setAnnouncement('Sending your request…')
    try {
      const resolution = await sendNew(input, signal)
      if (!resolution || signal.aborted) return
      if (resolution.kind === 'rejected') {
        setFormError({ message: rejectionMessage(resolution.error), offline: false })
        setAnnouncement('')
        return
      }
      if (resolution.kind === 'unresolved') {
        setFormError(unresolvedFeedback(resolution))
        setAnnouncement('Your request could not be confirmed yet.')
        return
      }
      // The request now exists and is this tab's request to restore after a
      // reload (applySettled) — before workers are asked for, so a failed
      // generation still leaves it recoverable.
      setRecs({ status: 'loading' })
      setSubmitting('recommendations')
      setAnnouncement('Request created. Finding workers…')
      if (resolution.via !== 'created') {
        // Already existed (a retry converged on it): never re-rank blindly.
        const loaded = await loadWorkers(resolution.request, signal)
        if (loaded === 'error') setAnnouncement('Your request was created, but workers could not be loaded.')
        else if (loaded !== 'aborted') setAnnouncement(`Your request was created. Status: ${STATUS_LABEL[resolution.request.status].toLowerCase()}.`)
        return
      }
      try {
        const result = await generateOnce(recommendationApi, resolution.request.id, signal)
        setServiceRequest(result.request)
        setRecs({ status: 'ready', data: result })
        focusResults.current = true
        setAnnouncement(
          result.workers.length === 0
            ? 'No workers are available for this request yet.'
            : `${result.workers.length} recommended ${result.workers.length === 1 ? 'worker' : 'workers'} found.`,
        )
      } catch (error) {
        if (signal.aborted) return
        setRecs({ status: 'error', message: workersErrorMessage(error) })
        setAnnouncement('Your request was created, but workers could not be loaded.')
      }
    } catch (error) {
      // The guard in sendNew: no request was sent for this attempt beyond
      // what is still pending, if anything.
      if (signal.aborted) return
      setFormError({ message: errorMessage(error), offline: isOffline(error) })
      setAnnouncement('')
    } finally {
      end(op)
      if (mountedRef.current) {
        setSubmitting(null)
        if (signal.aborted) settleInterruptedLoad()
      }
    }
  }

  /** Submit while an earlier submission is unconfirmed: finish that one
   * with its own key and stored payload. Form edits are not sent. */
  async function finishPending() {
    const earlier = pendingRef.current
    if (!earlier) return
    const op = begin()
    if (!op) return
    const { signal } = op
    setFormError(null)
    setRequestError(null)
    setRefreshError(null)
    setSearchError(null)
    setCancelStep('idle')
    setCancelError(null)
    setSubmitting('confirming')
    setAnnouncement('Confirming your earlier request…')
    try {
      const resolution = await settlePending(signal)
      if (!resolution) return
      if (resolution.kind === 'unresolved') {
        setFormError(unresolvedFeedback(resolution))
        setAnnouncement('Your earlier request could not be confirmed yet.')
        return
      }
      if (resolution.kind === 'rejected') {
        setFormError({ message: `Your earlier request wasn’t accepted: ${rejectionMessage(resolution.error)} You can send a new request now.`, offline: false })
        setAnnouncement('Your earlier request wasn’t accepted.')
        // It never created anything; the request saved before it (if this
        // page has not restored it yet) is still this tab's latest.
        if (pendingRecovery.current) {
          setRecovery({ status: 'restoring' })
          await restoreSaved(signal)
        }
        return
      }
      const typed = validate(form).input
      const formChanged =
        earlier.kind === 'record' &&
        typed !== null &&
        !samePayload(earlier.submission.request, {
          description: typed.description,
          zoneId: typed.zoneId,
          categoryId: typed.categoryId,
          budget: typed.budget,
          urgency: typed.urgency,
        })
      if (resolution.payloadMismatch) {
        setFormError({
          message: 'We found the request this tab sent earlier, but its details differ from the copy saved here. It is shown below as the marketplace has it.',
          offline: false,
        })
      } else if (formChanged) {
        setFormError({
          message: 'Your earlier request was received and is shown below. The changes you made in the form were not sent — cancel this request and send a new one if you need them.',
          offline: false,
        })
      }
      setSubmitting('recommendations')
      setAnnouncement('Your earlier request was received. Finding workers…')
      const loaded = await loadWorkers(resolution.request, signal)
      if (loaded === 'error') setAnnouncement('Your request was received, but workers could not be loaded.')
      else if (loaded === 'ready' || loaded === 'idle') setAnnouncement(`Your earlier request was received. Status: ${STATUS_LABEL[resolution.request.status].toLowerCase()}.`)
    } finally {
      end(op)
      if (mountedRef.current) {
        setSubmitting(null)
        setRecovery((r) => (r.status === 'restoring' ? { status: 'failed', message: 'Restoring your request was interrupted.', offline: false } : r))
        if (signal.aborted) settleInterruptedLoad()
      }
    }
  }

  /** After a reload: first resolve this tab's pending submission (same key,
   * stored payload — lookup, then the same POST again if nothing is
   * committed yet), then — unless that produced the current request —
   * restore the saved request with GETs only. A missing saved request, or
   * one owned by another customer, clears its record; any other failure
   * keeps it so the customer can retry. */
  async function recover() {
    if (storageDown || (!pendingRef.current && !pendingRecovery.current)) return
    const op = begin()
    if (!op) return
    const { signal } = op
    setRecovery({ status: 'restoring' })
    setAnnouncement('Restoring your saved request…')
    try {
      if (pendingRef.current) {
        const resolution = await settlePending(signal)
        if (!resolution) return
        if (resolution.kind === 'adopted') {
          if (resolution.payloadMismatch) {
            setFormError({
              message: 'We found the request this tab sent earlier, but its details differ from the copy saved here. It is shown below as the marketplace has it.',
              offline: false,
            })
          }
          const loaded = await loadWorkers(resolution.request, signal)
          if (loaded === 'error') setAnnouncement('Restored your request, but its workers could not be loaded.')
          else if (loaded !== 'aborted') setAnnouncement(`Restored your request. Status: ${STATUS_LABEL[resolution.request.status].toLowerCase()}.`)
          return
        }
        if (resolution.kind === 'unresolved') {
          setFormError(unresolvedFeedback(resolution))
          setAnnouncement('Your last request could not be confirmed yet.')
          // Kept, key and payload unchanged; Submit retries it. The older
          // saved request stays saved and is restored once this resolves —
          // unless it was an adopted legacy record that turned out not to
          // be this customer's: that is set aside, so go on.
          if (pendingRef.current || !pendingRecovery.current) {
            setRecovery({ status: 'none' })
            return
          }
        } else {
          // Rejected: it never created anything. Fall back to the request
          // saved before it, if there is one.
          setFormError({ message: `Your last request wasn’t accepted: ${rejectionMessage(resolution.error)}`, offline: false })
          if (!pendingRecovery.current) {
            setRecovery({ status: 'none' })
            return
          }
        }
      }
      await restoreSaved(signal)
    } finally {
      end(op)
      if (mountedRef.current) {
        setRecovery((r) => (r.status === 'restoring' ? { status: 'failed', message: 'Restoring your request was interrupted.', offline: false } : r))
        if (signal.aborted) settleInterruptedLoad()
      }
    }
  }

  /** Restore this account's saved request — GETs only: never creates a
   * request and never generates recommendations. Nothing about it is shown
   * until the backend says it is this customer's (accountRecovery.ts). A
   * missing one, or one that isn't this customer's, is released; any other
   * failure keeps it so the customer can retry. */
  async function restoreSaved(signal: AbortSignal) {
    const saved = pendingRecovery.current
    if (!saved) return
    // The read that restores it, and — before a 404 releases it — a fresh
    // check that this page's account is still the one signed in.
    const restoreApi: RestoreApi = {
      getRequest: getServiceRequest,
      confirmOwner: async (check) => (await auth.confirmAccount(owner.accountId, check)) === 'confirmed',
    }
    const outcome = await restoreOwnedRequest(owner, saved, restoreApi, signal)
    if (!outcome || signal.aborted) return
    if (outcome.kind === 'lost') {
      pendingRecovery.current = null
      setRecovery({ status: 'lost' })
      setAnnouncement('Your previous request could not be recovered.')
      return
    }
    if (outcome.kind === 'storage-unavailable') {
      setStorageDown(true)
      setRecovery({ status: 'none' })
      setAnnouncement('')
      return
    }
    if (outcome.kind === 'failed') {
      // Kept either way: a lost session never releases the saved request.
      const message = lostSession(outcome.error) ? SESSION_LOST_MESSAGE : errorMessage(outcome.error)
      setRecovery({ status: 'failed', message, offline: isOffline(outcome.error) })
      setAnnouncement('Your saved request could not be restored right now.')
      return
    }
    const request = outcome.request
    pendingRecovery.current = null
    setSession({ customerId: owner.customerId, request })
    setRecovery({ status: 'none' })
    setRecs({ status: 'loading' })
    try {
      const latest = await getLatestRecommendations(request.id, signal)
      setServiceRequest(latest.request)
      setRecs({ status: 'ready', data: latest })
      setAnnouncement(`Restored your saved request. Status: ${STATUS_LABEL[latest.request.status].toLowerCase()}.`)
    } catch (error) {
      if (signal.aborted) return
      const noneStored = error instanceof MarketplaceApiError && error.code === 'recommendation_not_found'
      if (noneStored && request.status !== 'OPEN') {
        // Never recommended and no longer open: only its status to show.
        setRecs({ status: 'idle' })
        setAnnouncement(`Restored your saved request. Status: ${STATUS_LABEL[request.status].toLowerCase()}.`)
      } else {
        // Retry is refresh(): it reads the stored set before generating one.
        setRecs({ status: 'error', message: noneStored ? 'No workers have been loaded for this request yet.' : workersErrorMessage(error) })
        setAnnouncement('Restored your saved request, but its workers could not be loaded.')
      }
    }
  }

  /** Re-read the request and its latest stored set (no re-ranking). Only
   * if no set was ever stored (generation failed) is one generated. Also
   * the Retry of a failed load. */
  async function refresh() {
    if (!serviceRequest) return
    const requestId = serviceRequest.id
    const op = begin()
    if (!op) return
    const { signal } = op
    setRefreshing(true)
    setRecs((r) => (r.status === 'error' ? { status: 'loading' } : r))
    setRefreshError(null)
    setSearchError(null)
    setRequestError(null)
    setCancelStep('idle')
    setCancelError(null)
    try {
      const current = await getServiceRequest(requestId, signal)
      setServiceRequest(current)
      const loaded = await loadStoredSet(recommendationApi, requestId, current.status === 'OPEN', signal)
      if (loaded === null) {
        // Never recommended (generation failed) and no longer open: there is
        // nothing to show, and a closed request must not be ranked now.
        setRecs({ status: 'idle' })
        setAnnouncement(`Updated. Request status: ${STATUS_LABEL[current.status].toLowerCase()}.`)
        return
      }
      if (loaded.generated) setServiceRequest(loaded.data.request)
      setRecs({ status: 'ready', data: loaded.data })
      setAnnouncement(`Updated. Request status: ${STATUS_LABEL[current.status].toLowerCase()}.`)
    } catch (error) {
      if (signal.aborted) return
      const message = lostSession(error) ? SESSION_LOST_MESSAGE : errorMessage(error)
      setRecs((r) => (r.status === 'ready' ? r : { status: 'error', message }))
      setRefreshError(message)
    } finally {
      end(op)
      if (mountedRef.current) {
        setRefreshing(false)
        if (signal.aborted) settleInterruptedLoad()
      }
    }
  }

  /** Rank again for an empty result (an OPEN request only): a POST that
   * stores a new set. The empty result stays on screen while it runs and
   * whenever the search fails — only a genuinely new set replaces it. */
  async function handleSearchAgain() {
    if (!serviceRequest || recs.status !== 'ready' || !canSearchAgain(serviceRequest, recs.data)) return
    const shown = recs.data
    const op = begin()
    if (!op) return
    const { signal } = op
    setSearching(true)
    setSearchError(null)
    setRefreshError(null)
    setRequestError(null)
    setCancelStep('idle')
    setCancelError(null)
    setAnnouncement('Searching again for workers…')
    try {
      const outcome = await searchAgain(recommendationApi, shown, signal)
      if (outcome.kind === 'failed') {
        setSearchError(lostSession(outcome.error) ? { message: SESSION_LOST_MESSAGE, uncertain: false } : { message: outcome.message, uncertain: outcome.uncertain })
        setAnnouncement('')
        if (outcome.code === 'request_not_open') {
          try {
            setServiceRequest(await getServiceRequest(shown.request.id, signal))
          } catch {
            // keep what is on screen; the message above already explains
          }
        }
        return
      }
      setServiceRequest(outcome.data.request)
      setRecs((r) => (r.status === 'ready' ? { status: 'ready', data: resultAfterSearch(r.data, shown, outcome) } : r))
      focusResults.current = true
      const found = outcome.data.workers.length
      setAnnouncement(found === 0 ? 'Searched again: still no workers are available.' : `Searched again: ${found} recommended ${found === 1 ? 'worker' : 'workers'} found.`)
    } catch (error) {
      // searchAgain only throws when aborted (the page went away)
      if (!signal.aborted) setSearchError({ message: errorMessage(error), uncertain: false })
    } finally {
      end(op)
      if (mountedRef.current) setSearching(false)
    }
  }

  async function handleRequestWorker(workerId: string) {
    if (!serviceRequest) return
    const requestId = serviceRequest.id
    const workerName = recs.status === 'ready' ? recs.data.workers.find((w) => w.worker.id === workerId)?.worker.name : undefined
    const op = begin()
    if (!op) return
    const { signal } = op
    setRequesting(workerId)
    setRequestError(null)
    setRefreshError(null)
    setSearchError(null)
    setCancelStep('idle')
    setCancelError(null)
    try {
      const updated = await requestWorker(requestId, workerId, signal)
      setServiceRequest(updated)
      setAnnouncement(`Request sent to ${workerName ?? 'the worker'}. Waiting for them to accept.`)
    } catch (error) {
      if (signal.aborted) return
      if (lostSession(error)) {
        setRequestError({ workerId, message: SESSION_LOST_MESSAGE })
        return
      }
      setRequestError({ workerId, message: requestErrorMessage(error) })
      if (error instanceof MarketplaceApiError && error.code === 'request_not_open') {
        try {
          setServiceRequest(await getServiceRequest(requestId, signal))
        } catch {
          // keep what is on screen; the message above already explains
        }
      }
    } finally {
      end(op)
      if (mountedRef.current) setRequesting(null)
    }
  }

  /** The customer confirmed: ask the backend to cancel (OPEN, REQUESTED or
   * ACCEPTED → CANCELLED). The page shows CANCELLED only once the backend
   * returns it. */
  async function handleCancel() {
    if (!serviceRequest || opRef.current) return
    if (!CANCELLABLE_STATUSES.includes(serviceRequest.status)) {
      setCancelStep('idle')
      return
    }
    const requestId = serviceRequest.id
    const op = begin()
    if (!op) return
    const { signal } = op
    setCancelStep('cancelling')
    setCancelError(null)
    setRequestError(null)
    setRefreshError(null)
    setSearchError(null)
    setAnnouncement('Cancelling your request…')
    try {
      const cancelled = await cancelServiceRequest(requestId, signal)
      setServiceRequest(cancelled)
      setAnnouncement('Your request was cancelled.')
      statusRef.current?.focus()
    } catch (error) {
      if (signal.aborted) return
      restoreCancelFocus.current = true
      setAnnouncement('')
      if (lostSession(error)) {
        setCancelError(`Your request was not cancelled. ${SESSION_LOST_MESSAGE}`)
        return
      }
      const conflict =
        error instanceof MarketplaceApiError &&
        (error.code === 'request_not_cancellable' || error.code === 'request_not_open' || error.code === 'invalid_transition')
      if (conflict) {
        // Its status changed (e.g. the job was completed): show the real one.
        try {
          const current = await getServiceRequest(requestId, signal)
          setServiceRequest(current)
          setCancelError(
            current.status === 'CANCELLED'
              ? 'This request had already been cancelled.'
              : `This request can no longer be cancelled here: its status is now “${STATUS_LABEL[current.status]}”.`,
          )
        } catch {
          if (signal.aborted) return
          setCancelError('This request can no longer be cancelled here. Use Refresh status to see its current status.')
        }
      } else if (error instanceof MarketplaceApiError && error.code === 'service_request_not_found') {
        setCancelError('This request could not be found, so it was not cancelled.')
      } else {
        setCancelError(`Your request was not cancelled. ${errorMessage(error)}`)
      }
    } finally {
      end(op)
      if (mountedRef.current) setCancelStep('idle')
    }
  }

  const busy = submitting !== null || refreshing || searching || requesting !== null || cancelStep === 'cancelling' || recovery.status === 'restoring'

  return (
    <>
      <title>Marketplace — Worker Marketplace</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Development preview</span>
            <nav className={styles.heroLinks} aria-label="Other views">
              <Link to={CUSTOMER_REQUESTS.path} className={styles.workbenchLink}>
                Your requests <span aria-hidden="true">→</span>
              </Link>
              <Link to="/brief" className={styles.workbenchLink}>
                Research Workbench <span aria-hidden="true">→</span>
              </Link>
            </nav>
          </div>
          <h1 className={styles.title}>Worker Marketplace</h1>
          <p className={styles.lede}>Find the right person for the job. Tell us what you need done, and we’ll recommend local workers who can do it.</p>
        </header>

        <form className={styles.requestForm} onSubmit={submit} noValidate aria-label="Request a service">
          <Field id={ids.description} label="What do you need done?" error={fieldErrors.description}>
            <textarea
              id={ids.description}
              className={styles.textarea}
              rows={2}
              maxLength={DESCRIPTION_MAX}
              placeholder="I need an electrician to fix a ceiling fan"
              value={form.description}
              onChange={(e) => update('description', e.target.value)}
              aria-invalid={fieldErrors.description ? true : undefined}
              aria-describedby={fieldErrors.description ? `${ids.description}-error` : undefined}
              required
            />
          </Field>

          <div className={styles.detailRow}>
            <Field id={ids.category} label="Service">
              <select id={ids.category} className={styles.select} value={form.category} onChange={(e) => update('category', e.target.value)}>
                <option value="">Any service</option>
                {categories.map((c) => (
                  <option key={c.categoryId} value={c.categoryId}>
                    {c.label}
                  </option>
                ))}
                <option value={NOT_SURE}>Not sure / other</option>
              </select>
            </Field>
            <Field id={ids.zoneId} label="Area" error={fieldErrors.zoneId}>
              <select
                id={ids.zoneId}
                className={styles.select}
                value={form.zoneId}
                onChange={(e) => update('zoneId', e.target.value)}
                aria-invalid={fieldErrors.zoneId ? true : undefined}
                aria-describedby={fieldErrors.zoneId ? `${ids.zoneId}-error` : undefined}
                required
              >
                <option value="">Choose your area</option>
                {zones.map((z) => (
                  <option key={z.zoneId} value={z.zoneId}>
                    {z.name}
                  </option>
                ))}
              </select>
            </Field>
            <Field id={ids.budget} label="Budget" optional error={fieldErrors.budget}>
              <div className={styles.budgetInput}>
                <span aria-hidden="true">₹</span>
                <input
                  id={ids.budget}
                  type="text"
                  inputMode="numeric"
                  placeholder="500"
                  value={form.budget}
                  onChange={(e) => update('budget', e.target.value)}
                  aria-invalid={fieldErrors.budget ? true : undefined}
                  aria-describedby={fieldErrors.budget ? `${ids.budget}-error` : undefined}
                />
              </div>
            </Field>
            <Field id={ids.urgency} label="When" optional>
              <select id={ids.urgency} className={styles.select} value={form.urgency} onChange={(e) => update('urgency', e.target.value as FormState['urgency'])}>
                <option value="">Not specified</option>
                {URGENCY_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </Field>
          </div>

          <div className={styles.formFoot}>
            <p className={styles.formNote}>
              Requested as {account.profile.name}. Your phone number stays with your account and isn’t shown to workers on this page.
            </p>
            <button type="submit" className={styles.submit} disabled={busy || storageDown} aria-busy={submitting !== null}>
              {submitting === 'request'
                ? 'Sending request…'
                : submitting === 'confirming'
                  ? 'Confirming request…'
                  : submitting === 'recommendations'
                    ? 'Finding workers…'
                    : pending?.kind === 'orphaned'
                      ? 'Check again'
                      : pending
                        ? 'Retry sending request'
                        : 'Find workers'}
            </button>
          </div>

          {pending && !storageDown && submitting === null && recovery.status !== 'restoring' ? (
            <p className={styles.notice}>
              {pending.kind === 'orphaned'
                ? 'New requests are paused in this tab until an earlier, unfinished request is found.'
                : 'Your last request hasn’t been confirmed yet. “Retry sending request” sends it again exactly as it was — changes in the form above aren’t sent until it’s confirmed.'}
            </p>
          ) : null}

          {storageDown ? (
            <p className={styles.notice} role="status">
              {STORAGE_MESSAGE}
            </p>
          ) : null}
          {stored.pendingSlotBlocked && !pending && submitting === null ? <p className={styles.notice}>{BLOCKED_MESSAGE}</p> : null}
          {stored.unlinked ? (
            <p className={styles.notice}>
              This tab also holds an earlier unfinished request that isn’t linked to your account. It hasn’t been opened or sent, and it has been left as it was.
            </p>
          ) : null}

          {formError ? (
            <div id={ids.formError} role="alert">
              <p className={styles.formError}>{formError.message}</p>
              {formError.offline ? <p className={styles.formNote}>{OFFLINE_HINT}</p> : null}
            </div>
          ) : null}
        </form>

        <p className="visually-hidden" role="status" aria-live="polite">
          {announcement}
        </p>

        {recovery.status === 'restoring' ? <LoadingState label="Restoring your saved request…" minHeight={160} /> : null}
        {recovery.status === 'failed' ? (
          <ErrorState
            title="We couldn’t restore your saved request."
            message={recovery.offline ? `${recovery.message} ${OFFLINE_HINT}` : `${recovery.message} It’s still saved in this tab — try again.`}
            onRetry={busy ? undefined : () => void recover()}
            minHeight={160}
          />
        ) : null}
        {recovery.status === 'lost' ? (
          <p className={styles.notice}>Your previous request could not be recovered. Send a new request above to find workers.</p>
        ) : null}

        {serviceRequest ? (
          <section className={styles.results} aria-labelledby="mk-results-heading">
            <div className={styles.resultsHead}>
              <h2 className={styles.resultsTitle} id="mk-results-heading" ref={resultsRef} tabIndex={-1}>
                Recommended workers
              </h2>
              <p className={styles.resultsSub}>For your request</p>
            </div>

            <RequestSummary request={serviceRequest} zones={zones} categories={categories} />
            <RequestStatus
              request={serviceRequest}
              recs={recs}
              panelRef={statusRef}
              keepRef={keepRequestRef}
              cancelStep={cancelStep}
              cancelError={cancelError}
              busy={busy}
              onStartCancel={() => {
                setCancelError(null)
                setCancelStep('confirming')
              }}
              cancelRef={cancelButtonRef}
              onKeep={() => {
                restoreCancelFocus.current = true
                setCancelStep('idle')
              }}
              onConfirmCancel={handleCancel}
            />

            {serviceRequest.status !== 'OPEN' ? (
              // Keyed by request and status: any change starts from nothing,
              // so no phone from an earlier answer outlives its job.
              <AssignedWorker
                key={`${serviceRequest.id}:${serviceRequest.status}`}
                calls={assignmentCalls}
                session={auth}
                requestId={serviceRequest.id}
                status={serviceRequest.status}
                zones={zones}
                categories={categories}
              />
            ) : null}

            <Recommendations
              recs={recs}
              request={serviceRequest}
              zones={zones}
              categories={categories}
              requesting={requesting}
              requestError={requestError}
              busy={busy}
              onRequest={handleRequestWorker}
              onRetry={refresh}
            />

            {recs.status === 'ready' ? (
              <div className={styles.resultsActions}>
                {canSearchAgain(serviceRequest, recs.data) ? (
                  <button type="button" className={styles.primaryButton} onClick={handleSearchAgain} disabled={busy} aria-busy={searching}>
                    {searching ? 'Searching…' : 'Search again'}
                  </button>
                ) : null}
                <button type="button" className={styles.secondaryButton} onClick={refresh} disabled={busy} aria-busy={refreshing}>
                  {refreshing ? 'Refreshing…' : 'Refresh status'}
                </button>
                <span className={styles.poolNote}>Recommendations from {dateTime(recs.data.recommendationSet.generatedAt)}</span>
                {refreshError ? (
                  <p className={styles.formError} role="alert">
                    Couldn’t refresh: {refreshError}
                  </p>
                ) : null}
                {searchError ? (
                  <p className={styles.formError} role="alert">
                    {searchError.uncertain ? searchError.message : `Couldn’t search again: ${searchError.message}`}
                  </p>
                ) : null}
              </div>
            ) : null}
          </section>
        ) : null}
      </div>
    </>
  )
}

function Field({ id, label, optional = false, error, children }: { id: string; label: string; optional?: boolean; error?: string; children: ReactNode }) {
  return (
    <div className={styles.field}>
      <label htmlFor={id} className={styles.label}>
        {label} {optional ? <span className={styles.optional}>(optional)</span> : null}
      </label>
      {children}
      {error ? (
        <p className={styles.fieldError} id={`${id}-error`}>
          {error}
        </p>
      ) : null}
    </div>
  )
}

function RequestSummary({ request, zones, categories }: { request: MarketplaceServiceRequest; zones: Zone[]; categories: Category[] }) {
  const urgency = URGENCY_OPTIONS.find((o) => o.value === request.urgency)?.label
  return (
    <div className={styles.summary}>
      <p className={styles.summaryText}>{request.description}</p>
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
    </div>
  )
}

/** The persisted request's status, in words, plus the customer's cancel
 * action — offered only while the backend status is OPEN, REQUESTED or
 * ACCEPTED (CANCELLABLE_STATUSES); the backend re-checks it. A requested
 * worker has NOT accepted until the backend says ACCEPTED. */
function RequestStatus({
  request,
  recs,
  panelRef,
  keepRef,
  cancelRef,
  cancelStep,
  cancelError,
  busy,
  onStartCancel,
  onKeep,
  onConfirmCancel,
}: {
  request: MarketplaceServiceRequest
  recs: RecommendationsState
  panelRef: RefObject<HTMLDivElement | null>
  keepRef: RefObject<HTMLButtonElement | null>
  cancelRef: RefObject<HTMLButtonElement | null>
  cancelStep: 'idle' | 'confirming' | 'cancelling'
  cancelError: string | null
  busy: boolean
  onStartCancel: () => void
  onKeep: () => void
  onConfirmCancel: () => void
}) {
  const questionId = useId()
  const cancelling = cancelStep === 'cancelling'
  const named = recs.status === 'ready' ? recs.data.workers.find((w) => w.worker.id === request.requestedWorkerId)?.worker.name : undefined
  const worker = named ?? 'The worker you chose'
  let text: string
  switch (request.status) {
    case 'OPEN':
      text = 'Choose a worker below to send them your request.'
      break
    case 'REQUESTED':
      text = `Request sent to ${named ?? 'the worker you chose'}. They haven’t accepted yet — use Refresh status to check.`
      break
    case 'ACCEPTED':
      text = `${worker} accepted your request.`
      break
    case 'COMPLETED':
      text = `${worker} marked this job as completed.`
      break
    case 'CANCELLED':
      text = 'This request was cancelled. Workers can no longer be requested for it — send a new request above to find workers again.'
      break
  }
  return (
    <div className={styles.statusPanel} ref={panelRef} tabIndex={-1}>
      <p>
        <span className={styles.statusLabel}>Status: {STATUS_LABEL[request.status]}.</span> {text}
      </p>
      {CANCELLABLE_STATUSES.includes(request.status) && cancelStep === 'idle' ? (
        <div className={styles.statusActions}>
          <button type="button" className={styles.secondaryButton} onClick={onStartCancel} disabled={busy} ref={cancelRef}>
            Cancel request
          </button>
        </div>
      ) : null}
      {CANCELLABLE_STATUSES.includes(request.status) && cancelStep !== 'idle' ? (
        <div
          className={styles.statusActions}
          role="group"
          aria-labelledby={questionId}
          onKeyDown={(e) => {
            if (e.key === 'Escape' && !cancelling) onKeep()
          }}
        >
          <p className={styles.confirmQuestion} id={questionId}>
            {request.status === 'OPEN'
              ? 'Cancel this request? Workers can’t be requested for it afterwards, and this can’t be undone.'
              : `Cancel this request? ${worker} will no longer be able to ${request.status === 'ACCEPTED' ? 'complete' : 'accept'} it, and this can’t be undone.`}
          </p>
          <button type="button" className={styles.primaryButton} onClick={onConfirmCancel} disabled={cancelling} aria-busy={cancelling}>
            {cancelling ? 'Cancelling…' : 'Yes, cancel request'}
          </button>
          <button type="button" className={styles.secondaryButton} onClick={onKeep} disabled={cancelling} ref={keepRef}>
            Keep request
          </button>
        </div>
      ) : null}
      {cancelError ? (
        <p className={styles.cardError} role="alert">
          {cancelError}
        </p>
      ) : null}
    </div>
  )
}

function Recommendations({
  recs,
  request,
  zones,
  categories,
  requesting,
  requestError,
  busy,
  onRequest,
  onRetry,
}: {
  recs: RecommendationsState
  request: MarketplaceServiceRequest
  zones: Zone[]
  categories: Category[]
  requesting: string | null
  requestError: { workerId: string; message: string } | null
  busy: boolean
  onRequest: (workerId: string) => void
  onRetry: () => void
}) {
  if (recs.status === 'idle') return null
  if (recs.status === 'loading') return <LoadingState label="Finding workers for your request…" minHeight={220} />
  if (recs.status === 'error') {
    return <ErrorState title="Your request was saved, but we couldn’t load workers for it." message={recs.message} onRetry={busy ? undefined : onRetry} minHeight={200} />
  }
  const { workers, recommendationSet } = recs.data
  if (request.status === 'CANCELLED' && workers.length === 0) return null
  if (workers.length === 0) {
    return (
      <EmptyState title="No workers are available for this request yet.">
        {request.status === 'OPEN'
          ? 'No available worker offers this service in your area right now. Use Search again later to look for workers who have joined or become available since, or send a new request for a different service or area. (Refresh status only re-reads this request and its saved result.)'
          : 'No available worker offered this service in your area when this request was searched, and it is no longer open.'}
        {import.meta.env.DEV && recommendationSet.candidateCount === 0 ? (
          request.status === 'OPEN' ? (
            <> For developers: the recommender ran and found no eligible workers. To add fictional demo workers, run <code>python -m marketplace.demo_seed --allow-demo-data</code>, then press Search again.</>
          ) : (
            <> For developers: the recommender ran and found no eligible workers. To add fictional demo workers, run <code>python -m marketplace.demo_seed --allow-demo-data</code> and send a new request.</>
          )
        ) : null}
      </EmptyState>
    )
  }
  const more = recommendationSet.candidateCount - workers.length
  return (
    <>
      {request.status === 'CANCELLED' ? (
        <p className={styles.notice}>These were the workers recommended before you cancelled. This request can’t be sent to any of them.</p>
      ) : null}
      <ol className={styles.grid} aria-label="Recommended workers, best match first">
        {workers.map(({ rank, worker }, i) => (
          <li key={worker.id} data-rank={rank}>
            <WorkerCard
              worker={worker}
              request={request}
              topMatch={i === 0}
              zones={zones}
              categories={categories}
              submitting={requesting === worker.id}
              requestDisabled={busy || request.status !== 'OPEN'}
              requestError={requestError?.workerId === worker.id ? requestError.message : null}
              onRequest={onRequest}
            />
          </li>
        ))}
      </ol>
      <p className={styles.poolNote} hidden={request.status === 'CANCELLED'}>
        {more > 0
          ? `${more} more ${more === 1 ? 'worker' : 'workers'} can also do this job.`
          : `${workers.length === 1 ? 'This is the only worker' : `These are all ${workers.length} workers`} available for this request.`}
      </p>
    </>
  )
}
