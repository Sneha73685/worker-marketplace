import { useEffect, useId, useRef, useState } from 'react'
import type { FormEvent, ReactNode, RefObject } from 'react'
import { Link } from 'react-router-dom'
import { WORKER_INBOX } from '../app/stages'
import { EmptyState, ErrorState, LoadingState } from '../ui/StateViews'
import {
  cancelServiceRequest,
  createCustomer,
  createServiceRequest,
  generateRecommendations,
  getLatestRecommendations,
  getServiceRequest,
  MarketplaceApiError,
  requestWorker,
} from '../lib/api'
import { categoryLabel, zoneName } from '../lib/derive'
import { dateTime, rupees } from '../lib/format'
import type {
  Category,
  MarketplaceRecommendations,
  MarketplaceServiceRequest,
  ServiceRequestUrgency,
  Zone,
} from '../lib/types'
import { useReference } from '../stages/shared/useReference'
import { STATUS_LABEL, URGENCY_OPTIONS } from './labels'
import { clearRecoveryRecord, readRecoveryRecord, writeRecoveryRecord } from './requestRecovery'
import type { RecoveryRecord } from './requestRecovery'
import { WorkerCard } from './WorkerCard'
import styles from './Marketplace.module.css'

/** UI-only choice for "I don't know which service": sent as category_id null. */
const NOT_SURE = 'not_sure'
/** marketplace/validation.py: DESCRIPTION_MAX_LENGTH and the phone rule. */
const DESCRIPTION_MAX = 1000
const PHONE_PATTERN = /^\+?\d{10,15}$/

interface FormState {
  name: string
  phone: string
  description: string
  /** '' (any), a taxonomy category id, or NOT_SURE. */
  category: string
  zoneId: string
  budget: string
  urgency: '' | ServiceRequestUrgency
}

type FieldName = 'name' | 'phone' | 'description' | 'zoneId' | 'budget'
type FieldErrors = Partial<Record<FieldName, string>>
const FIELD_ORDER: FieldName[] = ['name', 'phone', 'description', 'zoneId', 'budget']

const EMPTY_FORM: FormState = { name: '', phone: '', description: '', category: '', zoneId: '', budget: '', urgency: '' }

interface ValidRequest {
  name: string
  phone: string
  description: string
  categoryId: string | null
  zoneId: string
  budget: number | null
  urgency: ServiceRequestUrgency | null
}

function validate(form: FormState): { errors: FieldErrors; input: ValidRequest | null } {
  const errors: FieldErrors = {}
  const name = form.name.trim()
  const phone = form.phone.trim()
  const description = form.description.trim()
  const budget = form.budget.trim()
  if (!name) errors.name = 'Enter your name.'
  if (!phone) errors.phone = 'Enter a phone number.'
  else if (!PHONE_PATTERN.test(phone.replace(/[ -]/g, ''))) errors.phone = 'Enter a phone number of 10–15 digits (a leading + is fine).'
  if (!description) errors.description = 'Describe what you need done.'
  else if (description.length > DESCRIPTION_MAX) errors.description = `Keep the description to ${DESCRIPTION_MAX} characters or fewer.`
  if (!form.zoneId) errors.zoneId = 'Choose the area where the work is.'
  if (budget && !/^\d+$/.test(budget)) errors.budget = 'Enter the budget in whole rupees, or leave it blank.'
  if (Object.keys(errors).length > 0) return { errors, input: null }
  return {
    errors,
    input: {
      name,
      phone,
      description,
      categoryId: form.category === '' || form.category === NOT_SURE ? null : form.category,
      zoneId: form.zoneId,
      budget: budget ? Number(budget) : null,
      urgency: form.urgency || null,
    },
  }
}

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

const OFFLINE_HINT = 'For developers: start the backend from the repository root with python -m demo.app.'

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.'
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
    case 'recommender_unavailable':
      return 'The marketplace can’t check worker availability right now. Please try again in a moment.'
    default:
      return error.message
  }
}

/** The backend no longer has the customer the request named (400). */
function isMissingCustomer(error: unknown): boolean {
  return error instanceof MarketplaceApiError && error.code === 'unknown_customer'
}

/** POST a new recommendation set. A failed POST may still have stored its
 * set (a dropped or aborted request can commit on the server), so the
 * latest stored set is read before the failure is reported: a set that
 * exists is shown, never generated a second time. */
async function generateOnce(requestId: string, signal: AbortSignal): Promise<MarketplaceRecommendations> {
  try {
    return await generateRecommendations(requestId, signal)
  } catch (error) {
    if (signal.aborted) throw error
    try {
      return await getLatestRecommendations(requestId, signal)
    } catch {
      throw error
    }
  }
}

/**
 * The Marketplace — the customer-facing product surface, on REAL
 * marketplace records (marketplace.db), not the research world's simulated
 * tasks. Submitting creates a customer and a service request, then asks
 * the backend for a new stored recommendation set; Refresh re-reads the
 * request and the latest stored set (it does not re-rank). Requesting a
 * worker sends them the request (REQUESTED); it is not an acceptance.
 *
 * IDs live in component state — never in the URL, and no personal data
 * either. The current request's two IDs are also kept in this tab's
 * sessionStorage (requestRecovery.ts) so a reload restores it from the
 * backend. There is no sign-in yet: these are unauthenticated development
 * endpoints, and nothing here verifies who the customer is.
 */
export function MarketplaceView() {
  const { zones, categories } = useReference()
  const [form, setForm] = useState<FormState>(EMPTY_FORM)
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({})
  const [submitting, setSubmitting] = useState<null | 'request' | 'recommendations'>(null)
  const [formError, setFormError] = useState<{ message: string; offline: boolean } | null>(null)
  // The real records this page is working with: component state only.
  const [session, setSession] = useState<{ customerId: string; request: MarketplaceServiceRequest } | null>(null)
  const serviceRequest = session?.request ?? null
  const [recs, setRecs] = useState<RecommendationsState>({ status: 'idle' })
  const [refreshing, setRefreshing] = useState(false)
  const [refreshError, setRefreshError] = useState<string | null>(null)
  const [requesting, setRequesting] = useState<string | null>(null)
  const [requestError, setRequestError] = useState<{ workerId: string; message: string } | null>(null)
  const [announcement, setAnnouncement] = useState('')
  // Customer cancellation: 'confirming' shows the inline confirmation;
  // 'cancelling' while the backend call is in flight.
  const [cancelStep, setCancelStep] = useState<'idle' | 'confirming' | 'cancelling'>('idle')
  const [cancelError, setCancelError] = useState<string | null>(null)
  // This tab's saved request, read once on mount (a malformed record is
  // removed by the read). Cleared from the ref once restored or found gone.
  const [savedRequest] = useState(() => readRecoveryRecord())
  const pendingRecovery = useRef<RecoveryRecord | null>(savedRequest.kind === 'record' ? savedRequest.record : null)
  const [recovery, setRecovery] = useState<RecoveryState>(() => (savedRequest.kind === 'record' ? { status: 'restoring' } : { status: 'none' }))
  const statusRef = useRef<HTMLDivElement>(null)
  const keepRequestRef = useRef<HTMLButtonElement>(null)
  const cancelButtonRef = useRef<HTMLButtonElement>(null)
  // Set when the confirmation closes without cancelling (Keep request,
  // Escape, or a failed cancel): focus goes back to "Cancel request".
  const restoreCancelFocus = useRef(false)

  const resultsRef = useRef<HTMLHeadingElement>(null)
  const focusResults = useRef(false)
  // The customer created this session (with the details it was created
  // from), reused while those details are unchanged. Memory only.
  const customerRef = useRef<{ id: string; name: string; phone: string; zoneId: string } | null>(null)
  // The one backend operation in flight (submit, refresh/retry, request
  // worker, cancel). A new operation is refused while one runs — it never
  // aborts it: an aborted POST may already have committed, and the aborted
  // operation's cleanup would be skipped. Only unmounting aborts.
  const opRef = useRef<AbortController | null>(null)

  const ids = {
    name: useId(),
    phone: useId(),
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

  // Restore the saved request once, after mount. Deferred so StrictMode's
  // dev-only mount → unmount → mount starts it exactly once (the first
  // timer is cleared before it fires).
  useEffect(() => {
    if (!pendingRecovery.current) return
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

  async function createCachedCustomer(input: ValidRequest, signal: AbortSignal) {
    const created = await createCustomer({ name: input.name, phone: input.phone, zoneId: input.zoneId }, signal)
    const customer = { id: created.id, name: input.name, phone: input.phone, zoneId: input.zoneId }
    customerRef.current = customer
    return customer
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (opRef.current) return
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
    setCancelStep('idle')
    setCancelError(null)
    setSubmitting('request')
    setAnnouncement('Sending your request…')
    const createRequest = (customerId: string) =>
      createServiceRequest(
        {
          customerId,
          description: input.description,
          zoneId: input.zoneId,
          categoryId: input.categoryId,
          budget: input.budget,
          urgency: input.urgency,
        },
        signal,
      )
    try {
      const cached = customerRef.current
      const reused =
        cached !== null && cached.name === input.name && cached.phone === input.phone && cached.zoneId === input.zoneId ? cached : null
      let customer = reused ?? (await createCachedCustomer(input, signal))
      let created: MarketplaceServiceRequest
      try {
        created = await createRequest(customer.id)
      } catch (error) {
        // Only a reused customer is recreated, and only once. The backend
        // rejects an unknown customer (400) before writing anything, so no
        // request exists yet and the retry cannot duplicate one.
        if (!reused || !isMissingCustomer(error)) throw error
        customerRef.current = null
        customer = await createCachedCustomer(input, signal)
        created = await createRequest(customer.id)
      }
      // The request now exists: it becomes this tab's request to restore
      // after a reload (replacing any earlier one), before workers are asked
      // for — so a failed generation still leaves it recoverable.
      writeRecoveryRecord({ customerId: customer.id, serviceRequestId: created.id })
      pendingRecovery.current = null
      setRecovery({ status: 'none' })
      setSession({ customerId: customer.id, request: created })
      setRecs({ status: 'loading' })
      setSubmitting('recommendations')
      setAnnouncement('Request created. Finding workers…')
      try {
        const result = await generateOnce(created.id, signal)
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
        setRecs({ status: 'error', message: errorMessage(error) })
        setAnnouncement('Your request was created, but workers could not be loaded.')
      }
    } catch (error) {
      if (isMissingCustomer(error)) customerRef.current = null
      if (signal.aborted) return
      setFormError({ message: errorMessage(error), offline: error instanceof MarketplaceApiError && error.status === null })
      setAnnouncement('')
    } finally {
      end(op)
      if (mountedRef.current) {
        setSubmitting(null)
        if (signal.aborted) settleInterruptedLoad()
      }
    }
  }

  /** Restore this tab's saved request after a reload — GETs only: it never
   * creates a customer or a request and never generates recommendations.
   * A missing request or one owned by another customer clears the record;
   * any other failure keeps it so the customer can retry. */
  async function recover() {
    const record = pendingRecovery.current
    if (!record) return
    const op = begin()
    if (!op) return
    const { signal } = op
    const forget = () => {
      clearRecoveryRecord()
      pendingRecovery.current = null
      setRecovery({ status: 'lost' })
      setAnnouncement('Your previous request could not be recovered.')
    }
    setRecovery({ status: 'restoring' })
    setAnnouncement('Restoring your saved request…')
    try {
      const request = await getServiceRequest(record.serviceRequestId, signal)
      if (request.customerId !== record.customerId) {
        forget()
        return
      }
      pendingRecovery.current = null
      setSession({ customerId: record.customerId, request })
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
          setRecs({ status: 'error', message: noneStored ? 'No workers have been loaded for this request yet.' : errorMessage(error) })
          setAnnouncement('Restored your saved request, but its workers could not be loaded.')
        }
      }
    } catch (error) {
      if (signal.aborted) return
      if (error instanceof MarketplaceApiError && error.code === 'service_request_not_found') {
        forget()
      } else {
        setRecovery({ status: 'failed', message: errorMessage(error), offline: error instanceof MarketplaceApiError && error.status === null })
        setAnnouncement('Your saved request could not be restored right now.')
      }
    } finally {
      end(op)
      if (mountedRef.current) {
        setRecovery((r) => (r.status === 'restoring' ? { status: 'failed', message: 'Restoring your request was interrupted.', offline: false } : r))
        if (signal.aborted) settleInterruptedLoad()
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
    setRequestError(null)
    setCancelStep('idle')
    setCancelError(null)
    try {
      const current = await getServiceRequest(requestId, signal)
      setServiceRequest(current)
      let latest: MarketplaceRecommendations
      try {
        latest = await getLatestRecommendations(requestId, signal)
      } catch (error) {
        const noneStored = error instanceof MarketplaceApiError && error.code === 'recommendation_not_found'
        if (!noneStored) throw error
        if (current.status !== 'OPEN') {
          // Never recommended (generation failed) and no longer open: there is
          // nothing to show, and a closed request must not be ranked now.
          setRecs({ status: 'idle' })
          setAnnouncement(`Updated. Request status: ${STATUS_LABEL[current.status].toLowerCase()}.`)
          return
        }
        latest = await generateOnce(requestId, signal)
        setServiceRequest(latest.request)
      }
      setRecs({ status: 'ready', data: latest })
      setAnnouncement(`Updated. Request status: ${STATUS_LABEL[current.status].toLowerCase()}.`)
    } catch (error) {
      if (signal.aborted) return
      const message = errorMessage(error)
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
    setCancelStep('idle')
    setCancelError(null)
    try {
      const updated = await requestWorker(requestId, workerId, signal)
      setServiceRequest(updated)
      setAnnouncement(`Request sent to ${workerName ?? 'the worker'}. Waiting for them to accept.`)
    } catch (error) {
      if (signal.aborted) return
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

  /** The customer confirmed: ask the backend to cancel (OPEN → CANCELLED).
   * The page shows CANCELLED only once the backend returns it. */
  async function handleCancel() {
    if (!serviceRequest || opRef.current) return
    if (serviceRequest.status !== 'OPEN') {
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
      const conflict = error instanceof MarketplaceApiError && (error.code === 'request_not_open' || error.code === 'invalid_transition')
      if (conflict) {
        // Its status changed (e.g. a worker was requested): show the real one.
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

  const busy = submitting !== null || refreshing || requesting !== null || cancelStep === 'cancelling' || recovery.status === 'restoring'

  return (
    <>
      <title>Marketplace — Worker Marketplace</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Development preview</span>
            <nav className={styles.heroLinks} aria-label="Other views">
              <Link to={WORKER_INBOX.path} className={styles.workbenchLink}>
                Worker inbox <span aria-hidden="true">→</span>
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
          <div className={styles.contactRow}>
            <Field id={ids.name} label="Your name" error={fieldErrors.name}>
              <input
                id={ids.name}
                className={styles.input}
                type="text"
                autoComplete="name"
                value={form.name}
                onChange={(e) => update('name', e.target.value)}
                aria-invalid={fieldErrors.name ? true : undefined}
                aria-describedby={fieldErrors.name ? `${ids.name}-error` : undefined}
                required
              />
            </Field>
            <Field id={ids.phone} label="Phone number" error={fieldErrors.phone}>
              <input
                id={ids.phone}
                className={styles.input}
                type="tel"
                autoComplete="tel"
                inputMode="tel"
                placeholder="98765 43210"
                value={form.phone}
                onChange={(e) => update('phone', e.target.value)}
                aria-invalid={fieldErrors.phone ? true : undefined}
                aria-describedby={fieldErrors.phone ? `${ids.phone}-error` : undefined}
                required
              />
            </Field>
          </div>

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
            <p className={styles.formNote}>There’s no sign-in yet: this preview doesn’t verify who you are. Your phone number is saved with your request and isn’t shown to anyone on this page.</p>
            <button type="submit" className={styles.submit} disabled={busy} aria-busy={submitting !== null}>
              {submitting === 'request' ? 'Sending request…' : submitting === 'recommendations' ? 'Finding workers…' : 'Find workers'}
            </button>
          </div>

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
                <button type="button" className={styles.secondaryButton} onClick={refresh} disabled={busy} aria-busy={refreshing}>
                  {refreshing ? 'Refreshing…' : 'Refresh status'}
                </button>
                <span className={styles.poolNote}>Recommendations from {dateTime(recs.data.recommendationSet.generatedAt)}</span>
                {refreshError ? (
                  <p className={styles.formError} role="alert">
                    Couldn’t refresh: {refreshError}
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
 * action — offered only while the backend status is OPEN (the only status
 * the backend lets a customer cancel). A requested worker has NOT accepted
 * until the backend says ACCEPTED. */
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
      {request.status === 'OPEN' && cancelStep === 'idle' ? (
        <div className={styles.statusActions}>
          <button type="button" className={styles.secondaryButton} onClick={onStartCancel} disabled={busy} ref={cancelRef}>
            Cancel request
          </button>
        </div>
      ) : null}
      {request.status === 'OPEN' && cancelStep !== 'idle' ? (
        <div
          className={styles.statusActions}
          role="group"
          aria-labelledby={questionId}
          onKeyDown={(e) => {
            if (e.key === 'Escape' && !cancelling) onKeep()
          }}
        >
          <p className={styles.confirmQuestion} id={questionId}>
            Cancel this request? Workers can’t be requested for it afterwards, and this can’t be undone.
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
        No available worker offers this service in your area right now. Check again later with Refresh status, or send a new request for a different service or area.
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
