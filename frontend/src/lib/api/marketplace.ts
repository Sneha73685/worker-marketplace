import type {
  AcceptAnswer,
  AcceptedJobCustomer,
  AccountRole,
  ContactUnavailableReason,
  CustomerServiceRequests,
  CustomerSessionProfile,
  JobRating,
  MarketplaceAccount,
  MarketplaceRecommendations,
  MarketplaceServiceRequest,
  NewServiceRequest,
  PublicWorkerProfile,
  RatingSubmission,
  ServiceRequestAssignment,
  ServiceRequestRating,
  WorkerInbox,
  ServiceRequestStatus,
  ServiceRequestUrgency,
  SignedInAccount,
  SignUpInput,
  WorkerAvailability,
  WorkerJob,
  WorkerJobHistory,
  WorkerProfile,
  WorkerProfileChanges,
  WorkerSessionProfile,
  WorkerVerificationStatus,
} from '../types'
import { shapeReader } from './liveShape'
import type { Raw } from './liveShape'

/**
 * The real marketplace API (marketplace/routes.py, records in
 * marketplace.db) — separate from the read-only research routes in
 * live.ts. These calls are same-origin: vite.config.ts proxies
 * /api/marketplace to VITE_DEMO_API_BASE, because the demo backend's CORS
 * headers only allow cross-origin GETs and these endpoints POST.
 *
 * The customer endpoints need the signed-in customer's session and act
 * only for that customer's own records; the worker endpoints need the
 * signed-in worker's session and act only for that worker's own profile,
 * inbox and assigned requests (the backend checks both). Request bodies
 * (which include phone numbers and, for sign-in, passwords) are never
 * logged.
 *
 * Accounts (signUp / signIn / signOut / getCurrentAccount) use a session
 * cookie the backend sets HttpOnly: the browser sends it on these
 * same-origin requests (credentials: 'same-origin'), and no code here ever
 * reads, stores or passes the token.
 */

const BASE = '/api/marketplace'

export class MarketplaceApiError extends Error {
  /** HTTP status; null when the backend could not be reached. */
  readonly status: number | null
  /** The backend's machine-readable error code (e.g. "worker_not_eligible"). */
  readonly code: string | null
  constructor(message: string, status: number | null, code: string | null) {
    super(message)
    this.name = 'MarketplaceApiError'
    this.status = status
    this.code = code
  }
}

type Method = 'GET' | 'POST' | 'PATCH'

/** One request: the HTTP status and the parsed JSON body of a 2xx
 * response. Failures are MarketplaceApiErrors: `status` null when the
 * backend could not be reached, else the response's status — so a 2xx
 * whose body could not be read or parsed is still recognizable as a
 * success. An aborted request rethrows the abort. */
async function send(
  method: Method,
  path: string,
  body?: object,
  signal?: AbortSignal,
  headers?: Record<string, string>,
): Promise<{ status: number; parsed: unknown }> {
  let response: Response
  try {
    response = await fetch(`${BASE}${path}`, {
      method,
      // Same-origin only: the session cookie goes to the marketplace API
      // through the Vite proxy and never to another origin.
      credentials: 'same-origin',
      headers: { ...(body === undefined ? {} : { 'Content-Type': 'application/json' }), ...headers },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    })
  } catch (error) {
    if (signal?.aborted) throw error
    throw new MarketplaceApiError('We couldn’t reach the marketplace. Check your connection and try again.', null, null)
  }

  let text: string
  try {
    text = await response.text()
  } catch (error) {
    if (signal?.aborted) throw error
    throw new MarketplaceApiError('The marketplace’s response was interrupted before it arrived.', response.status, null)
  }
  let parsed: unknown
  try {
    parsed = text ? JSON.parse(text) : undefined
  } catch {
    parsed = undefined
  }

  if (!response.ok) {
    const error = typeof parsed === 'object' && parsed !== null ? (parsed as Raw) : {}
    const message = typeof error.message === 'string' && error.message ? error.message : `The marketplace returned an error (${response.status}).`
    throw new MarketplaceApiError(message, response.status, typeof error.error === 'string' ? error.error : null)
  }
  if (parsed === undefined) {
    throw new MarketplaceApiError(`${method} ${BASE}${path} returned a response that is not JSON.`, response.status, null)
  }
  return { status: response.status, parsed }
}

async function call(method: Method, path: string, body?: object, signal?: AbortSignal): Promise<unknown> {
  return (await send(method, path, body, signal)).parsed
}

// ---------------------------------------------------------------------------
// Response mapping — explicit snake_case → camelCase, validated; a
// malformed response throws rather than being filled with defaults.
// ---------------------------------------------------------------------------

const STATUSES: readonly ServiceRequestStatus[] = ['OPEN', 'REQUESTED', 'ACCEPTED', 'COMPLETED', 'CANCELLED']
const URGENCIES: readonly ServiceRequestUrgency[] = ['flexible', 'soon', 'urgent']
const VERIFICATION: readonly WorkerVerificationStatus[] = ['unverified', 'verified']
const AVAILABILITY: readonly WorkerAvailability[] = ['available', 'unavailable']
const ROLES: readonly AccountRole[] = ['customer', 'worker']

// The exact fields the auth endpoints return (marketplace/routes.py
// _account_json / _profile_json), sorted. Anything more is refused, so
// nothing unexpected -- a phone number, say -- can slip into session state.
const ACCOUNT_KEYS = ['created_at', 'id', 'phone_verified', 'role']
const CUSTOMER_PROFILE_KEYS = ['id', 'name', 'zone_id']
const WORKER_PROFILE_KEYS = ['availability', 'category_id', 'id', 'name', 'verification_status', 'zone_id']
// The worker's own full profile (GET / PATCH /workers/<id>: the worker row
// plus its skills), sorted. Anything more is refused.
const OWN_WORKER_PROFILE_KEYS = [
  'availability', 'bio', 'category_id', 'created_at', 'id', 'name', 'phone', 'price', 'service_radius_km', 'skills',
  'verification_status', 'years_experience', 'zone_id',
]
const CUSTOMER_REQUESTS_KEYS = ['count', 'customer_id', 'service_requests']
// Marketplace M8 (marketplace/routes.py), sorted. Exactly these: no other
// field -- a login phone, an account record, a customer ID -- can slip in.
const PUBLIC_WORKER_KEYS = [
  'availability', 'bio', 'category_id', 'id', 'name', 'price', 'service_radius_km', 'skills', 'verification_status',
  'years_experience', 'zone_id',
]
const ASSIGNMENT_KEYS = ['contact_phone', 'contact_unavailable_reason', 'request_id', 'status', 'worker']
const CONTACT_UNAVAILABLE: readonly ContactUnavailableReason[] = ['no_worker_assigned', 'not_accepted', 'job_closed', 'contact_not_shared']
const ACCEPTED_JOB_CUSTOMER_KEYS = ['customer_name', 'request_id']
const WORKER_JOBS_KEYS = ['count', 'jobs', 'worker_id']
const WORKER_JOB_KEYS = [
  'accepted_at', 'budget', 'cancelled_at', 'category_id', 'completed_at', 'created_at', 'description', 'id', 'rating',
  'requested_at', 'status', 'urgency', 'zone_id',
]
// Marketplace M9 (marketplace/routes.py), sorted. A rating never names who
// gave it: no customer ID, name or phone can slip in.
const RATING_KEYS = ['comment', 'created_at', 'score']
const REQUEST_RATING_KEYS = ['can_rate', 'rating', 'request_id', 'status']
const FINISHED: readonly WorkerJob['status'][] = ['COMPLETED', 'CANCELLED']

function mapper(route: string) {
  const read = shapeReader(route)
  const { fail, obj, str, int, opt } = read
  const optStr = (raw: Raw, key: string, path: string): string | null => {
    const v = raw[key]
    if (v === null) return null
    if (typeof v !== 'string') fail(`${path}.${key}`, 'a string or null')
    return v as string
  }
  const oneOf = <T extends string>(allowed: readonly T[], raw: Raw, key: string, path: string): T => {
    const v = raw[key]
    if (!allowed.includes(v as T)) fail(`${path}.${key}`, `one of ${allowed.join(', ')}`)
    return v as T
  }

  const serviceRequest = (raw: unknown, path: string): MarketplaceServiceRequest => {
    const r = obj(raw, path)
    const urgency = r.urgency === null ? null : oneOf(URGENCIES, r, 'urgency', path)
    return {
      id: str(r, 'id', path),
      customerId: str(r, 'customer_id', path),
      description: str(r, 'description', path),
      categoryId: optStr(r, 'category_id', path),
      zoneId: str(r, 'zone_id', path),
      budget: opt(r, 'budget', path),
      urgency,
      status: oneOf(STATUSES, r, 'status', path),
      requestedWorkerId: optStr(r, 'requested_worker_id', path),
      createdAt: str(r, 'created_at', path),
      requestedAt: optStr(r, 'requested_at', path),
      acceptedAt: optStr(r, 'accepted_at', path),
      completedAt: optStr(r, 'completed_at', path),
      cancelledAt: optStr(r, 'cancelled_at', path),
    }
  }

  const worker = (raw: unknown, path: string): PublicWorkerProfile => {
    const r = obj(raw, path)
    const skills = read.arr(r.skills, `${path}.skills`).map((s, i) => {
      if (typeof s !== 'string') fail(`${path}.skills[${i}]`, 'a string')
      return s as string
    })
    return {
      id: str(r, 'id', path),
      name: str(r, 'name', path),
      zoneId: str(r, 'zone_id', path),
      serviceRadiusKm: int(r, 'service_radius_km', path),
      categoryId: str(r, 'category_id', path),
      yearsExperience: int(r, 'years_experience', path),
      price: int(r, 'price', path),
      bio: optStr(r, 'bio', path),
      verificationStatus: oneOf(VERIFICATION, r, 'verification_status', path),
      availability: oneOf(AVAILABILITY, r, 'availability', path),
      skills,
    }
  }

  const recommendations = (raw: unknown): MarketplaceRecommendations => {
    const r = obj(raw, 'response')
    const set = obj(r.recommendation_set, 'recommendation_set')
    return {
      request: serviceRequest(r.request, 'request'),
      recommendationSet: {
        id: str(set, 'id', 'recommendation_set'),
        modelVersion: str(set, 'model_version', 'recommendation_set'),
        generatedAt: str(set, 'generated_at', 'recommendation_set'),
        candidateCount: int(set, 'candidate_count', 'recommendation_set'),
      },
      workers: read.arr(r.workers, 'workers').map((entry, i) => {
        const e = obj(entry, `workers[${i}]`)
        return { rank: int(e, 'rank', `workers[${i}]`), worker: worker(e.worker, `workers[${i}].worker`) }
      }),
    }
  }

  const inbox = (raw: unknown): WorkerInbox => {
    const r = obj(raw, 'response')
    return {
      workerId: str(r, 'worker_id', 'response'),
      count: int(r, 'count', 'response'),
      serviceRequests: read.arr(r.service_requests, 'service_requests').map((entry, i) => serviceRequest(entry, `service_requests[${i}]`)),
    }
  }

  const demoWorkers = (raw: unknown): PublicWorkerProfile[] => {
    const r = obj(raw, 'response')
    return read.arr(r.workers, 'workers').map((entry, i) => worker(entry, `workers[${i}]`))
  }

  const exactly = (r: Raw, keys: readonly string[], path: string) => {
    const actual = Object.keys(r).sort()
    if (actual.length !== keys.length || actual.some((key, i) => key !== keys[i])) fail(path, `an object with exactly ${keys.join(', ')}`)
  }

  const workerProfile = (raw: unknown): WorkerProfile => {
    const r = obj(raw, 'response')
    exactly(r, OWN_WORKER_PROFILE_KEYS, 'response')
    return { ...worker(r, 'response'), phone: str(r, 'phone', 'response'), createdAt: str(r, 'created_at', 'response') }
  }

  const customerRequests = (raw: unknown): CustomerServiceRequests => {
    const r = obj(raw, 'response')
    exactly(r, CUSTOMER_REQUESTS_KEYS, 'response')
    const serviceRequests = read.arr(r.service_requests, 'service_requests').map((entry, i) => serviceRequest(entry, `service_requests[${i}]`))
    const count = int(r, 'count', 'response')
    if (count !== serviceRequests.length) fail('response.count', `the number of service_requests (${serviceRequests.length})`)
    return { customerId: str(r, 'customer_id', 'response'), count, serviceRequests }
  }

  const signedIn = (raw: unknown): SignedInAccount => {
    const r = obj(raw, 'response')
    exactly(r, ['account', 'profile'], 'response')
    const a = obj(r.account, 'account')
    exactly(a, ACCOUNT_KEYS, 'account')
    if (typeof a.phone_verified !== 'boolean') fail('account.phone_verified', 'a boolean')
    const account: MarketplaceAccount = {
      id: str(a, 'id', 'account'),
      role: oneOf(ROLES, a, 'role', 'account'),
      phoneVerified: a.phone_verified as boolean,
      createdAt: str(a, 'created_at', 'account'),
    }
    const p = obj(r.profile, 'profile')
    if (account.role === 'customer') {
      exactly(p, CUSTOMER_PROFILE_KEYS, 'profile')
      const profile: CustomerSessionProfile = { id: str(p, 'id', 'profile'), name: str(p, 'name', 'profile'), zoneId: str(p, 'zone_id', 'profile') }
      return { role: 'customer', account, profile }
    }
    exactly(p, WORKER_PROFILE_KEYS, 'profile')
    const profile: WorkerSessionProfile = {
      id: str(p, 'id', 'profile'),
      name: str(p, 'name', 'profile'),
      zoneId: str(p, 'zone_id', 'profile'),
      categoryId: str(p, 'category_id', 'profile'),
      availability: oneOf(AVAILABILITY, p, 'availability', 'profile'),
      verificationStatus: oneOf(VERIFICATION, p, 'verification_status', 'profile'),
    }
    return { role: 'worker', account, profile }
  }

  const signedOut = (raw: unknown): void => {
    const r = obj(raw, 'response')
    exactly(r, ['signed_out'], 'response')
    if (r.signed_out !== true) fail('response.signed_out', 'true')
  }

  const assignment = (raw: unknown): ServiceRequestAssignment => {
    const r = obj(raw, 'response')
    exactly(r, ASSIGNMENT_KEYS, 'response')
    let assigned: PublicWorkerProfile | null = null
    if (r.worker !== null) {
      exactly(obj(r.worker, 'worker'), PUBLIC_WORKER_KEYS, 'worker')
      assigned = worker(r.worker, 'worker')
    }
    const status = oneOf(STATUSES, r, 'status', 'response')
    const reason = r.contact_unavailable_reason === null ? null : oneOf(CONTACT_UNAVAILABLE, r, 'contact_unavailable_reason', 'response')
    const contactPhone = optStr(r, 'contact_phone', 'response')
    // A phone exactly when no reason is given -- and only for an ACCEPTED
    // job with a worker. Anything else is refused, never half-shown.
    if ((contactPhone === null) === (reason === null)) fail('response.contact_phone', 'set exactly when contact_unavailable_reason is null')
    if (contactPhone !== null && (status !== 'ACCEPTED' || assigned === null)) fail('response.contact_phone', 'null unless an assigned worker has accepted')
    return { requestId: str(r, 'request_id', 'response'), status, worker: assigned, contactPhone, contactUnavailableReason: reason }
  }

  const acceptedJobCustomer = (raw: unknown): AcceptedJobCustomer => {
    const r = obj(raw, 'response')
    exactly(r, ACCEPTED_JOB_CUSTOMER_KEYS, 'response')
    return { requestId: str(r, 'request_id', 'response'), customerName: str(r, 'customer_name', 'response') }
  }

  /** A rating, or null: an integer score from 1 to 5, a comment that is
   * null or non-blank text, and its time. */
  const jobRating = (raw: unknown, path: string): JobRating | null => {
    if (raw === null) return null
    const r = obj(raw, path)
    exactly(r, RATING_KEYS, path)
    const score = int(r, 'score', path)
    if (!Number.isInteger(score) || score < 1 || score > 5) fail(`${path}.score`, 'an integer from 1 to 5')
    const comment = optStr(r, 'comment', path)
    if (comment !== null && comment.trim() === '') fail(`${path}.comment`, 'null or non-blank text')
    return { score, comment, createdAt: str(r, 'created_at', path) }
  }

  const requestRating = (raw: unknown): ServiceRequestRating => {
    const r = obj(raw, 'response')
    exactly(r, REQUEST_RATING_KEYS, 'response')
    const status = oneOf(STATUSES, r, 'status', 'response')
    const rating = jobRating(r.rating, 'rating')
    const canRate = read.bool(r, 'can_rate', 'response')
    // Only a COMPLETED request is rated, or can be; it can be only while unrated.
    if (rating !== null && status !== 'COMPLETED') fail('response.rating', 'null unless the request is COMPLETED')
    if (canRate !== (status === 'COMPLETED' && rating === null)) fail('response.can_rate', 'true exactly for an unrated COMPLETED request')
    return { requestId: str(r, 'request_id', 'response'), status, rating, canRate }
  }

  const workerJob = (raw: unknown, path: string): WorkerJob => {
    const r = obj(raw, path)
    exactly(r, WORKER_JOB_KEYS, path)
    const status = oneOf(FINISHED, r, 'status', path)
    const rating = jobRating(r.rating, `${path}.rating`)
    if (rating !== null && status !== 'COMPLETED') fail(`${path}.rating`, 'null unless the job is COMPLETED')
    return {
      id: str(r, 'id', path),
      description: str(r, 'description', path),
      categoryId: optStr(r, 'category_id', path),
      zoneId: str(r, 'zone_id', path),
      budget: opt(r, 'budget', path),
      urgency: r.urgency === null ? null : oneOf(URGENCIES, r, 'urgency', path),
      status,
      createdAt: str(r, 'created_at', path),
      requestedAt: optStr(r, 'requested_at', path),
      acceptedAt: optStr(r, 'accepted_at', path),
      completedAt: optStr(r, 'completed_at', path),
      cancelledAt: optStr(r, 'cancelled_at', path),
      rating,
    }
  }

  const workerJobs = (raw: unknown): WorkerJobHistory => {
    const r = obj(raw, 'response')
    exactly(r, WORKER_JOBS_KEYS, 'response')
    const jobs = read.arr(r.jobs, 'jobs').map((entry, i) => workerJob(entry, `jobs[${i}]`))
    const count = int(r, 'count', 'response')
    if (count !== jobs.length) fail('response.count', `the number of jobs (${jobs.length})`)
    return { workerId: str(r, 'worker_id', 'response'), count, jobs }
  }

  return {
    serviceRequest, recommendations, inbox, demoWorkers, signedIn, signedOut, workerProfile, customerRequests, assignment,
    acceptedJobCustomer, workerJobs, requestRating,
  }
}

/** Runs a mapper; a shape error becomes a MarketplaceApiError like any other. */
function mapped<T>(map: () => T): T {
  try {
    return map()
  } catch (error) {
    if (error instanceof MarketplaceApiError) throw error
    throw new MarketplaceApiError(error instanceof Error ? error.message : 'The marketplace returned an unexpected response.', null, null)
  }
}

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

/** The header naming one logical submission (marketplace/routes.py). Keys
 * travel only in this header — never in a URL. */
const IDEMPOTENCY_HEADER = 'Idempotency-Key'

/** The backend's 404 code for a key with no committed request. */
export const IDEMPOTENCY_KEY_NOT_FOUND = 'idempotency_key_not_found'

/**
 * POST /api/marketplace/service-requests — always created OPEN.
 * Idempotent: every POST with the same `idempotencyKey` and the same input
 * converges on one request (201 when this POST created it, 200 when it
 * already existed); the same key with a different input is 409
 * `idempotency_key_reused`. A 2xx whose body cannot be read or mapped
 * throws a MarketplaceApiError carrying that 2xx `status`: the request
 * exists, so resolve it with getServiceRequestByIdempotencyKey.
 */
export async function createServiceRequest(input: NewServiceRequest, idempotencyKey: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  const { status, parsed } = await send(
    'POST',
    '/service-requests',
    {
      customer_id: input.customerId,
      description: input.description,
      zone_id: input.zoneId,
      category_id: input.categoryId,
      budget: input.budget,
      urgency: input.urgency,
    },
    signal,
    { [IDEMPOTENCY_HEADER]: idempotencyKey },
  )
  try {
    return mapper('POST /api/marketplace/service-requests').serviceRequest(parsed, 'response')
  } catch (error) {
    throw new MarketplaceApiError(error instanceof Error ? error.message : 'The marketplace returned an unexpected response.', status, null)
  }
}

/** GET /api/marketplace/service-request-by-key — the request created under
 * `idempotencyKey` (sent as a header). 404 `idempotency_key_not_found`
 * means nothing has been committed under the key YET: a delayed POST may
 * still arrive, so it is never a reason to abandon the key. */
export async function getServiceRequestByIdempotencyKey(idempotencyKey: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  const { parsed } = await send('GET', '/service-request-by-key', undefined, signal, { [IDEMPOTENCY_HEADER]: idempotencyKey })
  return mapped(() => mapper('GET /api/marketplace/service-request-by-key').serviceRequest(parsed, 'response'))
}

/** GET /api/marketplace/service-requests/<id> — the current persisted request. */
export async function getServiceRequest(requestId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  const raw = await call('GET', `/service-requests/${encodeURIComponent(requestId)}`, undefined, signal)
  return mapped(() => mapper('GET /api/marketplace/service-requests/<id>').serviceRequest(raw, 'response'))
}

/** POST …/recommendations — ranks the available workers and stores a NEW set. */
export async function generateRecommendations(requestId: string, signal?: AbortSignal): Promise<MarketplaceRecommendations> {
  const { status, parsed } = await send('POST', `/service-requests/${encodeURIComponent(requestId)}/recommendations`, {}, signal)
  try {
    return mapper('POST /api/marketplace/service-requests/<id>/recommendations').recommendations(parsed)
  } catch (error) {
    // Keep the success status (like createServiceRequest): the set was
    // stored even though this response can't be used.
    throw new MarketplaceApiError(error instanceof Error ? error.message : 'The marketplace returned an unexpected response.', status, null)
  }
}

/** GET …/recommendations — the latest stored set; never re-ranks. */
export async function getLatestRecommendations(requestId: string, signal?: AbortSignal): Promise<MarketplaceRecommendations> {
  const raw = await call('GET', `/service-requests/${encodeURIComponent(requestId)}/recommendations`, undefined, signal)
  return mapped(() => mapper('GET /api/marketplace/service-requests/<id>/recommendations').recommendations(raw))
}

/** POST …/request-worker — OPEN → REQUESTED for one currently eligible worker. */
export async function requestWorker(requestId: string, workerId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  const raw = await call('POST', `/service-requests/${encodeURIComponent(requestId)}/request-worker`, { worker_id: workerId }, signal)
  return mapped(() => mapper('POST /api/marketplace/service-requests/<id>/request-worker').serviceRequest(raw, 'response'))
}

/** POST …/cancel — the customer's cancel: OPEN, REQUESTED or ACCEPTED →
 * CANCELLED. A COMPLETED or CANCELLED request is a 409
 * `request_not_cancellable` (`invalid_transition` if the status changed
 * concurrently); the returned record is the persisted request. */
export async function cancelServiceRequest(requestId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  const raw = await call('POST', `/service-requests/${encodeURIComponent(requestId)}/cancel`, {}, signal)
  return mapped(() => mapper('POST /api/marketplace/service-requests/<id>/cancel').serviceRequest(raw, 'response'))
}

/** GET /api/marketplace/customers/<id>/service-requests — the signed-in
 * customer's own requests, newest first. `customerId` must be the
 * session's own customer profile ID (callers bind it from the session);
 * another ID is 404 `customer_not_found`. A response for any other
 * customer, or containing another customer's request, is refused. */
export async function listCustomerServiceRequests(customerId: string, signal?: AbortSignal): Promise<CustomerServiceRequests> {
  const raw = await call('GET', `/customers/${encodeURIComponent(customerId)}/service-requests`, undefined, signal)
  return mapped(() => {
    const route = 'GET /api/marketplace/customers/<id>/service-requests'
    const list = mapper(route).customerRequests(raw)
    const { fail } = shapeReader(route)
    if (list.customerId !== customerId) fail('response.customer_id', 'the customer that was asked for')
    list.serviceRequests.forEach((request, i) => {
      if (request.customerId !== customerId) fail(`service_requests[${i}].customer_id`, 'the customer that was asked for')
    })
    return list
  })
}

// ---------------------------------------------------------------------------
// Accounts and sessions (/api/marketplace/auth/*). The session is the
// HttpOnly mp_session cookie: set by signUp / signIn, cleared by signOut,
// sent automatically -- never seen here. Every 4xx/5xx is a
// MarketplaceApiError carrying the backend's status and `error` code
// (e.g. 409 phone_already_registered, 401 invalid_credentials).
// ---------------------------------------------------------------------------

/** The `error` code /auth/me answers with when nobody is signed in. */
export const NOT_AUTHENTICATED = 'not_authenticated'

function signUpBody(input: SignUpInput): Record<string, unknown> {
  const body: Record<string, unknown> = { role: input.role, phone: input.phone, password: input.password, name: input.name, zone_id: input.zoneId }
  if (input.role === 'worker') {
    body.service_radius_km = input.serviceRadiusKm
    body.category_id = input.categoryId
    body.years_experience = input.yearsExperience
    body.price = input.price
    if (input.bio !== undefined) body.bio = input.bio
    if (input.skills !== undefined) body.skills = input.skills
    if (input.availability !== undefined) body.availability = input.availability
  }
  return body
}

/** POST /api/marketplace/auth/signup — a new account and its profile,
 * signed in (201). 409 `phone_already_registered`; 400 for invalid or
 * refused fields. */
export async function signUp(input: SignUpInput, signal?: AbortSignal): Promise<SignedInAccount> {
  const raw = await call('POST', '/auth/signup', signUpBody(input), signal)
  return mapped(() => mapper('POST /api/marketplace/auth/signup').signedIn(raw))
}

/** POST /api/marketplace/auth/login — 401 `invalid_credentials` for any
 * failed sign-in (unknown phone, wrong password, disabled account alike). */
export async function signIn(phone: string, password: string, signal?: AbortSignal): Promise<SignedInAccount> {
  const raw = await call('POST', '/auth/login', { phone, password }, signal)
  return mapped(() => mapper('POST /api/marketplace/auth/login').signedIn(raw))
}

/** POST /api/marketplace/auth/logout — `{}` in, `{"signed_out": true}` out.
 * Idempotent; a 500 means the server could not confirm the sign-out (the
 * browser cookie is cleared regardless). */
export async function signOut(signal?: AbortSignal): Promise<void> {
  const raw = await call('POST', '/auth/logout', {}, signal)
  mapped(() => mapper('POST /api/marketplace/auth/logout').signedOut(raw))
}

/** GET /api/marketplace/auth/me — who is signed in, or null when nobody is
 * (exactly the 401 `not_authenticated` answer). Any other failure throws:
 * an unreachable or failing backend is not "signed out". */
export async function getCurrentAccount(signal?: AbortSignal): Promise<SignedInAccount | null> {
  let raw: unknown
  try {
    raw = await call('GET', '/auth/me', undefined, signal)
  } catch (error) {
    if (error instanceof MarketplaceApiError && error.status === 401 && error.code === NOT_AUTHENTICATED) return null
    throw error
  }
  return mapped(() => mapper('GET /api/marketplace/auth/me').signedIn(raw))
}

// ---------------------------------------------------------------------------
// Worker side, for the signed-in worker. `workerId` (in the URL for the
// inbox, in the body for actions) must be the session's own worker profile
// ID: another worker's inbox is 404 `worker_not_found`, a different body
// ID is 403 `worker_mismatch`, and a request not assigned to this worker
// is 404 `service_request_not_found`. The session decides who acts.
// ---------------------------------------------------------------------------

/** The camelCase → API field of every change a worker may send. `skills`,
 * `id`, `created_at` and `verification_status` are deliberately absent. */
const WORKER_CHANGE_FIELDS: Record<keyof WorkerProfileChanges, string> = {
  name: 'name',
  phone: 'phone',
  zoneId: 'zone_id',
  serviceRadiusKm: 'service_radius_km',
  categoryId: 'category_id',
  yearsExperience: 'years_experience',
  price: 'price',
  bio: 'bio',
  availability: 'availability',
}

/** The PATCH body for `changes`: only the editable fields that are present
 * (an `undefined` value is "unchanged", never sent). Throws before anything
 * is sent for a key outside WorkerProfileChanges — a cast can't smuggle in
 * `skills` or a read-only field — and for an empty change (the backend
 * would answer 400 `empty_update`). Values are not validated here: the
 * backend does that and is the authority. */
export function workerProfilePatchBody(changes: WorkerProfileChanges): Record<string, unknown> {
  const body: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(changes)) {
    if (!Object.hasOwn(WORKER_CHANGE_FIELDS, key)) throw new Error(`${key} is not an editable worker profile field.`)
    if (value !== undefined) body[WORKER_CHANGE_FIELDS[key as keyof WorkerProfileChanges]] = value
  }
  if (Object.keys(body).length === 0) throw new Error('A worker profile update needs at least one change.')
  return body
}

/** GET /api/marketplace/workers/<id> — the signed-in worker's own full
 * profile. `workerId` must be the session's own worker profile ID (callers
 * bind it from the session); another ID is 404 `worker_not_found`. A
 * response for any other worker is refused. */
export async function getWorkerProfile(workerId: string, signal?: AbortSignal): Promise<WorkerProfile> {
  const raw = await call('GET', `/workers/${encodeURIComponent(workerId)}`, undefined, signal)
  return mapped(() => ownProfile('GET /api/marketplace/workers/<id>', raw, workerId))
}

/** PATCH /api/marketplace/workers/<id> — change the signed-in worker's own
 * profile (only the fields in `changes`; all-or-nothing) and return the
 * whole updated profile. 400 `invalid_field` / `unknown_field` /
 * `read_only_field` / `empty_update`; 404 `worker_not_found` for any ID but
 * the session's own. A `phone` change never changes the login phone. */
export async function updateWorkerProfile(workerId: string, changes: WorkerProfileChanges, signal?: AbortSignal): Promise<WorkerProfile> {
  const body = workerProfilePatchBody(changes)
  const { status, parsed } = await send('PATCH', `/workers/${encodeURIComponent(workerId)}`, body, signal)
  try {
    return ownProfile('PATCH /api/marketplace/workers/<id>', parsed, workerId)
  } catch (error) {
    // Keep the success status (like createServiceRequest): the update was
    // committed even though this response can't be used.
    throw new MarketplaceApiError(error instanceof Error ? error.message : 'The marketplace returned an unexpected response.', status, null)
  }
}

function ownProfile(route: string, raw: unknown, workerId: string): WorkerProfile {
  const profile = mapper(route).workerProfile(raw)
  if (profile.id !== workerId) shapeReader(route).fail('response.id', 'the worker that was asked for')
  return profile
}

/** GET /api/marketplace/workers/<id>/service-requests — REQUESTED and
 * ACCEPTED requests addressed to this worker; 404 `worker_not_found`. */
export async function getWorkerInbox(workerId: string, signal?: AbortSignal): Promise<WorkerInbox> {
  const raw = await call('GET', `/workers/${encodeURIComponent(workerId)}/service-requests`, undefined, signal)
  return mapped(() => mapper('GET /api/marketplace/workers/<id>/service-requests').inbox(raw))
}

/** GET /api/marketplace/dev/demo-workers — DEVELOPMENT ONLY: the fictional
 * profiles `python -m marketplace.demo_seed --allow-demo-data` created
 * (public fields only; empty until it has been run). Not a worker directory
 * and not a sign-in. */
export async function listDemoWorkers(signal?: AbortSignal): Promise<PublicWorkerProfile[]> {
  const raw = await call('GET', '/dev/demo-workers', undefined, signal)
  return mapped(() => mapper('GET /api/marketplace/dev/demo-workers').demoWorkers(raw))
}

type WorkerAction = 'accept' | 'decline' | 'complete'

async function workerAction(action: WorkerAction, requestId: string, body: object, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  const raw = await call('POST', `/service-requests/${encodeURIComponent(requestId)}/${action}`, body, signal)
  return mapped(() => mapper(`POST /api/marketplace/service-requests/<id>/${action}`).serviceRequest(raw, 'response'))
}

/** The 409 codes of an accept that the worker's contact-sharing answer
 * decides (Marketplace M8). */
export const CONTACT_SHARE_REQUIRED = 'contact_share_required'
export const CONTACT_SHARE_UNAVAILABLE = 'contact_share_unavailable'
export const CONTACT_PHONE_CHANGED = 'contact_phone_changed'

/** POST …/accept — REQUESTED → ACCEPTED, by the assigned worker only.
 * `answer` is required: the worker's answer to sharing their profile
 * contact phone with this job's customer, naming the exact number they
 * were shown when sharing. A job assigned since the event log began is
 * accepted only with a sharing answer (else 409 `contact_share_required`);
 * one assigned before it only without (sharing is 409
 * `contact_share_unavailable`); a number that is no longer the profile's
 * is 409 `contact_phone_changed`. Nothing changes on any refusal. */
export function acceptServiceRequest(requestId: string, workerId: string, answer: AcceptAnswer, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  if (answer?.shareContact === true && typeof answer.contactPhone === 'string' && answer.contactPhone !== '') {
    return workerAction('accept', requestId, { worker_id: workerId, share_contact: true, contact_phone: answer.contactPhone }, signal)
  }
  if (answer?.shareContact === false && !('contactPhone' in answer)) {
    return workerAction('accept', requestId, { worker_id: workerId, share_contact: false }, signal)
  }
  throw new Error('Accepting a job needs an explicit contact-sharing answer, with the phone shown when sharing.')
}

/** POST …/decline — REQUESTED → OPEN (the worker is unassigned). */
export function declineServiceRequest(requestId: string, workerId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  return workerAction('decline', requestId, { worker_id: workerId }, signal)
}

/** POST …/complete — ACCEPTED → COMPLETED, by the assigned worker only. */
export function completeServiceRequest(requestId: string, workerId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  return workerAction('complete', requestId, { worker_id: workerId }, signal)
}

// ---------------------------------------------------------------------------
// Accepted-job handoff (Marketplace M8)
// ---------------------------------------------------------------------------

/** GET /api/marketplace/service-requests/<id>/assignment — the signed-in
 * customer's own request's assigned worker (public profile), and their
 * contact phone only while an accepted job's worker has agreed to share
 * it. Another customer's request is 404 `service_request_not_found`. A
 * response about another request, with fields beyond the documented ones,
 * or with a phone where none is allowed, is refused. */
export async function getServiceRequestAssignment(requestId: string, signal?: AbortSignal): Promise<ServiceRequestAssignment> {
  const raw = await call('GET', `/service-requests/${encodeURIComponent(requestId)}/assignment`, undefined, signal)
  return mapped(() => {
    const route = 'GET /api/marketplace/service-requests/<id>/assignment'
    const assignment = mapper(route).assignment(raw)
    if (assignment.requestId !== requestId) shapeReader(route).fail('response.request_id', 'the request that was asked for')
    return assignment
  })
}

/** GET /api/marketplace/workers/<id>/service-requests/<request_id>/customer —
 * the customer's name for the signed-in worker's own accepted job, only
 * after they agreed to share their contact phone on it. 409
 * `customer_details_unavailable` otherwise; 404 `service_request_not_found`
 * for a request not assigned to them. */
export async function getAcceptedJobCustomer(workerId: string, requestId: string, signal?: AbortSignal): Promise<AcceptedJobCustomer> {
  const raw = await call(
    'GET', `/workers/${encodeURIComponent(workerId)}/service-requests/${encodeURIComponent(requestId)}/customer`, undefined, signal,
  )
  return mapped(() => {
    const route = 'GET /api/marketplace/workers/<id>/service-requests/<request_id>/customer'
    const customer = mapper(route).acceptedJobCustomer(raw)
    if (customer.requestId !== requestId) shapeReader(route).fail('response.request_id', 'the request that was asked for')
    return customer
  })
}

/** The 409 code for a worker's own job whose customer details aren't shared. */
export const CUSTOMER_DETAILS_UNAVAILABLE = 'customer_details_unavailable'

/** GET /api/marketplace/workers/<id>/jobs — the signed-in worker's own
 * finished jobs, most recently finished first; no customer fields. */
export async function getWorkerJobHistory(workerId: string, signal?: AbortSignal): Promise<WorkerJobHistory> {
  const raw = await call('GET', `/workers/${encodeURIComponent(workerId)}/jobs`, undefined, signal)
  return mapped(() => {
    const route = 'GET /api/marketplace/workers/<id>/jobs'
    const history = mapper(route).workerJobs(raw)
    if (history.workerId !== workerId) shapeReader(route).fail('response.worker_id', 'the worker that was asked for')
    return history
  })
}

// ---------------------------------------------------------------------------
// Ratings (Marketplace M9)
// ---------------------------------------------------------------------------

/** The 409 codes of a rating the request's state or an earlier rating refuses. */
export const REQUEST_NOT_COMPLETED = 'request_not_completed'
export const RATING_ALREADY_SUBMITTED = 'rating_already_submitted'

function requestRatingFor(route: string, raw: unknown, requestId: string): ServiceRequestRating {
  const rating = mapper(route).requestRating(raw)
  if (rating.requestId !== requestId) shapeReader(route).fail('response.request_id', 'the request that was asked for')
  return rating
}

/** GET /api/marketplace/service-requests/<id>/rating — the signed-in
 * customer's own request's rating (null if none yet) and whether it can be
 * rated now. Another customer's request is 404 `service_request_not_found`.
 * A response about another request, with fields beyond the documented
 * ones, or inconsistent with its status, is refused. */
export async function getServiceRequestRating(requestId: string, signal?: AbortSignal): Promise<ServiceRequestRating> {
  const raw = await call('GET', `/service-requests/${encodeURIComponent(requestId)}/rating`, undefined, signal)
  return mapped(() => requestRatingFor('GET /api/marketplace/service-requests/<id>/rating', raw, requestId))
}

/** POST /api/marketplace/service-requests/<id>/rating — rate the signed-in
 * customer's own COMPLETED request, once. `created` is true for a new
 * rating (201) and false when the same rating was already stored (200: a
 * resend after a lost response). A different second rating is 409
 * `rating_already_submitted`; a request that isn't COMPLETED is 409
 * `request_not_completed`. The comment is sent only when there is one.
 *
 * Never retried here. A 2xx whose body cannot be read or mapped throws a
 * MarketplaceApiError carrying that 2xx `status`: the rating was stored,
 * so read it back with getServiceRequestRating. */
export async function submitServiceRequestRating(
  requestId: string,
  submission: RatingSubmission,
  signal?: AbortSignal,
): Promise<{ rating: ServiceRequestRating; created: boolean }> {
  const body = submission.comment === null ? { score: submission.score } : { score: submission.score, comment: submission.comment }
  const { status, parsed } = await send('POST', `/service-requests/${encodeURIComponent(requestId)}/rating`, body, signal)
  try {
    return { rating: requestRatingFor('POST /api/marketplace/service-requests/<id>/rating', parsed, requestId), created: status === 201 }
  } catch (error) {
    throw new MarketplaceApiError(error instanceof Error ? error.message : 'The marketplace returned an unexpected response.', status, null)
  }
}
