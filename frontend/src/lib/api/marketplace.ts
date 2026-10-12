import type {
  AccountRole,
  CustomerSessionProfile,
  MarketplaceAccount,
  MarketplaceCustomer,
  MarketplaceRecommendations,
  MarketplaceServiceRequest,
  NewCustomer,
  NewServiceRequest,
  PublicWorkerProfile,
  WorkerInbox,
  ServiceRequestStatus,
  ServiceRequestUrgency,
  SignedInAccount,
  SignUpInput,
  WorkerAvailability,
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

/** One request: the HTTP status and the parsed JSON body of a 2xx
 * response. Failures are MarketplaceApiErrors: `status` null when the
 * backend could not be reached, else the response's status — so a 2xx
 * whose body could not be read or parsed is still recognizable as a
 * success. An aborted request rethrows the abort. */
async function send(
  method: 'GET' | 'POST',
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

async function call(method: 'GET' | 'POST', path: string, body?: object, signal?: AbortSignal): Promise<unknown> {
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

  const customer = (raw: unknown, path: string): MarketplaceCustomer => {
    const r = obj(raw, path)
    return { id: str(r, 'id', path), name: str(r, 'name', path), zoneId: str(r, 'zone_id', path), createdAt: str(r, 'created_at', path) }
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

  return { customer, serviceRequest, recommendations, inbox, demoWorkers, signedIn, signedOut }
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

/** POST /api/marketplace/customers */
export async function createCustomer(input: NewCustomer, signal?: AbortSignal): Promise<MarketplaceCustomer> {
  const raw = await call('POST', '/customers', { name: input.name, phone: input.phone, zone_id: input.zoneId }, signal)
  return mapped(() => mapper('POST /api/marketplace/customers').customer(raw, 'response'))
}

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

/** POST …/cancel — the customer's cancel: OPEN → CANCELLED only. Any other
 * status is a 409 `request_not_open` (or `invalid_transition` if the status
 * changed concurrently); the returned record is the persisted request. */
export async function cancelServiceRequest(requestId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  const raw = await call('POST', `/service-requests/${encodeURIComponent(requestId)}/cancel`, {}, signal)
  return mapped(() => mapper('POST /api/marketplace/service-requests/<id>/cancel').serviceRequest(raw, 'response'))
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

async function workerAction(action: WorkerAction, requestId: string, workerId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  const raw = await call('POST', `/service-requests/${encodeURIComponent(requestId)}/${action}`, { worker_id: workerId }, signal)
  return mapped(() => mapper(`POST /api/marketplace/service-requests/<id>/${action}`).serviceRequest(raw, 'response'))
}

/** POST …/accept — REQUESTED → ACCEPTED, by the assigned worker only. */
export function acceptServiceRequest(requestId: string, workerId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  return workerAction('accept', requestId, workerId, signal)
}

/** POST …/decline — REQUESTED → OPEN (the worker is unassigned). */
export function declineServiceRequest(requestId: string, workerId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  return workerAction('decline', requestId, workerId, signal)
}

/** POST …/complete — ACCEPTED → COMPLETED, by the assigned worker only. */
export function completeServiceRequest(requestId: string, workerId: string, signal?: AbortSignal): Promise<MarketplaceServiceRequest> {
  return workerAction('complete', requestId, workerId, signal)
}
