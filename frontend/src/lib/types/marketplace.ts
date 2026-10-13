/**
 * Real marketplace records (marketplace/ in the backend, persisted in
 * marketplace.db) — deliberately separate from the research world's
 * LiveTask / LiveWorker / LiveRankedCandidate, which describe the simulated
 * city. IDs here are UUIDs; none of them exists in the research world.
 */

export type ServiceRequestStatus = 'OPEN' | 'REQUESTED' | 'ACCEPTED' | 'COMPLETED' | 'CANCELLED'

export type ServiceRequestUrgency = 'flexible' | 'soon' | 'urgent'

export type WorkerVerificationStatus = 'unverified' | 'verified'

export type WorkerAvailability = 'available' | 'unavailable'

export interface MarketplaceServiceRequest {
  id: string
  customerId: string
  description: string
  /** null: the customer did not name a service (or chose "not sure"). */
  categoryId: string | null
  zoneId: string
  budget: number | null
  urgency: ServiceRequestUrgency | null
  status: ServiceRequestStatus
  requestedWorkerId: string | null
  createdAt: string
  requestedAt: string | null
  acceptedAt: string | null
  completedAt: string | null
  cancelledAt: string | null
}

/** A worker as a customer may see them before hiring: no phone number. */
export interface PublicWorkerProfile {
  id: string
  name: string
  zoneId: string
  serviceRadiusKm: number
  categoryId: string
  yearsExperience: number
  price: number
  bio: string | null
  verificationStatus: WorkerVerificationStatus
  availability: WorkerAvailability
  skills: string[]
}

/** The signed-in worker's own full profile (GET / PATCH
 * /api/marketplace/workers/<id>): the public profile plus the profile's
 * contact `phone` — which is NOT the account's login phone — and when it
 * was created. Only the worker themself ever reads this. */
export interface WorkerProfile extends PublicWorkerProfile {
  phone: string
  createdAt: string
}

/** What a worker may change on their own profile (marketplace/routes.py
 * WORKER_PATCHABLE), minus `skills`, which stay read-only in the UI. `id`,
 * `createdAt` and `verificationStatus` are set by the marketplace and can
 * never be sent. The backend validates every value and is the authority. */
export interface WorkerProfileChanges {
  name?: string
  /** The profile's contact phone; the login phone never changes. */
  phone?: string
  zoneId?: string
  serviceRadiusKm?: number
  categoryId?: string
  yearsExperience?: number
  price?: number
  bio?: string | null
  availability?: WorkerAvailability
}

/** One customer's own requests, newest first
 * (GET /api/marketplace/customers/<id>/service-requests). */
export interface CustomerServiceRequests {
  customerId: string
  count: number
  serviceRequests: MarketplaceServiceRequest[]
}

export interface RecommendationSetSummary {
  id: string
  modelVersion: string
  generatedAt: string
  /** Available workers that passed the eligibility filter (≥ the number shown). */
  candidateCount: number
}

export interface RecommendedWorker {
  rank: number
  worker: PublicWorkerProfile
}

/** One stored recommendation set, as the recommendation endpoints return it. */
export interface MarketplaceRecommendations {
  request: MarketplaceServiceRequest
  recommendationSet: RecommendationSetSummary
  workers: RecommendedWorker[]
}

export interface NewServiceRequest {
  customerId: string
  description: string
  zoneId: string
  categoryId: string | null
  budget: number | null
  urgency: ServiceRequestUrgency | null
}

/** A worker's inbox (GET /api/marketplace/workers/<id>/service-requests):
 * the requests currently addressed to them — REQUESTED or ACCEPTED only,
 * most recently requested first. Declined (back to OPEN) and COMPLETED
 * requests are not in it. */
export interface WorkerInbox {
  workerId: string
  count: number
  serviceRequests: MarketplaceServiceRequest[]
}

// ---------------------------------------------------------------------------
// Accepted-job handoff (Marketplace M8). A worker accepts a job only with
// consent to share their profile contact phone with its customer; the
// customer then sees that phone, and the worker the customer's name, while
// that job stays ACCEPTED. Nothing else crosses.
// ---------------------------------------------------------------------------

/** A worker's answer when accepting a job: share their profile contact
 * phone — naming the exact number they were shown — or, only where the
 * backend says sharing isn't possible, accept without sharing. */
export type AcceptAnswer = { shareContact: true; contactPhone: string } | { shareContact: false }

/** Why an assignment response carries no contact phone. `contact_not_shared`
 * covers both "accepted without sharing" and "the worker's account is
 * unavailable" — deliberately not told apart. */
export type ContactUnavailableReason = 'no_worker_assigned' | 'not_accepted' | 'job_closed' | 'contact_not_shared'

/** A customer's own request's assigned worker
 * (GET /api/marketplace/service-requests/<id>/assignment). `contactPhone`
 * is set exactly when `contactUnavailableReason` is null. */
export interface ServiceRequestAssignment {
  requestId: string
  status: ServiceRequestStatus
  worker: PublicWorkerProfile | null
  contactPhone: string | null
  contactUnavailableReason: ContactUnavailableReason | null
}

/** The customer of a worker's own accepted, consented job
 * (GET /api/marketplace/workers/<id>/service-requests/<request_id>/customer):
 * the name only — never an ID or a phone. */
export interface AcceptedJobCustomer {
  requestId: string
  customerName: string
}

/** One finished job in a worker's history: the job itself, never the customer. */
export interface WorkerJob {
  id: string
  description: string
  categoryId: string | null
  zoneId: string
  budget: number | null
  urgency: ServiceRequestUrgency | null
  status: 'COMPLETED' | 'CANCELLED'
  createdAt: string
  requestedAt: string | null
  acceptedAt: string | null
  completedAt: string | null
  cancelledAt: string | null
  /** The customer's rating (Marketplace M9); only ever on a COMPLETED job. */
  rating: JobRating | null
}

/** A customer's rating of a completed job (Marketplace M9), as both the
 * customer who gave it and the worker it is about see it: never who gave
 * it. `comment` is the customer's own text, already trimmed by the
 * marketplace — untrusted, shown only as text. */
export interface JobRating {
  /** An integer from 1 to 5. */
  score: number
  comment: string | null
  createdAt: string
}

/** What a customer sends to rate a completed job: a 1–5 integer score and
 * an optional comment, trimmed (never blank). */
export interface RatingSubmission {
  score: number
  comment: string | null
}

/** A customer's own request's rating
 * (GET/POST /api/marketplace/service-requests/<id>/rating). `canRate` is
 * true only for a COMPLETED request with no rating yet. */
export interface ServiceRequestRating {
  requestId: string
  status: ServiceRequestStatus
  rating: JobRating | null
  canRate: boolean
}

/** A worker's job history (GET /api/marketplace/workers/<id>/jobs):
 * COMPLETED jobs and jobs CANCELLED while assigned to them, most recently
 * finished first. */
export interface WorkerJobHistory {
  workerId: string
  count: number
  jobs: WorkerJob[]
}

// ---------------------------------------------------------------------------
// Accounts (POST /api/marketplace/auth/signup | login, GET /auth/me). The
// session itself is an HttpOnly cookie the browser holds: no token ever
// appears in these types or in JavaScript.
// ---------------------------------------------------------------------------

export type AccountRole = 'customer' | 'worker'

/** The signed-in account as the backend shows it: no phone, no password
 * hash, no session data. `phoneVerified` is always false until the
 * marketplace verifies phone numbers. */
export interface MarketplaceAccount {
  id: string
  role: AccountRole
  phoneVerified: boolean
  createdAt: string
}

/** A signed-in customer's own profile, as much as the session UI needs. */
export interface CustomerSessionProfile {
  id: string
  name: string
  zoneId: string
}

/** A signed-in worker's own profile, as much as the session UI needs. */
export interface WorkerSessionProfile {
  id: string
  name: string
  zoneId: string
  categoryId: string
  availability: WorkerAvailability
  verificationStatus: WorkerVerificationStatus
}

/** Who is signed in: the role decides the profile's shape. */
export type SignedInAccount =
  | { role: 'customer'; account: MarketplaceAccount; profile: CustomerSessionProfile }
  | { role: 'worker'; account: MarketplaceAccount; profile: WorkerSessionProfile }

/** Signup for a customer: the account fields plus the customer's profile. */
export interface CustomerSignUp {
  role: 'customer'
  phone: string
  password: string
  name: string
  zoneId: string
}

/** Signup for a worker: the account fields plus the worker's profile. The
 * optional fields are left to the backend's defaults when omitted. */
export interface WorkerSignUp {
  role: 'worker'
  phone: string
  password: string
  name: string
  zoneId: string
  serviceRadiusKm: number
  categoryId: string
  yearsExperience: number
  price: number
  bio?: string | null
  skills?: string[]
  availability?: WorkerAvailability
}

export type SignUpInput = CustomerSignUp | WorkerSignUp
