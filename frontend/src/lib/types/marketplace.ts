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

/** A customer as the frontend keeps it. The backend also returns the phone
 * number; it is intentionally not mapped, so it never sits in UI state. */
export interface MarketplaceCustomer {
  id: string
  name: string
  zoneId: string
  createdAt: string
}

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

export interface NewCustomer {
  name: string
  phone: string
  zoneId: string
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
