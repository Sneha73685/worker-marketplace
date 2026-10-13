/**
 * The ONLY import path from stages/ui into data (see README.md here).
 * Every loader returns a Resource<T> (live or fixture) so stages render
 * one loading / ready / error path. Raw fixture getters stay internal to
 * their modules and fixtures.ts.
 */

// envelope + transport
export type { Resource, ResourceMeta, ResourceStatus, DataSourceKind, Loader } from './resource'
export { DEMO_API_BASE } from './resource'

// live — demo/app.py
export { loadHealth, loadLiveWorld, loadLiveWorkers, loadLiveTasks } from './live'
export { loadLiveRankingTask, loadFixtureRankingTaskList, loadFixtureRankingTask, B1_WEIGHTS } from './ranking'
export { loadLiveExposureTask, liveExposureTask, liveBehaviorTask, LIVE_EXPOSURE_MODEL_OPTIONS } from './liveExposure'
export type { LiveExposureModelId } from './liveExposure'
export { loadLiveEvaluation, LIVE_EVALUATION_MODEL_OPTIONS } from './liveEvaluation'
export { loadLiveInference } from './liveInference'

// real marketplace — marketplace/routes.py, same-origin via the Vite proxy
export {
  createServiceRequest,
  getServiceRequestByIdempotencyKey,
  IDEMPOTENCY_KEY_NOT_FOUND,
  getServiceRequest,
  generateRecommendations,
  getLatestRecommendations,
  requestWorker,
  cancelServiceRequest,
  getWorkerInbox,
  listCustomerServiceRequests,
  getWorkerProfile,
  updateWorkerProfile,
  listDemoWorkers,
  acceptServiceRequest,
  declineServiceRequest,
  completeServiceRequest,
  CONTACT_SHARE_REQUIRED,
  CONTACT_SHARE_UNAVAILABLE,
  CONTACT_PHONE_CHANGED,
  CUSTOMER_DETAILS_UNAVAILABLE,
  getServiceRequestAssignment,
  getAcceptedJobCustomer,
  getWorkerJobHistory,
  getServiceRequestRating,
  submitServiceRequestRating,
  REQUEST_NOT_COMPLETED,
  RATING_ALREADY_SUBMITTED,
  signUp,
  signIn,
  signOut,
  getCurrentAccount,
  NOT_AUTHENTICATED,
  MarketplaceApiError,
} from './marketplace'

// fixture stages
export {
  loadExposureTask,
  loadPooledExposure,
  loadBehaviorTask,
  loadPooledBehavior,
  loadPolicyEvaluation,
  loadInference,
  loadExperimentLab,
  loadZoneReference,
  loadTaxonomy,
  loadModelLineage,
  loadResearchRecord,
} from './fixtures'
export type { InferenceBundle, ResearchRecordEntry } from './fixtures'

// pure derivations over already-loaded fixture records (no new computation)
export { computeExposureDiagnostics, exposureState, EXPOSURE_STATE_LABEL } from './exposure'
export { computeFunnelDiagnostics, computeRatingDistribution } from './behavior'
export { REWARD_KIND_LABEL } from './policyEvaluation'
export { SIGNIFICANCE_LOGGING_POLICY_ID, SIGNIFICANCE_REWARD_KIND } from './significance'

// static facts
export { EXPERIMENT_SCOPE_NOTES } from '../mock-data/experimentLab'
export { PRIMARY_MODEL, M10_HISTORY_FEATURES, RANKING_MODEL_OPTIONS } from '../mock-data/models'

import { RANKING_MODEL_OPTIONS } from '../mock-data/models'
/** The B0/B1 options every fixture-stage model control renders. */
export function getRankingModelOptions() {
  return RANKING_MODEL_OPTIONS
}
