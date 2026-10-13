import {
  acceptServiceRequest,
  completeServiceRequest,
  declineServiceRequest,
  getAcceptedJobCustomer,
  getWorkerInbox,
  getWorkerJobHistory,
  getWorkerProfile,
} from '../lib/api'
import type { AcceptAnswer, AcceptedJobCustomer, MarketplaceServiceRequest, SignedInAccount, WorkerInbox, WorkerJobHistory, WorkerProfile } from '../lib/types'
import type { SessionState } from './session'

/**
 * The worker inbox's backend calls, bound to the signed-in worker. The
 * business API still takes a worker ID (in the URL or the body); here it
 * is ALWAYS the session's own worker profile ID — there is no parameter
 * through which a typed, stored or picked ID could reach a call, and a
 * customer session gets no actions at all.
 *
 * This binds the browser to the signed-in worker; the backend enforces it
 * too. Another worker's ID in the URL is not found, a body worker ID other
 * than the session's is refused (403 `worker_mismatch`), and a request not
 * assigned to this worker is not found — so the inbox never reads a single
 * request (that endpoint is the customer's), it only reloads itself.
 */

export type WorkerAccount = Extract<SignedInAccount, { role: 'worker' }>

/** The calls the inbox makes (lib/api in the app, fakes in tests). */
export interface WorkerInboxApi {
  getInbox(workerId: string, signal: AbortSignal): Promise<WorkerInbox>
  accept(requestId: string, workerId: string, answer: AcceptAnswer, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  decline(requestId: string, workerId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  complete(requestId: string, workerId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  /** The worker's own full profile: the source of the contact phone shown before consent. */
  getProfile(workerId: string, signal: AbortSignal): Promise<WorkerProfile>
  getCustomer(workerId: string, requestId: string, signal: AbortSignal): Promise<AcceptedJobCustomer>
  getJobs(workerId: string, signal: AbortSignal): Promise<WorkerJobHistory>
}

export const WORKER_INBOX_API: WorkerInboxApi = {
  getInbox: getWorkerInbox,
  accept: acceptServiceRequest,
  decline: declineServiceRequest,
  complete: completeServiceRequest,
  getProfile: getWorkerProfile,
  getCustomer: getAcceptedJobCustomer,
  getJobs: getWorkerJobHistory,
}

/** The actions that need no answer beyond "yes": accepting needs the
 * worker's contact-sharing answer too, so it is its own call. */
export type WorkerAction = 'decline' | 'complete'

export interface WorkerActions {
  /** The signed-in worker's own profile ID. */
  readonly workerId: string
  loadInbox(signal: AbortSignal): Promise<WorkerInbox>
  /** Accept with the worker's explicit answer to sharing their contact phone. */
  accept(requestId: string, answer: AcceptAnswer, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  act(action: WorkerAction, requestId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  /** The profile contact phone a consent would share, read fresh from the worker's own profile. */
  loadContactPhone(signal: AbortSignal): Promise<string>
  loadCustomer(requestId: string, signal: AbortSignal): Promise<AcceptedJobCustomer>
  loadJobHistory(signal: AbortSignal): Promise<WorkerJobHistory>
}

/** The inbox calls for `account`, which must be a worker. */
export function bindWorkerActions(account: SignedInAccount, api: WorkerInboxApi = WORKER_INBOX_API): WorkerActions {
  if (account.role !== 'worker') throw new Error('Only a signed-in worker has a worker inbox.')
  const workerId = account.profile.id
  return {
    workerId,
    loadInbox: (signal) => api.getInbox(workerId, signal),
    accept: (requestId, answer, signal) => api.accept(requestId, workerId, answer, signal),
    act: (action, requestId, signal) => api[action](requestId, workerId, signal),
    loadContactPhone: async (signal) => (await api.getProfile(workerId, signal)).phone,
    loadCustomer: (requestId, signal) => api.getCustomer(workerId, requestId, signal),
    loadJobHistory: (signal) => api.getJobs(workerId, signal),
  }
}

/** The inbox calls for the current session: only a signed-in worker has any. */
export function workerActionsFor(state: SessionState, api: WorkerInboxApi = WORKER_INBOX_API): WorkerActions | null {
  return state.status === 'authenticated' && state.account.role === 'worker' ? bindWorkerActions(state.account, api) : null
}
