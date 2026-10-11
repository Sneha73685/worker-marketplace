import {
  acceptServiceRequest,
  completeServiceRequest,
  declineServiceRequest,
  getServiceRequest,
  getWorkerInbox,
} from '../lib/api'
import type { MarketplaceServiceRequest, SignedInAccount, WorkerInbox } from '../lib/types'
import type { SessionState } from './session'

/**
 * The worker inbox's backend calls, bound to the signed-in worker. The
 * business API still takes a worker ID (in the URL or the body); here it
 * is ALWAYS the session's own worker profile ID — there is no parameter
 * through which a typed, stored or picked ID could reach a call, and a
 * customer session gets no actions at all.
 *
 * This binds the browser to the signed-in worker. It is not authorization:
 * the backend does not yet check that the caller is that worker.
 */

export type WorkerAccount = Extract<SignedInAccount, { role: 'worker' }>

/** The calls the inbox makes (lib/api in the app, fakes in tests). */
export interface WorkerInboxApi {
  getInbox(workerId: string, signal: AbortSignal): Promise<WorkerInbox>
  accept(requestId: string, workerId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  decline(requestId: string, workerId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  complete(requestId: string, workerId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  getRequest(requestId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
}

export const WORKER_INBOX_API: WorkerInboxApi = {
  getInbox: getWorkerInbox,
  accept: acceptServiceRequest,
  decline: declineServiceRequest,
  complete: completeServiceRequest,
  getRequest: getServiceRequest,
}

export type WorkerAction = 'accept' | 'decline' | 'complete'

export interface WorkerActions {
  /** The signed-in worker's own profile ID. */
  readonly workerId: string
  loadInbox(signal: AbortSignal): Promise<WorkerInbox>
  act(action: WorkerAction, requestId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  getRequest(requestId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
}

/** The inbox calls for `account`, which must be a worker. */
export function bindWorkerActions(account: SignedInAccount, api: WorkerInboxApi = WORKER_INBOX_API): WorkerActions {
  if (account.role !== 'worker') throw new Error('Only a signed-in worker has a worker inbox.')
  const workerId = account.profile.id
  return {
    workerId,
    loadInbox: (signal) => api.getInbox(workerId, signal),
    act: (action, requestId, signal) => api[action](requestId, workerId, signal),
    getRequest: (requestId, signal) => api.getRequest(requestId, signal),
  }
}

/** The inbox calls for the current session: only a signed-in worker has any. */
export function workerActionsFor(state: SessionState, api: WorkerInboxApi = WORKER_INBOX_API): WorkerActions | null {
  return state.status === 'authenticated' && state.account.role === 'worker' ? bindWorkerActions(state.account, api) : null
}
