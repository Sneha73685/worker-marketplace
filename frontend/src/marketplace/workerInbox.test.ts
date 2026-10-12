import { describe, expect, it, vi } from 'vitest'
import type { MarketplaceServiceRequest, SignedInAccount, WorkerInbox } from '../lib/types'
import type { SessionState } from './session'
import { bindWorkerActions, workerActionsFor } from './workerInbox'
import type { WorkerInboxApi } from './workerInbox'
import inboxSource from './WorkerInboxView.tsx?raw'

const WORKER: SignedInAccount = {
  role: 'worker',
  account: { id: 'acc-worker', role: 'worker', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
  profile: { id: 'wrk-ravi', name: 'Ravi', zoneId: 'jayanagar', categoryId: 'plumbing', availability: 'available', verificationStatus: 'unverified' },
}
const CUSTOMER: SignedInAccount = {
  role: 'customer',
  account: { id: 'acc-customer', role: 'customer', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
  profile: { id: 'cus-asha', name: 'Asha', zoneId: 'jayanagar' },
}

function fakeApi() {
  const inbox: WorkerInbox = { workerId: 'wrk-ravi', count: 0, serviceRequests: [] }
  const request = {} as MarketplaceServiceRequest
  const api = {
    getInbox: vi.fn(async () => inbox),
    accept: vi.fn(async () => request),
    decline: vi.fn(async () => request),
    complete: vi.fn(async () => request),
  } satisfies WorkerInboxApi
  return api
}

const signal = new AbortController().signal

describe('worker inbox identity', () => {
  it('every call carries the signed-in worker’s own profile ID', async () => {
    const api = fakeApi()
    const actions = bindWorkerActions(WORKER, api)
    expect(actions.workerId).toBe('wrk-ravi')
    await actions.loadInbox(signal)
    await actions.act('accept', 'req-1', signal)
    await actions.act('decline', 'req-2', signal)
    await actions.act('complete', 'req-3', signal)
    expect(api.getInbox).toHaveBeenCalledWith('wrk-ravi', signal)
    expect(api.accept).toHaveBeenCalledWith('req-1', 'wrk-ravi', signal)
    expect(api.decline).toHaveBeenCalledWith('req-2', 'wrk-ravi', signal)
    expect(api.complete).toHaveBeenCalledWith('req-3', 'wrk-ravi', signal)
  })

  it('takes no worker ID from anywhere else: not storage, not a form', async () => {
    const api = fakeApi()
    const storage = new Map([['worker-id', 'wrk-someone-else']])
    const actions = bindWorkerActions(WORKER, api)
    // There is no way to pass a worker ID: the calls take only a request ID.
    await actions.act('accept', storage.get('worker-id')!, signal)
    expect(api.accept).toHaveBeenCalledWith('wrk-someone-else', 'wrk-ravi', signal) // the "ID" became a request ID, never the worker
    // And the inbox page no longer has a worker-ID field or the demo picker.
    expect(inboxSource).not.toMatch(/Worker ID|idInput|DemoWorkerPicker|listDemoWorkers|getWorkerInbox\(/)
  })

  it('never reads a single request: that endpoint is the customer’s', () => {
    const actions = bindWorkerActions(WORKER, fakeApi())
    expect(Object.keys(actions).sort()).toEqual(['act', 'loadInbox', 'workerId'])
    expect(inboxSource).not.toMatch(/getRequest|getServiceRequest/)
  })

  it('a customer session gets no worker actions', async () => {
    const api = fakeApi()
    expect(() => bindWorkerActions(CUSTOMER, api)).toThrow()
    const states: SessionState[] = [
      { status: 'authenticated', account: CUSTOMER },
      { status: 'anonymous' },
      { status: 'loading' },
      { status: 'unavailable', message: 'x' },
    ]
    for (const state of states) expect(workerActionsFor(state, api)).toBeNull()
    expect(workerActionsFor({ status: 'authenticated', account: WORKER }, api)?.workerId).toBe('wrk-ravi')
    for (const call of Object.values(api)) expect(call).not.toHaveBeenCalled()
  })
})
