import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { MarketplaceServiceRequest, NewServiceRequest, SignedInAccount } from '../lib/types'
import {
  readAccountRecovery,
  recoveryOwner,
  restoreOwnedRequest,
  saveCurrentRequest,
  scopedPendingKey,
  scopedRequestKey,
  settleOwnedPending,
  startSubmission,
} from './accountRecovery'
import type { RestoreApi } from './accountRecovery'
import type { SubmissionApi } from './pendingSubmission'
import { PENDING_SUBMISSION_KEY, RECOVERY_KEY } from './requestRecovery'
import type { RecoveryStorage } from './requestRecovery'

/**
 * Recovery records are released or detached only on an answer the backend
 * contract makes conclusive (marketplace/routes.py, and the backend's
 * tests/test_marketplace_customer_authorization.py):
 *
 * - a saved request: only the restore GET's own 404
 *   `service_request_not_found` (a missing request and another customer's
 *   get exactly this), or a returned request of another customer;
 * - a pending submission: only a request of another customer found under
 *   its key. The backend answers another customer's key like an empty one
 *   (404 `idempotency_key_not_found`) and never with a 403.
 *
 * No 403 these endpoints can return — wrong_role, loopback_only, and for
 * POSTs customer_mismatch and cross_origin_request — says anything about
 * the record, so none releases or detaches it; neither does a lost
 * session, a 5xx, a proxy's 404 or a network failure.
 */

const ACCOUNT = 'aaaaaaaa-0000-4000-8000-00000000000a'
const CUSTOMER = 'c0000000-0000-4000-8000-00000000000a'
const OTHER_CUSTOMER = 'ffffffff-ffff-4fff-8fff-ffffffffffff'
const KEY = '3f1c2b9a-7d4e-4a1b-9c3d-2e5f6a7b8c9d'
const REQUEST_ID = '0a0a0a0a-0000-4000-8000-0000000000aa'

const ASHA: SignedInAccount = {
  role: 'customer',
  account: { id: ACCOUNT, role: 'customer', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
  profile: { id: CUSTOMER, name: 'Asha', zoneId: 'jayanagar' },
}
const OWNER = recoveryOwner(ASHA)
const PAYLOAD = { description: 'Kitchen tap is leaking', zoneId: 'koramangala', categoryId: 'plumbing', budget: 500, urgency: 'soon' as const }

const api403 = (code: string | null) => () => new MarketplaceApiError('refused', 403, code)

/** Inconclusive answers: each must leave every record exactly as it was. */
const INCONCLUSIVE: Array<[string, () => unknown]> = [
  ['403 loopback_only', api403('loopback_only')],
  ['403 cross_origin_request', api403('cross_origin_request')],
  ['403 wrong_role (lost session)', api403('wrong_role')],
  ['403 customer_mismatch (lost session)', api403('customer_mismatch')],
  ['a 403 with an unknown code', api403('forbidden')],
  ['a 403 with no code', api403(null)],
  ['401 not_authenticated (lost session)', () => new MarketplaceApiError('sign in to continue', 401, 'not_authenticated')],
  ['a 404 from a proxy or missing route', () => new MarketplaceApiError('x', 404, 'not_found')],
  ['a 404 with no code', () => new MarketplaceApiError('x', 404, null)],
  ['a 500', () => new MarketplaceApiError('an unexpected server error occurred', 500, 'internal_error')],
  ['a 502 from the proxy', () => new MarketplaceApiError('The marketplace returned an error (502).', 502, null)],
  ['an unreachable backend', () => new MarketplaceApiError('We couldn’t reach the marketplace.', null, null)],
  ['a non-API error', () => new TypeError('Failed to fetch')],
]

function serviceRequest(overrides: Partial<MarketplaceServiceRequest> = {}): MarketplaceServiceRequest {
  return {
    id: REQUEST_ID, customerId: CUSTOMER, description: PAYLOAD.description, categoryId: PAYLOAD.categoryId, zoneId: PAYLOAD.zoneId,
    budget: PAYLOAD.budget, urgency: PAYLOAD.urgency, status: 'OPEN', requestedWorkerId: null, createdAt: '2026-10-09T10:00:00+00:00',
    requestedAt: null, acceptedAt: null, completedAt: null, cancelledAt: null, ...overrides,
  }
}

/** A Map-backed Storage stub logging every write and removal. */
function stubStorage(initial: Record<string, string> = {}) {
  const items = new Map(Object.entries(initial))
  const log: string[] = []
  const storage: RecoveryStorage = {
    getItem: (key) => items.get(key) ?? null,
    setItem: (key, value) => {
      log.push(`set ${key}`)
      items.set(key, value)
    },
    removeItem: (key) => {
      log.push(`remove ${key}`)
      items.delete(key)
    },
  }
  return { storage, items, log }
}

const signal = () => new AbortController().signal

function rejecting(error: () => unknown) {
  return async (): Promise<MarketplaceServiceRequest> => {
    throw error()
  }
}

/** A tab holding this account's saved request; the log starts empty. */
function savedTab() {
  const tab = stubStorage()
  expect(saveCurrentRequest(OWNER, REQUEST_ID, tab.storage)).toBe(true)
  tab.log.length = 0
  return tab
}

/** A tab holding this account's own pending submission; the log starts empty. */
function pendingTab() {
  const tab = stubStorage()
  const begun = startSubmission(OWNER, PAYLOAD, tab.storage, KEY)
  if (!begun.ok) throw new Error('not started')
  tab.log.length = 0
  return { ...tab, pending: begun.pending, raw: tab.items.get(scopedPendingKey(ACCOUNT)) }
}

const legacyPendingRaw = JSON.stringify({ version: 1, idempotencyKey: KEY, customerId: CUSTOMER, request: PAYLOAD })

// ---------------------------------------------------------------------------
// The saved request
// ---------------------------------------------------------------------------

describe('restoring the saved request', () => {
  it.each(INCONCLUSIVE)('%s: "failed", the record kept untouched, one GET only', async (_label, error) => {
    const { storage, log } = savedTab()
    const getRequest = vi.fn(rejecting(error))
    const confirmOwner = vi.fn(async () => true)
    const outcome = await restoreOwnedRequest(OWNER, { serviceRequestId: REQUEST_ID, source: 'scoped' }, { getRequest, confirmOwner }, signal(), storage)
    expect(outcome).toMatchObject({ kind: 'failed' })
    expect(getRequest).toHaveBeenCalledTimes(1)
    expect(confirmOwner).not.toHaveBeenCalled() // nothing to release, so nothing to confirm
    expect(log).toEqual([])
    expect(readAccountRecovery(OWNER, storage).current).toEqual({ serviceRequestId: REQUEST_ID, source: 'scoped' })
  })

  it.each(INCONCLUSIVE)('%s: an adopted legacy saved request keeps both copies', async (_label, error) => {
    const legacy = JSON.stringify({ version: 1, customerId: CUSTOMER, serviceRequestId: REQUEST_ID })
    const { storage, items, log } = stubStorage({ [RECOVERY_KEY]: legacy })
    const saved = readAccountRecovery(OWNER, storage).current!
    expect(saved.source).toBe('legacy')
    expect(await restoreOwnedRequest(OWNER, saved, { getRequest: rejecting(error), confirmOwner: async () => true }, signal(), storage)).toMatchObject({ kind: 'failed' })
    expect(log.filter((entry) => entry.startsWith('remove'))).toEqual([])
    expect(items.get(RECOVERY_KEY)).toBe(legacy)
  })

  it('404 service_request_not_found — the contract’s "no such request for you" — releases it, as before', async () => {
    const { storage, log } = savedTab()
    const outcome = await restoreOwnedRequest(
      OWNER, { serviceRequestId: REQUEST_ID, source: 'scoped' },
      { getRequest: rejecting(() => new MarketplaceApiError('no service request', 404, 'service_request_not_found')), confirmOwner: async () => true }, signal(), storage,
    )
    expect(outcome).toEqual({ kind: 'lost' })
    expect(log).toEqual([`remove ${scopedRequestKey(ACCOUNT)}`])
  })

  it('a returned request of another customer releases it, as before', async () => {
    const { storage, log } = savedTab()
    const outcome = await restoreOwnedRequest(
      OWNER, { serviceRequestId: REQUEST_ID, source: 'scoped' }, { getRequest: async () => serviceRequest({ customerId: OTHER_CUSTOMER }), confirmOwner: async () => true }, signal(), storage,
    )
    expect(outcome).toEqual({ kind: 'lost' })
    expect(log).toEqual([`remove ${scopedRequestKey(ACCOUNT)}`])
  })

  it('an aborted restore changes nothing, whatever the answer', async () => {
    const { storage, log } = savedTab()
    const controller = new AbortController()
    const getRequest: RestoreApi['getRequest'] = async () => {
      controller.abort()
      throw new MarketplaceApiError('no service request', 404, 'service_request_not_found')
    }
    expect(await restoreOwnedRequest(OWNER, { serviceRequestId: REQUEST_ID, source: 'scoped' }, { getRequest, confirmOwner: async () => true }, controller.signal, storage)).toBeNull()
    expect(log).toEqual([])
  })
})

// ---------------------------------------------------------------------------
// The pending submission
// ---------------------------------------------------------------------------

function submissionApi(lookup: () => Promise<MarketplaceServiceRequest>, create: () => Promise<MarketplaceServiceRequest> = rejecting(() => new Error('unexpected POST'))) {
  return {
    lookup: vi.fn((_key: string, _signal: AbortSignal) => lookup()),
    create: vi.fn((_input: NewServiceRequest, _key: string, _signal: AbortSignal) => create()),
  } satisfies SubmissionApi
}

describe('settling a pending submission', () => {
  it.each(INCONCLUSIVE)('a lookup answered %s: kept with its key and payload, no POST, nothing written', async (_label, error) => {
    const { storage, items, log, pending, raw } = pendingTab()
    const api = submissionApi(rejecting(error))
    const settled = await settleOwnedPending(OWNER, pending, api, signal(), { lookupFirst: true }, storage)
    expect(settled).toMatchObject({ resolution: { kind: 'unresolved', reason: 'ambiguous' }, pending })
    expect(api.lookup).toHaveBeenCalledTimes(1)
    expect(api.create).not.toHaveBeenCalled()
    expect(log).toEqual([])
    expect(items.get(scopedPendingKey(ACCOUNT))).toBe(raw)
  })

  it.each(INCONCLUSIVE)('a lookup answered %s never detaches an adopted legacy submission', async (_label, error) => {
    const { storage, items, log } = stubStorage({ [PENDING_SUBMISSION_KEY]: legacyPendingRaw })
    const pending = readAccountRecovery(OWNER, storage).pending!
    expect(pending).toMatchObject({ source: 'legacy', persisted: false })
    const api = submissionApi(rejecting(error))
    const settled = await settleOwnedPending(OWNER, pending, api, signal(), { lookupFirst: true }, storage)
    expect(settled?.pending).toMatchObject({ kind: 'record', source: 'legacy', submission: { idempotencyKey: KEY, request: PAYLOAD } })
    expect(api.create).not.toHaveBeenCalled()
    // Only the scoping copy made before any request (existing behavior); nothing removed.
    expect(log).toEqual([`set ${scopedPendingKey(ACCOUNT)}`])
    expect(items.get(PENDING_SUBMISSION_KEY)).toBe(legacyPendingRaw)
    expect(readAccountRecovery(OWNER, storage).pending).toMatchObject({ source: 'legacy', submission: { idempotencyKey: KEY } })
  })

  it.each([
    ['403 cross_origin_request', api403('cross_origin_request')],
    ['403 loopback_only', api403('loopback_only')],
    ['403 customer_mismatch', api403('customer_mismatch')],
  ])('a first POST refused with %s stays pending: one POST, no lookup, record kept', async (_label, error) => {
    const { storage, items, log, pending, raw } = pendingTab()
    const api = submissionApi(rejecting(() => new Error('unexpected lookup')), rejecting(error))
    const settled = await settleOwnedPending(OWNER, pending, api, signal(), { lookupFirst: false }, storage)
    expect(settled).toMatchObject({ resolution: { kind: 'unresolved', reason: 'ambiguous' }, pending })
    expect(api.create).toHaveBeenCalledTimes(1)
    expect(api.lookup).not.toHaveBeenCalled()
    expect(log).toEqual([])
    expect(items.get(scopedPendingKey(ACCOUNT))).toBe(raw)
  })

  it('only the contract’s 404 idempotency_key_not_found leads to the same-key POST, as before', async () => {
    const { storage, pending } = pendingTab()
    const api = submissionApi(rejecting(() => new MarketplaceApiError('none', 404, 'idempotency_key_not_found')), async () => serviceRequest())
    const settled = await settleOwnedPending(OWNER, pending, api, signal(), { lookupFirst: true }, storage)
    expect(settled?.resolution).toMatchObject({ kind: 'adopted', via: 'retried' })
    expect(api.create).toHaveBeenCalledWith({ customerId: CUSTOMER, ...PAYLOAD }, KEY, expect.any(AbortSignal))
  })

  it('genuine ownership evidence — another customer’s request found under the key — is still a denial, as before', async () => {
    const { storage, items } = stubStorage({ [PENDING_SUBMISSION_KEY]: legacyPendingRaw })
    const pending = readAccountRecovery(OWNER, storage).pending!
    const api = submissionApi(async () => serviceRequest({ customerId: OTHER_CUSTOMER }))
    const settled = await settleOwnedPending(OWNER, pending, api, signal(), { lookupFirst: true }, storage)
    expect(settled).toMatchObject({ resolution: { kind: 'unresolved', reason: 'not-owned' }, pending: null })
    expect(api.create).not.toHaveBeenCalled()
    expect(items.has(scopedPendingKey(ACCOUNT))).toBe(false) // the copy is detached
    expect(items.get(PENDING_SUBMISSION_KEY)).toBe(legacyPendingRaw) // the legacy record is untouched
  })

  it('an aborted settle changes nothing, whatever the answer', async () => {
    const { storage, log, pending } = pendingTab()
    const controller = new AbortController()
    const api = submissionApi(async () => {
      controller.abort()
      return serviceRequest({ customerId: OTHER_CUSTOMER })
    })
    expect(await settleOwnedPending(OWNER, pending, api, controller.signal, { lookupFirst: true }, storage)).toBeNull()
    expect(api.create).not.toHaveBeenCalled()
    expect(log).toEqual([])
  })
})

// ---------------------------------------------------------------------------
// Ordering: an unresolved submission is never overtaken by the saved request
// ---------------------------------------------------------------------------

describe('recovery order', () => {
  /** As MarketplaceView.recover(): settle what is pending first; restore the
   * saved request only once nothing is pending. */
  async function pageLoad(storage: RecoveryStorage, api: SubmissionApi & RestoreApi) {
    const stored = readAccountRecovery(OWNER, storage)
    let pending = stored.pending
    if (pending) {
      const settled = await settleOwnedPending(OWNER, pending, api, signal(), { lookupFirst: true }, storage)
      if (settled) pending = settled.pending
      if (settled?.resolution.kind === 'adopted') return { pending, restored: null }
    }
    if (pending || !stored.current) return { pending, restored: null }
    return { pending, restored: await restoreOwnedRequest(OWNER, stored.current, api, signal(), storage) }
  }

  it.each(INCONCLUSIVE)('a lookup answered %s keeps both records, and the saved request is not restored over the pending one', async (_label, error) => {
    const { storage, items, log, raw } = pendingTab()
    expect(saveCurrentRequest(OWNER, REQUEST_ID, storage)).toBe(true)
    const savedRaw = items.get(scopedRequestKey(ACCOUNT))
    log.length = 0
    const getRequest = vi.fn(async () => serviceRequest())
    const api = { ...submissionApi(rejecting(error)), getRequest, confirmOwner: async () => true }
    const load = await pageLoad(storage, api)
    expect(load.pending).not.toBeNull()
    expect(getRequest).not.toHaveBeenCalled()
    expect(api.create).not.toHaveBeenCalled()
    expect(log).toEqual([])
    expect(items.get(scopedPendingKey(ACCOUNT))).toBe(raw)
    expect(items.get(scopedRequestKey(ACCOUNT))).toBe(savedRaw)
  })
})
