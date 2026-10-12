import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { MarketplaceRecommendations, MarketplaceServiceRequest, NewServiceRequest, SignedInAccount } from '../lib/types'
import { customerSessionLost, isSessionLost, SESSION_LOST_ERRORS, sessionLost } from './access'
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
import type { SubmissionApi } from './pendingSubmission'
import { classifyLookupFailure, resolvePendingSubmission } from './pendingSubmission'
import { generateOnce, loadStoredSet, searchAgain } from './recommendationActions'
import type { RecommendationApi } from './recommendationActions'
import { PENDING_SUBMISSION_KEY } from './requestRecovery'
import type { RecoveryStorage } from './requestRecovery'
import { SessionController } from './session'
import marketplaceSource from './MarketplaceView.tsx?raw'

/**
 * A lost session — access.ts SESSION_LOST_ERRORS: signed out or expired,
 * or another account signed in in this browser — on the customer
 * Marketplace page. It re-checks the session and nothing else: no call is
 * retried, nothing is sent again, and no record (a pending submission and
 * its key, a saved request) is changed or discarded.
 */

const ACCOUNT = 'aaaaaaaa-0000-4000-8000-00000000000a'
const CUSTOMER = 'c0000000-0000-4000-8000-00000000000a'
const KEY = '3f1c2b9a-7d4e-4a1b-9c3d-2e5f6a7b8c9d'
const REQUEST_ID = '0a0a0a0a-0000-4000-8000-0000000000aa'

const ASHA: SignedInAccount = {
  role: 'customer',
  account: { id: ACCOUNT, role: 'customer', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
  profile: { id: CUSTOMER, name: 'Asha', zoneId: 'jayanagar' },
}
const OWNER = recoveryOwner(ASHA)
const PAYLOAD = { description: 'Kitchen tap is leaking', zoneId: 'koramangala', categoryId: 'plumbing', budget: 500, urgency: 'soon' as const }

const expired = () => new MarketplaceApiError('sign in to continue', 401, 'not_authenticated')
const wrongRole = () => new MarketplaceApiError('this needs a customer account', 403, 'wrong_role')
const mismatch = () => new MarketplaceApiError('customer_id must be the signed-in customer’s own id', 403, 'customer_mismatch')
const forbidden = () => new MarketplaceApiError('not yours', 403, 'forbidden')
const serverError = () => new MarketplaceApiError('an unexpected server error occurred', 500, 'internal_error')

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

/** A submission API that fails every lookup / create with the given errors, recording calls. */
function failingSubmissionApi({ lookup, create }: { lookup?: () => Error; create?: () => Error }) {
  return {
    lookup: vi.fn(async (_key: string, _signal: AbortSignal): Promise<MarketplaceServiceRequest> => {
      throw (lookup ?? serverError)()
    }),
    create: vi.fn(async (_input: NewServiceRequest, _key: string, _signal: AbortSignal): Promise<MarketplaceServiceRequest> => {
      throw (create ?? serverError)()
    }),
  } satisfies SubmissionApi
}

const signal = () => new AbortController().signal

// ---------------------------------------------------------------------------
// Recognizing a lost session
// ---------------------------------------------------------------------------

describe('isSessionLost / customerSessionLost', () => {
  it('isSessionLost is exactly SESSION_LOST_ERRORS, with no side effect', () => {
    for (const { status, code } of SESSION_LOST_ERRORS) expect(isSessionLost(new MarketplaceApiError('x', status, code))).toBe(true)
    for (const error of [forbidden(), serverError(), new MarketplaceApiError('x', 404, 'service_request_not_found'), new Error('not_authenticated'), null]) {
      expect(isSessionLost(error)).toBe(false)
    }
  })

  it('sessionLost still verifies exactly when isSessionLost says so', () => {
    const session = { verify: vi.fn(() => true) }
    expect(sessionLost(expired(), session)).toBe(true)
    expect(sessionLost(forbidden(), session)).toBe(false)
    expect(session.verify).toHaveBeenCalledTimes(1)
  })

  it.each([
    ['401 not_authenticated', expired()],
    ['403 wrong_role', wrongRole()],
    ['403 customer_mismatch', mismatch()],
    ['404 customer_not_found', new MarketplaceApiError('x', 404, 'customer_not_found')],
  ])('on the customer page, %s verifies the session', (_label, error) => {
    const session = { verify: vi.fn(() => true) }
    expect(customerSessionLost(error, session)).toBe(true)
    expect(session.verify).toHaveBeenCalledTimes(1)
  })

  it('on the customer page, 404 worker_not_found is about the chosen worker, never the session', () => {
    const session = { verify: vi.fn(() => true) }
    expect(customerSessionLost(new MarketplaceApiError('no worker', 404, 'worker_not_found'), session)).toBe(false)
    expect(session.verify).not.toHaveBeenCalled()
  })

  it('however many calls report it, the real controller checks /auth/me once (no loop)', async () => {
    const getCurrentAccount = vi.fn(async (): Promise<SignedInAccount | null> => ASHA)
    const controller = new SessionController({ getCurrentAccount, signIn: vi.fn(), signUp: vi.fn(), signOut: vi.fn() })
    controller.attachConsumer()
    await new Promise((resolve) => setTimeout(resolve, 0))
    getCurrentAccount.mockImplementationOnce(() => new Promise(() => {}))
    for (const error of [expired(), wrongRole(), mismatch()]) expect(customerSessionLost(error, controller)).toBe(true)
    expect(getCurrentAccount).toHaveBeenCalledTimes(2)
  })
})

// ---------------------------------------------------------------------------
// The pending submission: kept, same key, same payload, never re-sent
// ---------------------------------------------------------------------------

describe('a pending submission when the session is lost', () => {
  it('a lost-session lookup is a failed lookup, never an ownership denial (nor is any other 403)', () => {
    expect(classifyLookupFailure(wrongRole())).toBe('failed')
    expect(classifyLookupFailure(expired())).toBe('failed')
    expect(classifyLookupFailure(forbidden())).toBe('failed')
  })

  it.each([
    ['403 wrong_role', wrongRole],
    ['401 not_authenticated', expired],
  ])('a lookup answered %s stays pending and is not followed by a POST', async (_label, error) => {
    const api = failingSubmissionApi({ lookup: error })
    const resolution = await resolvePendingSubmission({ idempotencyKey: KEY, customerId: CUSTOMER, request: PAYLOAD }, api, signal(), { lookupFirst: true })
    expect(resolution).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
    expect(isSessionLost((resolution as { error: unknown }).error)).toBe(true)
    expect(api.lookup).toHaveBeenCalledTimes(1)
    expect(api.create).not.toHaveBeenCalled()
  })

  it.each([
    ['403 customer_mismatch (another customer signed in)', mismatch],
    ['401 not_authenticated', expired],
    ['403 wrong_role', wrongRole],
  ])('a first POST refused with %s stays pending: sent once, no lookup', async (_label, error) => {
    const api = failingSubmissionApi({ create: error })
    const resolution = await resolvePendingSubmission({ idempotencyKey: KEY, customerId: CUSTOMER, request: PAYLOAD }, api, signal(), { lookupFirst: false })
    expect(resolution).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
    expect(api.create).toHaveBeenCalledTimes(1)
    expect(api.lookup).not.toHaveBeenCalled()
  })

  it('this account’s record, key and payload are left exactly as stored', async () => {
    const { storage, items, log } = stubStorage()
    const begun = startSubmission(OWNER, PAYLOAD, storage, KEY)
    if (!begun.ok) throw new Error('not started')
    const before = items.get(scopedPendingKey(ACCOUNT))
    log.length = 0
    const settled = await settleOwnedPending(OWNER, begun.pending, failingSubmissionApi({ lookup: wrongRole }), signal(), { lookupFirst: true }, storage)
    expect(settled?.pending).toEqual(begun.pending)
    expect(log).toEqual([])
    expect(items.get(scopedPendingKey(ACCOUNT))).toBe(before)
    expect(readAccountRecovery(OWNER, storage).pending).toMatchObject({ kind: 'record', submission: { idempotencyKey: KEY, request: PAYLOAD } })
  })

  it('an adopted legacy submission is not detached on a lost session (it was before, as "not owned")', async () => {
    const legacy = JSON.stringify({ version: 1, idempotencyKey: KEY, customerId: CUSTOMER, request: PAYLOAD })
    const { storage, items, log } = stubStorage({ [PENDING_SUBMISSION_KEY]: legacy })
    const pending = readAccountRecovery(OWNER, storage).pending
    expect(pending).toMatchObject({ kind: 'record', source: 'legacy' })
    const settled = await settleOwnedPending(OWNER, pending!, failingSubmissionApi({ lookup: wrongRole }), signal(), { lookupFirst: true }, storage)
    // Only the scoping copy made before any request (existing behavior); nothing removed.
    expect(log).toEqual([`set ${scopedPendingKey(ACCOUNT)}`])
    expect(settled?.pending).not.toBeNull()
    expect(items.get(PENDING_SUBMISSION_KEY)).toBe(legacy)
    expect(readAccountRecovery(OWNER, storage).pending).toMatchObject({ kind: 'record', source: 'legacy', submission: { idempotencyKey: KEY } })
  })

  it('genuine ownership evidence — another customer’s request found by key — still detaches it, as before', async () => {
    const legacy = JSON.stringify({ version: 1, idempotencyKey: KEY, customerId: CUSTOMER, request: PAYLOAD })
    const { storage, items } = stubStorage({ [PENDING_SUBMISSION_KEY]: legacy })
    const pending = readAccountRecovery(OWNER, storage).pending!
    const foreign = { lookup: vi.fn(async () => serviceRequest({ customerId: 'ffffffff-ffff-4fff-8fff-ffffffffffff' })), create: vi.fn() }
    const settled = await settleOwnedPending(OWNER, pending, foreign, signal(), { lookupFirst: true }, storage)
    expect(foreign.create).not.toHaveBeenCalled()
    expect(settled).toMatchObject({ resolution: { kind: 'unresolved', reason: 'not-owned' }, pending: null })
    expect(items.has(scopedPendingKey(ACCOUNT))).toBe(false)
    expect(items.get(PENDING_SUBMISSION_KEY)).toBe(legacy)
  })

  it('an aborted settle (the page went away) changes nothing, session lost or not', async () => {
    const { storage, log } = stubStorage()
    const begun = startSubmission(OWNER, PAYLOAD, storage, KEY)
    if (!begun.ok) throw new Error('not started')
    log.length = 0
    const controller = new AbortController()
    const api = {
      lookup: vi.fn(async () => {
        controller.abort()
        throw expired()
      }),
      create: vi.fn(),
    }
    expect(await settleOwnedPending(OWNER, begun.pending, api, controller.signal, { lookupFirst: true }, storage)).toBeNull()
    expect(api.create).not.toHaveBeenCalled()
    expect(log).toEqual([])
  })
})

// ---------------------------------------------------------------------------
// The saved request: kept, never released
// ---------------------------------------------------------------------------

describe('restoring the saved request when the session is lost', () => {
  function saved() {
    const tab = stubStorage()
    expect(saveCurrentRequest(OWNER, REQUEST_ID, tab.storage)).toBe(true)
    tab.log.length = 0
    return tab
  }

  it.each([
    ['401 not_authenticated', expired],
    ['403 wrong_role', wrongRole],
  ])('%s: "failed", and the saved request stays saved (403 wrong_role used to release it)', async (_label, error) => {
    const { storage, log } = saved()
    const getRequest = vi.fn(async (): Promise<MarketplaceServiceRequest> => {
      throw error()
    })
    const outcome = await restoreOwnedRequest(OWNER, { serviceRequestId: REQUEST_ID, source: 'scoped' }, { getRequest, confirmOwner: async () => true }, signal(), storage)
    expect(outcome).toMatchObject({ kind: 'failed' })
    expect(getRequest).toHaveBeenCalledTimes(1)
    expect(log).toEqual([])
    expect(readAccountRecovery(OWNER, storage).current).toEqual({ serviceRequestId: REQUEST_ID, source: 'scoped' })
  })

  it.each([
    ['a missing (or foreign) request: 404 service_request_not_found', () => new MarketplaceApiError('x', 404, 'service_request_not_found')],
  ])('%s is still "lost" and released, as before', async (_label, error) => {
    const { storage, log } = saved()
    const getRequest = vi.fn(async (): Promise<MarketplaceServiceRequest> => {
      throw error()
    })
    expect(await restoreOwnedRequest(OWNER, { serviceRequestId: REQUEST_ID, source: 'scoped' }, { getRequest, confirmOwner: async () => true }, signal(), storage)).toEqual({ kind: 'lost' })
    expect(log).toEqual([`remove ${scopedRequestKey(ACCOUNT)}`])
  })

  it('a server error is still "failed" and kept, as before', async () => {
    const { storage, log } = saved()
    const getRequest = vi.fn(async (): Promise<MarketplaceServiceRequest> => {
      throw serverError()
    })
    expect(await restoreOwnedRequest(OWNER, { serviceRequestId: REQUEST_ID, source: 'scoped' }, { getRequest, confirmOwner: async () => true }, signal(), storage)).toMatchObject({ kind: 'failed' })
    expect(log).toEqual([])
  })
})

// ---------------------------------------------------------------------------
// Recommendations: a refused POST is reported, never followed by a read
// ---------------------------------------------------------------------------

function recs(setId: string): MarketplaceRecommendations {
  return {
    request: serviceRequest(),
    recommendationSet: { id: setId, modelVersion: 'stub', generatedAt: '2026-10-10T10:00:00+00:00', candidateCount: 0 },
    workers: [],
  }
}

function recommendationApi(generate: () => Promise<MarketplaceRecommendations>, getLatest: () => Promise<MarketplaceRecommendations>) {
  return { generate: vi.fn(generate), getLatest: vi.fn(getLatest) } satisfies RecommendationApi
}

describe('recommendations when the session is lost', () => {
  it('generateOnce: a POST refused for a lost session is rethrown with no fallback read', async () => {
    const api = recommendationApi(
      async () => {
        throw expired()
      },
      async () => recs('x'),
    )
    await expect(generateOnce(api, REQUEST_ID, signal())).rejects.toMatchObject({ status: 401, code: 'not_authenticated' })
    expect(api.generate).toHaveBeenCalledTimes(1)
    expect(api.getLatest).not.toHaveBeenCalled()
  })

  it('generateOnce: any other failure still reads the latest stored set first, as before', async () => {
    const api = recommendationApi(
      async () => {
        throw serverError()
      },
      async () => recs('stored'),
    )
    expect((await generateOnce(api, REQUEST_ID, signal())).recommendationSet.id).toBe('stored')
    expect(api.getLatest).toHaveBeenCalledTimes(1)
  })

  it('Refresh: a lost-session read is reported, never followed by generating a set', async () => {
    const api = recommendationApi(
      async () => recs('new'),
      async () => {
        throw wrongRole()
      },
    )
    await expect(loadStoredSet(api, REQUEST_ID, true, signal())).rejects.toMatchObject({ code: 'wrong_role' })
    expect(api.generate).not.toHaveBeenCalled()
  })

  it('Search again: the failure carries its error, so the page can recognize a lost session', async () => {
    const api = recommendationApi(
      async () => {
        throw expired()
      },
      async () => recs('x'),
    )
    const outcome = await searchAgain(api, recs('empty'), signal())
    expect(outcome).toMatchObject({ kind: 'failed', code: 'not_authenticated', uncertain: false })
    expect(isSessionLost(outcome.kind === 'failed' ? outcome.error : null)).toBe(true)
    expect(api.generate).toHaveBeenCalledTimes(1)
    expect(api.getLatest).not.toHaveBeenCalled()
  })

  it('Search again: any other failure keeps its outcome exactly as before (no error attached)', async () => {
    const api = recommendationApi(
      async () => {
        throw serverError()
      },
      async () => recs('x'),
    )
    const outcome = await searchAgain(api, recs('empty'), signal())
    expect(outcome).toEqual({ kind: 'failed', uncertain: false, code: 'internal_error', message: expect.any(String) })
  })
})

// ---------------------------------------------------------------------------
// MarketplaceView (source-level: the tests run without a DOM)
// ---------------------------------------------------------------------------

describe('MarketplaceView on a lost session', () => {
  /** The body of `async function name(...)` up to the next top-level function in the component. */
  function body(name: string): string {
    const start = marketplaceSource.indexOf(`async function ${name}(`)
    expect(start).toBeGreaterThan(-1)
    const next = marketplaceSource.slice(start + 1).search(/\n {2}(async )?function \w+\(/)
    return marketplaceSource.slice(start, next === -1 ? undefined : start + 1 + next)
  }

  it('recognizes it only through customerSessionLost and the shared session (no second mechanism)', () => {
    expect(marketplaceSource).toContain('const auth = useMarketplaceSession()')
    expect(marketplaceSource).toContain('return customerSessionLost(error, auth)')
    expect(marketplaceSource).not.toMatch(/auth\.(verify|retry|signOut|signIn)/)
    expect(marketplaceSource.match(/customerSessionLost\(/g)).toHaveLength(1)
  })

  it('checks every failure path, after its abort check, so an unmounted page shows nothing', () => {
    expect(body('handleRequestWorker')).toMatch(/if \(signal\.aborted\) return\s*if \(lostSession\(error\)\)/)
    expect(body('handleCancel')).toMatch(/if \(signal\.aborted\) return[\s\S]*?if \(lostSession\(error\)\)/)
    expect(body('refresh')).toMatch(/if \(signal\.aborted\) return\s*const message = lostSession\(error\) \? SESSION_LOST_MESSAGE/)
    expect(body('loadWorkers')).toMatch(/if \(signal\.aborted\) return 'aborted'\s*setRecs\(\{ status: 'error', message: workersErrorMessage\(error\) \}\)/)
    expect(body('handleSearchAgain')).toContain('lostSession(outcome.error)')
    expect(body('restoreSaved')).toContain('lostSession(outcome.error) ? SESSION_LOST_MESSAGE')
    expect(marketplaceSource.match(/setFormError\(unresolvedFeedback\(resolution\)\)/g)).toHaveLength(3)
    expect(marketplaceSource).not.toContain('setFormError(unresolvedMessage(resolution))')
  })

  it('stops after a lost session: no retry, no follow-up read, no other action', () => {
    expect(body('handleRequestWorker')).toMatch(/if \(lostSession\(error\)\) \{\s*setRequestError\(\{ workerId, message: SESSION_LOST_MESSAGE \}\)\s*return\s*\}/)
    expect(body('handleCancel')).toMatch(/if \(lostSession\(error\)\) \{\s*setCancelError\(`Your request was not cancelled\. \$\{SESSION_LOST_MESSAGE\}`\)\s*return\s*\}\s*const conflict =/)
  })

  it('a pending submission is only ever reported as kept, never released or re-sent', () => {
    expect(marketplaceSource).toMatch(/resolution\.reason === 'ambiguous' && lostSession\(resolution\.error\)\) return \{ message: PENDING_SESSION_LOST_MESSAGE/)
    for (const forbidden of ['releasePending', 'releaseCurrentRequest', 'removeItem', 'sessionStorage.']) expect(marketplaceSource).not.toContain(forbidden)
  })

  it('keeps the recovery order: a pending submission is resolved before the saved request is restored', () => {
    const recover = body('recover')
    expect(recover.indexOf('settlePending(signal)')).toBeGreaterThan(-1)
    expect(recover.indexOf('settlePending(signal)')).toBeLessThan(recover.indexOf('restoreSaved(signal)'))
    // Still unconfirmed (a lost session included): the saved request is not restored over it.
    expect(recover).toMatch(/if \(pendingRef\.current \|\| !pendingRecovery\.current\) \{\s*setRecovery\(\{ status: 'none' \}\)\s*return/)
  })

  it('keeps a worker’s missing profile as its own message (not a lost session)', () => {
    expect(marketplaceSource).toContain("case 'worker_not_found':\n      return 'This worker’s profile is no longer on the marketplace. Choose another worker.'")
  })
})
