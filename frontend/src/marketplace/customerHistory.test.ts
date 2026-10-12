import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { CustomerServiceRequests, MarketplaceServiceRequest, ServiceRequestStatus, SignedInAccount } from '../lib/types'
import { readAccountRecovery, recoveryOwner, restoreOwnedRequest, saveCurrentRequest, scopedPendingKey, scopedRequestKey, startSubmission } from './accountRecovery'
import {
  bindCustomerHistory,
  historyFailureMessage,
  loadHistory,
  OPEN_BLOCK_MESSAGE,
  openBlock,
  openFromHistory,
  requestTimeline,
  STATUS_DETAIL,
} from './customerHistory'
import type { CustomerHistory, CustomerHistoryApi } from './customerHistory'
import { STATUS_LABEL } from './labels'
import { PENDING_SUBMISSION_KEY, RECOVERY_KEY } from './requestRecovery'
import type { RecoveryStorage } from './requestRecovery'
import historySource from './CustomerRequestsView.tsx?raw'
import marketplaceSource from './MarketplaceView.tsx?raw'
import routerSource from '../app/router.tsx?raw'
import stagesSource from '../app/stages.ts?raw'

const CUSTOMER_A = '0aaaaaaa-0000-4000-8000-00000000000a'
const CUSTOMER_B = '0bbbbbbb-0000-4000-8000-00000000000b'

function customer(accountId: string, customerId: string, name: string): SignedInAccount {
  return {
    role: 'customer',
    account: { id: accountId, role: 'customer', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
    profile: { id: customerId, name, zoneId: 'jayanagar' },
  }
}

const ASHA = customer('acc-asha', CUSTOMER_A, 'Asha')
const BINA = customer('acc-bina', CUSTOMER_B, 'Bina')
const WORKER: SignedInAccount = {
  role: 'worker',
  account: { id: 'acc-worker', role: 'worker', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
  profile: { id: 'wrk-1', name: 'Ravi', zoneId: 'jayanagar', categoryId: 'plumbing', availability: 'available', verificationStatus: 'unverified' },
}

let nextId = 1
function request(status: ServiceRequestStatus, overrides: Partial<MarketplaceServiceRequest> = {}): MarketplaceServiceRequest {
  const n = String(nextId++).padStart(12, '0')
  const at = (minute: number) => `2026-10-10T10:${String(minute).padStart(2, '0')}:00+00:00`
  const sent = status !== 'OPEN'
  return {
    id: `0f0e0d0c-0b0a-4908-8706-${n}`,
    customerId: CUSTOMER_A,
    description: `Job ${n}`,
    categoryId: 'electrical',
    zoneId: 'koramangala',
    budget: 500,
    urgency: null,
    status,
    requestedWorkerId: sent ? 'wrk-1' : null,
    createdAt: at(0),
    requestedAt: sent ? at(5) : null,
    acceptedAt: status === 'ACCEPTED' || status === 'COMPLETED' ? at(10) : null,
    completedAt: status === 'COMPLETED' ? at(20) : null,
    cancelledAt: status === 'CANCELLED' ? at(30) : null,
    ...overrides,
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

const PAYLOAD = { description: 'Fix the fan', zoneId: 'jayanagar', categoryId: null, budget: null, urgency: null }

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

/** A history whose loads the test settles; aborting rejects, like fetch. */
function controlledHistory() {
  const calls: Array<{ answer: ReturnType<typeof deferred<CustomerServiceRequests>>; signal: AbortSignal }> = []
  const history: CustomerHistory = {
    customerId: CUSTOMER_A,
    load: (signal) => {
      const answer = deferred<CustomerServiceRequests>()
      signal.addEventListener('abort', () => answer.reject(new DOMException('aborted', 'AbortError')))
      calls.push({ answer, signal })
      return answer.promise
    },
  }
  return { history, calls }
}

const list = (...serviceRequests: MarketplaceServiceRequest[]): CustomerServiceRequests => ({
  customerId: CUSTOMER_A,
  count: serviceRequests.length,
  serviceRequests,
})

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

describe('bindCustomerHistory', () => {
  it('always asks for the signed-in customer’s own list', async () => {
    const api = { list: vi.fn(async () => list()) } satisfies CustomerHistoryApi
    const history = bindCustomerHistory(ASHA, api)
    expect(history.customerId).toBe(CUSTOMER_A)
    const signal = new AbortController().signal
    await history.load(signal)
    expect(api.list).toHaveBeenCalledWith(CUSTOMER_A, signal)
  })

  it('a different account gets its own binding, never the previous one’s ID', async () => {
    const api = { list: vi.fn(async () => list()) } satisfies CustomerHistoryApi
    await bindCustomerHistory(ASHA, api).load(new AbortController().signal)
    await bindCustomerHistory(BINA, api).load(new AbortController().signal)
    expect(api.list.mock.calls.map((c) => (c as unknown[])[0])).toEqual([CUSTOMER_A, CUSTOMER_B])
  })

  it('a worker has no request history', () => {
    expect(() => bindCustomerHistory(WORKER)).toThrow('Only a signed-in customer')
  })
})

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

describe('loadHistory', () => {
  const session = () => ({ verify: vi.fn(() => true) })

  it('keeps the backend’s order (newest first) exactly as returned', async () => {
    const newest = request('OPEN', { createdAt: '2026-10-12T09:00:00+00:00' })
    const middle = request('CANCELLED', { createdAt: '2026-10-11T09:00:00+00:00' })
    const oldest = request('COMPLETED', { createdAt: '2026-10-10T09:00:00+00:00' })
    const { history, calls } = controlledHistory()
    const loading = loadHistory(history, session(), new AbortController().signal)
    calls[0].answer.resolve(list(newest, middle, oldest))
    expect(await loading).toEqual({ kind: 'ready', requests: [newest, middle, oldest] })
  })

  it('an empty history is ready, not an error', async () => {
    const { history, calls } = controlledHistory()
    const loading = loadHistory(history, session(), new AbortController().signal)
    calls[0].answer.resolve(list())
    expect(await loading).toEqual({ kind: 'ready', requests: [] })
  })

  it.each([
    [401, 'not_authenticated'],
    [403, 'wrong_role'],
    [404, 'customer_not_found'],
  ])('a lost session (%i %s) re-checks the session once and shows nothing of the list', async (status, code) => {
    const s = session()
    const { history, calls } = controlledHistory()
    const loading = loadHistory(history, s, new AbortController().signal)
    calls[0].answer.reject(new MarketplaceApiError('sign in to continue', status, code))
    expect(await loading).toEqual({ kind: 'session-lost' })
    expect(s.verify).toHaveBeenCalledTimes(1)
    expect(calls).toHaveLength(1) // never retried
  })

  it('any other failure is reported in fixed words, without verifying or retrying', async () => {
    const s = session()
    const { history, calls } = controlledHistory()
    const loading = loadHistory(history, s, new AbortController().signal)
    calls[0].answer.reject(new MarketplaceApiError('database is locked <script>', 500, 'internal_error'))
    const outcome = await loading
    expect(outcome).toEqual({ kind: 'failed', message: 'The marketplace couldn’t load your requests right now (error 500). Please try again.' })
    expect(s.verify).not.toHaveBeenCalled()
    expect(calls).toHaveLength(1)
  })

  it('an answer for a load that was aborted is never applied', async () => {
    const s = session()
    const { history, calls } = controlledHistory()
    const controller = new AbortController()
    const loading = loadHistory(history, s, controller.signal)
    controller.abort()
    expect(calls[0].signal.aborted).toBe(true) // the request itself was aborted, not just ignored
    expect(await loading).toBeNull()
    expect(s.verify).not.toHaveBeenCalled()
  })

  it('an answer arriving after its load was aborted is ignored even when it succeeded', async () => {
    const controller = new AbortController()
    const history: CustomerHistory = { customerId: CUSTOMER_A, load: async () => list(request('OPEN')) }
    const loading = loadHistory(history, session(), controller.signal)
    controller.abort() // the page went away while the answer was being read
    expect(await loading).toBeNull()
  })

  it('a newer load supersedes an older one: only the newer answer is applied', async () => {
    const { history, calls } = controlledHistory()
    const older = new AbortController()
    const first = loadHistory(history, session(), older.signal)
    older.abort() // what the page does before starting a new load
    const second = loadHistory(history, session(), new AbortController().signal)
    calls[1].answer.resolve(list(request('OPEN')))
    expect(await first).toBeNull()
    expect(await second).toMatchObject({ kind: 'ready' })
  })
})

describe('historyFailureMessage', () => {
  it('never echoes the server’s message, and tells an unreachable backend apart', () => {
    const echoed = 'zone_id "<b>x</b>" is not a zone'
    for (const error of [new MarketplaceApiError(echoed, 400, 'invalid_field'), new MarketplaceApiError(echoed, 502, null), new Error(echoed)]) {
      expect(historyFailureMessage(error)).not.toContain(echoed)
    }
    expect(historyFailureMessage(new MarketplaceApiError('x', null, null))).toContain('Check your connection')
    expect(historyFailureMessage(new MarketplaceApiError('x', 503, null))).toContain('error 503')
  })
})

// ---------------------------------------------------------------------------
// What a request shows
// ---------------------------------------------------------------------------

describe('requestTimeline', () => {
  const labels = (r: MarketplaceServiceRequest) => requestTimeline(r).map((t) => t.label)

  it('shows only the times the record holds, in lifecycle order', () => {
    expect(labels(request('OPEN'))).toEqual(['Created'])
    expect(labels(request('REQUESTED'))).toEqual(['Created', 'Sent to a worker'])
    expect(labels(request('ACCEPTED'))).toEqual(['Created', 'Sent to a worker', 'Accepted'])
    expect(labels(request('COMPLETED'))).toEqual(['Created', 'Sent to a worker', 'Accepted', 'Completed'])
  })

  it('a cancelled request keeps the times it had before', () => {
    const fromOpen = request('CANCELLED', { requestedWorkerId: null, requestedAt: null })
    const fromAccepted = request('CANCELLED', { acceptedAt: '2026-10-10T10:10:00+00:00' })
    expect(labels(fromOpen)).toEqual(['Created', 'Cancelled'])
    expect(labels(fromAccepted)).toEqual(['Created', 'Sent to a worker', 'Accepted', 'Cancelled'])
    expect(requestTimeline(fromAccepted).at(-1)).toEqual({ label: 'Cancelled', at: '2026-10-10T10:30:00+00:00' })
  })

  it('a declined request is plain OPEN: the backend cleared its "sent" time, and nothing is invented', () => {
    const declined = request('OPEN') // what REQUESTED → OPEN leaves behind
    expect(declined.requestedAt).toBeNull()
    expect(requestTimeline(declined)).toEqual([{ label: 'Created', at: declined.createdAt }])
    expect(STATUS_LABEL[declined.status]).toBe('Open')
  })
})

describe('status wording', () => {
  it('covers every backend status and names no worker', () => {
    expect(Object.keys(STATUS_DETAIL).sort()).toEqual(Object.keys(STATUS_LABEL).sort())
    for (const text of Object.values(STATUS_DETAIL)) expect(text).not.toMatch(/Ravi|\{|name/i)
  })

  it('has no "declined" status of its own', () => {
    expect(Object.keys(STATUS_DETAIL)).not.toContain('DECLINED')
    expect(Object.values(STATUS_DETAIL).join(' ')).not.toMatch(/declin/i)
  })
})

// ---------------------------------------------------------------------------
// Opening a request on the Marketplace page
// ---------------------------------------------------------------------------

describe('openFromHistory', () => {
  const owner = recoveryOwner(ASHA)
  const mine = request('ACCEPTED')

  it('saves the request as this account’s current request — exactly what the Marketplace page restores', async () => {
    const { storage, log } = stubStorage()
    expect(openFromHistory(owner, mine.id, [mine], storage)).toBe('opened')
    expect(log).toEqual([`set ${scopedRequestKey('acc-asha')}`])
    const recovery = readAccountRecovery(owner, storage)
    expect(recovery.current).toEqual({ serviceRequestId: mine.id, source: 'scoped' })
    expect(openBlock(recovery)).toBeNull()

    // The page's own restore: a GET, accepted only for this customer.
    const getRequest = vi.fn(async () => mine)
    const restored = await restoreOwnedRequest(owner, recovery.current!, { getRequest, confirmOwner: async () => true }, new AbortController().signal, storage)
    expect(restored).toEqual({ kind: 'restored', request: mine })
    expect(getRequest).toHaveBeenCalledWith(mine.id, expect.any(AbortSignal))
  })

  it('replaces this account’s previously saved request, and only that slot', () => {
    const older = request('OPEN')
    const { storage, items } = stubStorage({ [scopedRequestKey('acc-bina')]: 'bina’s record' })
    expect(saveCurrentRequest(owner, older.id, storage)).toBe(true)
    expect(openFromHistory(owner, mine.id, [mine, older], storage)).toBe('opened')
    expect(readAccountRecovery(owner, storage).current?.serviceRequestId).toBe(mine.id)
    expect(items.get(scopedRequestKey('acc-bina'))).toBe('bina’s record')
  })

  it('never saves a request that isn’t in this customer’s loaded list', () => {
    const { storage, log } = stubStorage()
    const someoneElses = request('OPEN', { customerId: CUSTOMER_B })
    expect(openFromHistory(owner, request('OPEN').id, [mine], storage)).toBe('not-listed')
    expect(openFromHistory(owner, someoneElses.id, [mine, someoneElses], storage)).toBe('not-listed')
    expect(log).toEqual([])
  })

  it('waits for this account’s unconfirmed submission, and leaves it exactly as it was', () => {
    const { storage, items, log } = stubStorage()
    const begun = startSubmission(owner, PAYLOAD, storage, '1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed')
    expect(begun.ok).toBe(true)
    const before = items.get(scopedPendingKey('acc-asha'))
    log.length = 0
    expect(openFromHistory(owner, mine.id, [mine], storage)).toBe('pending-first')
    expect(log).toEqual([])
    expect(items.get(scopedPendingKey('acc-asha'))).toBe(before)
  })

  it('waits when this account’s pending slot can’t be read, without overwriting it', () => {
    const { storage, log } = stubStorage({ [scopedPendingKey('acc-asha')]: '{not json' })
    expect(openFromHistory(owner, mine.id, [mine], storage)).toBe('pending-first')
    expect(log).toEqual([])
  })

  it('waits for a legacy submission this customer would adopt', () => {
    const legacy = JSON.stringify({ version: 1, idempotencyKey: '1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed', customerId: CUSTOMER_A, request: PAYLOAD })
    const { storage, log } = stubStorage({ [PENDING_SUBMISSION_KEY]: legacy })
    expect(openFromHistory(owner, mine.id, [mine], storage)).toBe('pending-first')
    expect(log).toEqual([])
  })

  it('ignores another account’s pending submission: it is never this page’s to wait for or change', () => {
    const { storage, items } = stubStorage()
    startSubmission(recoveryOwner(BINA), PAYLOAD, storage, '1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed')
    const binas = items.get(scopedPendingKey('acc-bina'))
    expect(openFromHistory(owner, mine.id, [mine], storage)).toBe('opened')
    expect(items.get(scopedPendingKey('acc-bina'))).toBe(binas)
  })

  it('fails closed when storage is missing or unreadable', () => {
    expect(openFromHistory(owner, mine.id, [mine], null)).toBe('storage-unavailable')
    const unreadable: RecoveryStorage = {
      getItem: () => {
        throw new Error('SecurityError')
      },
      setItem: vi.fn(),
      removeItem: vi.fn(),
    }
    expect(openFromHistory(owner, mine.id, [mine], unreadable)).toBe('storage-unavailable')
    expect(unreadable.setItem).not.toHaveBeenCalled()
  })

  it('reports a write that fails, having changed nothing', () => {
    const { storage } = stubStorage()
    const refusing: RecoveryStorage = {
      ...storage,
      setItem: () => {
        throw new Error('QuotaExceededError')
      },
    }
    expect(openFromHistory(owner, mine.id, [mine], refusing)).toBe('not-saved')
  })

  it('never replaces a record in its slot that isn’t this account’s', () => {
    const foreign = JSON.stringify({ version: 2, ownerAccountId: 'acc-mallory', customerId: CUSTOMER_B, serviceRequestId: mine.id })
    const { storage, log } = stubStorage({ [scopedRequestKey('acc-asha')]: foreign })
    expect(readAccountRecovery(owner, storage).unlinked).toBe(true) // the fixture is recognized as not this account's
    expect(openFromHistory(owner, mine.id, [mine], storage)).toBe('not-saved')
    expect(log).toEqual([])
  })

  it('leaves a legacy saved request untouched (it is never removed here)', () => {
    const legacy = JSON.stringify({ version: 1, customerId: CUSTOMER_A, serviceRequestId: request('OPEN').id })
    const { storage, items, log } = stubStorage({ [RECOVERY_KEY]: legacy })
    expect(readAccountRecovery(owner, storage).current?.source).toBe('legacy') // the fixture is recognized
    expect(openFromHistory(owner, mine.id, [mine], storage)).toBe('opened')
    expect(items.get(RECOVERY_KEY)).toBe(legacy)
    expect(log).toEqual([`set ${scopedRequestKey('acc-asha')}`])
  })

  it('every outcome but "opened" has fixed wording', () => {
    for (const outcome of ['pending-first', 'storage-unavailable', 'not-saved', 'not-listed'] as const) {
      expect(OPEN_BLOCK_MESSAGE[outcome]).toMatch(/\.$/)
    }
  })
})

// ---------------------------------------------------------------------------
// The page, its route and its link (source-level: the tests run without a DOM)
// ---------------------------------------------------------------------------

describe('Your requests page wiring', () => {
  it('is a customer-only route at /marketplace/requests, keyed by account', () => {
    expect(stagesSource).toContain("path: '/marketplace/requests'")
    expect(routerSource).toMatch(
      /path=\{CUSTOMER_REQUESTS\.path\.slice\(1\)\}\s*element=\{\s*<RequireRole role="customer" title="Your requests">\s*\{\(account\) => <CustomerRequestsView key=\{account\.account\.id\} account=\{account\} \/>\}/,
    )
  })

  it('is linked from the Marketplace page, and links back to it', () => {
    expect(marketplaceSource).toMatch(/<Link to=\{CUSTOMER_REQUESTS\.path\}[^>]*>\s*Your requests/)
    expect(historySource).toMatch(/<Link to=\{MARKETPLACE\.path\}/)
  })

  it('opens a request only through openFromHistory, then goes to the Marketplace page', () => {
    expect(historySource).toContain('openFromHistory(owner, request.id, state.requests)')
    expect(historySource).toMatch(/if \(outcome === 'opened'\) \{\s*navigate\(MARKETPLACE\.path\)/)
  })

  it('never acts on a request or writes recovery records itself', () => {
    for (const forbidden of ['cancelServiceRequest', 'requestWorker', 'generateRecommendations', 'saveCurrentRequest', 'releaseCurrentRequest', 'releasePending', 'removeItem', 'setItem', 'sessionStorage']) {
      expect(historySource).not.toContain(forbidden)
    }
  })

  it('takes its identity from the session only, never from the URL', () => {
    for (const forbidden of ['useParams', 'useSearchParams', 'useLocation', 'location.']) expect(historySource).not.toContain(forbidden)
    expect(historySource).toContain('bindCustomerHistory(account)')
    expect(historySource).toContain('recoveryOwner(account)')
  })

  it('aborts its load on unmount and before every newer load', () => {
    expect(historySource).toContain('useEffect(() => () => controllerRef.current?.abort(), [])')
    expect(historySource).toMatch(/async function load\(keepList: boolean\) \{\s*controllerRef\.current\?\.abort\(\)/)
    expect(historySource).toMatch(/const outcome = await loadHistory\(history, session, controller\.signal\)\s*if \(!outcome\) return/)
  })

  it('a lost session clears the list instead of keeping one account’s data on screen', () => {
    expect(historySource).toMatch(/case 'session-lost':\s*setState\(\{ status: 'session-lost' \}\)/)
  })

  it('shows the shared status labels and no worker name', () => {
    expect(historySource).toContain('STATUS_LABEL[request.status]')
    expect(historySource).not.toMatch(/requestedWorkerId|worker\.name|getLatestRecommendations/)
  })
})
