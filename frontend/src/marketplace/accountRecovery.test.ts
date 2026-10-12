import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { MarketplaceServiceRequest, NewServiceRequest, SignedInAccount } from '../lib/types'
import {
  readAccountRecovery,
  recoveryOwner,
  restoreOwnedRequest,
  savePending,
  scopedPendingKey,
  scopedRequestKey,
  settleOwnedPending,
  startSubmission,
} from './accountRecovery'
import type { RecoveryOwner, RestoreApi } from './accountRecovery'
import { submitAction } from './pendingSubmission'
import type { PendingState, SubmissionApi } from './pendingSubmission'
import { PENDING_SUBMISSION_KEY, RECOVERY_KEY } from './requestRecovery'
import type { PendingRequestPayload, RecoveryStorage } from './requestRecovery'
import { SessionController } from './session'
import type { SessionApi } from './session'

// Two customers sharing one browser tab.
const ACCOUNT_A = 'aaaaaaaa-0000-4000-8000-00000000000a'
const CUSTOMER_A = 'c0000000-0000-4000-8000-00000000000a'
const ACCOUNT_B = 'bbbbbbbb-0000-4000-8000-00000000000b'
const CUSTOMER_B = 'c0000000-0000-4000-8000-00000000000b'
const KEY_A = '3f1c2b9a-7d4e-4a1b-9c3d-2e5f6a7b8c9d'
const KEY_B = '7e6d5c4b-3a29-4180-9f7e-6d5c4b3a2918'
const REQUEST_A = '0a0a0a0a-0000-4000-8000-0000000000aa'
const REQUEST_B = '0b0b0b0b-0000-4000-8000-0000000000bb'
const OTHER_CUSTOMER = 'ffffffff-ffff-4fff-8fff-ffffffffffff'

function customer(accountId: string, customerId: string, name: string): SignedInAccount {
  return {
    role: 'customer',
    account: { id: accountId, role: 'customer', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
    profile: { id: customerId, name, zoneId: 'koramangala' },
  }
}
const ASHA = customer(ACCOUNT_A, CUSTOMER_A, 'Asha')
const BINA = customer(ACCOUNT_B, CUSTOMER_B, 'Bina')
const OWNER_A: RecoveryOwner = recoveryOwner(ASHA)
const OWNER_B: RecoveryOwner = recoveryOwner(BINA)

const PAYLOAD_A: PendingRequestPayload = { description: 'Asha’s kitchen tap is leaking', zoneId: 'koramangala', categoryId: 'plumbing', budget: 500, urgency: 'soon' }
const PAYLOAD_B: PendingRequestPayload = { description: 'Bina needs a ceiling fan fixed', zoneId: 'jayanagar', categoryId: 'electrical', budget: null, urgency: null }

function serviceRequest(id: string, customerId: string, payload: PendingRequestPayload): MarketplaceServiceRequest {
  return {
    id,
    customerId,
    ...payload,
    status: 'OPEN',
    requestedWorkerId: null,
    createdAt: '2026-10-11T10:00:00+00:00',
    requestedAt: null,
    acceptedAt: null,
    completedAt: null,
    cancelledAt: null,
  }
}
const REQ_A = serviceRequest(REQUEST_A, CUSTOMER_A, PAYLOAD_A)
const REQ_B = serviceRequest(REQUEST_B, CUSTOMER_B, PAYLOAD_B)

const notFound = () => new MarketplaceApiError('no request under this key', 404, 'idempotency_key_not_found')
const requestNotFound = () => new MarketplaceApiError('no service request', 404, 'service_request_not_found')
const offline = () => new MarketplaceApiError('We couldn’t reach the marketplace.', null, null)
const forbidden = () => new MarketplaceApiError('not yours', 403, 'forbidden')

const signal = () => new AbortController().signal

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

type Call = { name: 'lookup' | 'create' | 'getRequest'; args: unknown[] }

/** Every backend call the customer page's recovery can make, recorded;
 * answers come from `answer`. */
function recordingApi(answer: (call: Call) => MarketplaceServiceRequest | Error) {
  const calls: Call[] = []
  const run = (call: Call) => {
    calls.push(call)
    const result = answer(call)
    return result instanceof Error ? Promise.reject(result) : Promise.resolve(result)
  }
  const api: SubmissionApi & RestoreApi = {
    lookup: vi.fn((key: string, _signal: AbortSignal) => run({ name: 'lookup', args: [key] })),
    create: vi.fn((input: NewServiceRequest, key: string, _signal: AbortSignal) => run({ name: 'create', args: [input, key] })),
    getRequest: vi.fn((id: string, _signal: AbortSignal) => run({ name: 'getRequest', args: [id] })),
    // The page's own account is still the one signed in (recoverySafety.test.ts covers the rest).
    confirmOwner: vi.fn(async (_signal: AbortSignal) => true),
  }
  return { api, calls }
}

/** True if any recorded call mentions any of `values` (in any argument). */
function mentions(calls: Call[], values: string[]): boolean {
  return calls.some((call) => values.some((value) => JSON.stringify(call.args).includes(value)))
}

/** One page load of the customer Marketplace, as MarketplaceView's
 * recover() does it: read this account's records, settle what is pending,
 * restore the saved request. Returns the request the page would show. */
async function pageLoad(owner: RecoveryOwner, storage: RecoveryStorage, api: SubmissionApi & RestoreApi) {
  const stored = readAccountRecovery(owner, storage)
  let shown: MarketplaceServiceRequest | null = null
  // As recover(): fail closed when this account's records can't be read.
  if (stored.storageUnavailable) return { stored, shown, pending: stored.pending }
  let pending: PendingState | null = stored.pending
  if (pending) {
    const settled = await settleOwnedPending(owner, pending, api, signal(), { lookupFirst: true }, storage)
    if (settled) pending = settled.pending
    if (settled?.resolution.kind === 'adopted') shown = settled.resolution.request
  }
  if (!shown && !pending && stored.current) {
    const restored = await restoreOwnedRequest(owner, stored.current, api, signal(), storage)
    if (restored?.kind === 'restored') shown = restored.request
  }
  return { stored, shown, pending }
}

/** startSubmission that must succeed (storage working). */
function begun(owner: RecoveryOwner, payload: PendingRequestPayload, storage: RecoveryStorage, key: string): PendingState {
  const result = startSubmission(owner, payload, storage, key)
  if (!result.ok) throw new Error(`submission not started: ${result.reason}`)
  return result.pending
}

/** The session API both customers sign in through (only sign-in/out matter here). */
function sessionApi(): SessionApi & { next: SignedInAccount } {
  const fake = {
    next: ASHA as SignedInAccount,
    getCurrentAccount: vi.fn(async () => null),
    signIn: vi.fn(async () => fake.next),
    signUp: vi.fn(async () => fake.next),
    signOut: vi.fn(async () => undefined),
  }
  return fake
}

/** The recovery owner for whoever the session says is signed in. */
function ownerOf(controller: SessionController): RecoveryOwner {
  const state = controller.getModel().state
  if (state.status !== 'authenticated') throw new Error(`nobody is signed in (${state.status})`)
  return recoveryOwner(state.account)
}

// ---------------------------------------------------------------------------

describe('recoveryOwner', () => {
  it('takes both IDs from the session, and only for a customer', () => {
    expect(recoveryOwner(ASHA)).toEqual({ accountId: ACCOUNT_A, customerId: CUSTOMER_A })
    const worker: SignedInAccount = {
      role: 'worker',
      account: { id: ACCOUNT_B, role: 'worker', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
      profile: { id: CUSTOMER_B, name: 'W', zoneId: 'x', categoryId: 'plumbing', availability: 'available', verificationStatus: 'unverified' },
    }
    expect(() => recoveryOwner(worker)).toThrow()
  })
})

describe('account-scoped records', () => {
  it('a new submission is stored for its owner before any request is sent', async () => {
    const { storage, items } = stubStorage()
    const { api } = recordingApi(() => REQ_A)
    let storedBeforePost: string | undefined
    vi.mocked(api.create).mockImplementation(async () => {
      storedBeforePost = items.get(scopedPendingKey(ACCOUNT_A))
      return REQ_A
    })
    const started = begun(OWNER_A, PAYLOAD_A, storage, KEY_A)
    expect(started).toEqual({ kind: 'record', submission: { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, source: 'scoped', persisted: true })
    await settleOwnedPending(OWNER_A, started, api, signal(), { lookupFirst: false }, storage)
    expect(JSON.parse(storedBeforePost!)).toEqual({ version: 2, ownerAccountId: ACCOUNT_A, idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A })
    // Adopted: this account's current request is stored, then the pending record removed.
    expect(JSON.parse(items.get(scopedRequestKey(ACCOUNT_A))!)).toEqual({ version: 2, ownerAccountId: ACCOUNT_A, customerId: CUSTOMER_A, serviceRequestId: REQUEST_A })
    expect(items.has(scopedPendingKey(ACCOUNT_A))).toBe(false)
    // Nothing legacy is ever written.
    expect(items.has(PENDING_SUBMISSION_KEY)).toBe(false)
    expect(items.has(RECOVERY_KEY)).toBe(false)
  })

  it('the customer ID sent is always the session’s', async () => {
    const { storage } = stubStorage()
    const { api, calls } = recordingApi(() => REQ_A)
    await settleOwnedPending(OWNER_A, begun(OWNER_A, PAYLOAD_A, storage, KEY_A), api, signal(), { lookupFirst: false }, storage)
    expect(calls).toEqual([{ name: 'create', args: [{ customerId: CUSTOMER_A, ...PAYLOAD_A }, KEY_A] }])
  })

  it('never sends a pending record whose customer is not the session’s', async () => {
    const { storage } = stubStorage()
    const { api, calls } = recordingApi(() => REQ_B)
    const smuggled: PendingState = { kind: 'record', submission: { idempotencyKey: KEY_B, customerId: CUSTOMER_B, request: PAYLOAD_B }, source: 'scoped', persisted: true }
    const settled = await settleOwnedPending(OWNER_A, smuggled, api, signal(), { lookupFirst: true }, storage)
    expect(settled).toMatchObject({ resolution: { kind: 'unresolved', reason: 'not-owned' }, pending: null })
    expect(calls).toEqual([])
  })

  it('reading changes nothing', () => {
    const { storage, log } = stubStorage({
      [PENDING_SUBMISSION_KEY]: '{broken',
      [RECOVERY_KEY]: '{broken',
      [scopedPendingKey(ACCOUNT_B)]: '{"anything":1}',
    })
    readAccountRecovery(OWNER_A, storage)
    readAccountRecovery(OWNER_B, storage)
    expect(log).toEqual([])
  })

  it('never overwrites a different submission in the slot, or anything not this account’s', () => {
    const { storage, items } = stubStorage()
    expect(savePending(OWNER_A, { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, storage)).toBe('saved')
    const before = items.get(scopedPendingKey(ACCOUNT_A))
    expect(savePending(OWNER_A, { idempotencyKey: KEY_B, customerId: CUSTOMER_A, request: PAYLOAD_A }, storage)).toBe('conflict')
    expect(items.get(scopedPendingKey(ACCOUNT_A))).toBe(before)
    // A record for another owner under this account's key (tampering): left alone, and it pauses new submissions.
    const odd = JSON.stringify({ version: 2, ownerAccountId: ACCOUNT_B, idempotencyKey: KEY_B, customerId: CUSTOMER_B, request: PAYLOAD_B })
    const tampered = stubStorage({ [scopedPendingKey(ACCOUNT_A)]: odd })
    expect(readAccountRecovery(OWNER_A, tampered.storage)).toMatchObject({ pending: null, pendingSlotBlocked: true })
    expect(savePending(OWNER_A, { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, tampered.storage)).toBe('conflict')
    expect(tampered.items.get(scopedPendingKey(ACCOUNT_A))).toBe(odd)
    // And a session customer that isn't the owner's is refused outright.
    expect(savePending(OWNER_A, { idempotencyKey: KEY_A, customerId: CUSTOMER_B, request: PAYLOAD_A }, storage)).toBe('conflict')
  })

  it('a record naming another owner account is not this account’s, even with this customer’s ID', async () => {
    const pendingRaw = JSON.stringify({ version: 2, ownerAccountId: ACCOUNT_B, idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A })
    const requestRaw = JSON.stringify({ version: 2, ownerAccountId: ACCOUNT_B, customerId: CUSTOMER_A, serviceRequestId: REQUEST_A })
    const tab = stubStorage({ [scopedPendingKey(ACCOUNT_A)]: pendingRaw, [scopedRequestKey(ACCOUNT_A)]: requestRaw })
    const { api, calls } = recordingApi(() => REQ_A)
    const load = await pageLoad(OWNER_A, tab.storage, api)
    expect(load.stored).toEqual({ pending: null, current: null, pendingSlotBlocked: true, unlinked: true, storageUnavailable: false })
    expect(calls).toEqual([])
    expect(tab.log).toEqual([])
  })

  it('repeated ambiguous failures keep the same key and payload — no fresh key', async () => {
    const { storage, items } = stubStorage()
    const answers: Array<MarketplaceServiceRequest | Error> = [offline(), notFound(), offline(), notFound(), new MarketplaceApiError('x', 502, null), REQ_A]
    const { api, calls } = recordingApi(() => answers.shift()!)
    let pending: PendingState | null = begun(OWNER_A, PAYLOAD_A, storage, KEY_A)
    const stored = items.get(scopedPendingKey(ACCOUNT_A))
    // First send fails (offline); then two reloads fail ambiguously.
    for (const lookupFirst of [false, true, true]) {
      const settled = await settleOwnedPending(OWNER_A, pending!, api, signal(), { lookupFirst }, storage)
      expect(settled?.resolution).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
      pending = settled!.pending
      expect(items.get(scopedPendingKey(ACCOUNT_A))).toBe(stored) // byte-identical
    }
    // The original finally committed; the next load finds it by key.
    const last = await pageLoad(OWNER_A, storage, api)
    expect(last.shown).toEqual(REQ_A)
    for (const call of calls) {
      if (call.name === 'create') expect(call.args).toEqual([{ customerId: CUSTOMER_A, ...PAYLOAD_A }, KEY_A])
      if (call.name === 'lookup') expect(call.args).toEqual([KEY_A])
    }
  })

  it('only the backend’s definitive 404 for the key leads to the same-key POST', async () => {
    for (const lookupError of [forbidden(), new MarketplaceApiError('x', 404, null), offline()]) {
      const { storage } = stubStorage()
      savePending(OWNER_A, { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, storage)
      const { api, calls } = recordingApi(() => lookupError)
      await pageLoad(OWNER_A, storage, api)
      expect(calls.map((c) => c.name)).toEqual(['lookup'])
    }
    const { storage } = stubStorage()
    savePending(OWNER_A, { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, storage)
    const { api, calls } = recordingApi((call) => (call.name === 'lookup' ? notFound() : REQ_A))
    await pageLoad(OWNER_A, storage, api)
    expect(calls).toEqual([
      { name: 'lookup', args: [KEY_A] },
      { name: 'create', args: [{ customerId: CUSTOMER_A, ...PAYLOAD_A }, KEY_A] },
    ])
  })

  it('a saved request is shown only once the backend says it is this customer’s', async () => {
    const save = (id: string) => ({ [scopedRequestKey(ACCOUNT_A)]: JSON.stringify({ version: 2, ownerAccountId: ACCOUNT_A, customerId: CUSTOMER_A, serviceRequestId: id }) })
    // Someone else's request: never shown, and this account's pointer to it is released.
    const foreign = stubStorage(save(REQUEST_B))
    const other = await pageLoad(OWNER_A, foreign.storage, recordingApi(() => REQ_B).api)
    expect(other.shown).toBeNull()
    expect(foreign.items.has(scopedRequestKey(ACCOUNT_A))).toBe(false)
    // Gone: released too.
    const gone = stubStorage(save(REQUEST_A))
    expect((await pageLoad(OWNER_A, gone.storage, recordingApi(() => requestNotFound()).api)).shown).toBeNull()
    expect(gone.items.has(scopedRequestKey(ACCOUNT_A))).toBe(false)
    // Unknown right now: kept for a retry.
    const flaky = stubStorage(save(REQUEST_A))
    const outcome = await restoreOwnedRequest(OWNER_A, { serviceRequestId: REQUEST_A, source: 'scoped' }, recordingApi(() => offline()).api, signal(), flaky.storage)
    expect(outcome).toMatchObject({ kind: 'failed' })
    expect(flaky.items.has(scopedRequestKey(ACCOUNT_A))).toBe(true)
    // This customer's: shown.
    const mine = stubStorage(save(REQUEST_A))
    expect((await pageLoad(OWNER_A, mine.storage, recordingApi(() => REQ_A).api)).shown).toEqual(REQ_A)
  })
})

describe('switching accounts in one tab: A → sign out → B → sign out → A', () => {
  it('B never touches A’s submission; A resumes it with the same key and payload', async () => {
    const tab = stubStorage()
    const session = sessionApi()
    const controller = new SessionController(session)

    // A. Customer A starts a submission with key K; the outcome is ambiguous.
    session.next = ASHA
    await controller.signIn('9800000001', 'password for asha')
    const ownerA = ownerOf(controller)
    const first = recordingApi(() => offline())
    const startedA = begun(ownerA, PAYLOAD_A, tab.storage, KEY_A)
    const settledA = await settleOwnedPending(ownerA, startedA, first.api, signal(), { lookupFirst: false }, tab.storage)
    expect(settledA?.resolution).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
    const aRecord = tab.items.get(scopedPendingKey(ACCOUNT_A))
    expect(aRecord).toBeDefined()

    // B. A signs out: nothing is cleared.
    expect(await controller.signOut()).toEqual({ ok: true })
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
    expect(tab.items.get(scopedPendingKey(ACCOUNT_A))).toBe(aRecord)

    // C. Customer B signs in in the same tab. D. B opens the marketplace.
    session.next = BINA
    await controller.signIn('9800000002', 'password for bina')
    const ownerB = ownerOf(controller)
    const asB = recordingApi((call) => (call.name === 'lookup' ? notFound() : REQ_B))
    const loadB = await pageLoad(ownerB, tab.storage, asB.api)
    // B sees nothing of A's, and no call was made at all.
    expect(loadB.stored).toEqual({ pending: null, current: null, pendingSlotBlocked: false, unlinked: false, storageUnavailable: false })
    expect(loadB.shown).toBeNull()
    expect(asB.calls).toEqual([])
    // B can make and resolve their own, independent submission.
    expect(submitAction(loadB.pending)).toBe('new-submission')
    const startedB = begun(ownerB, PAYLOAD_B, tab.storage, KEY_B)
    const settledB = await settleOwnedPending(ownerB, startedB, asB.api, signal(), { lookupFirst: false }, tab.storage)
    expect(settledB?.resolution).toMatchObject({ kind: 'adopted', request: REQ_B })
    // No call B made carries A's key, customer, request or payload.
    expect(mentions(asB.calls, [KEY_A, CUSTOMER_A, REQUEST_A, PAYLOAD_A.description])).toBe(false)
    expect(asB.calls).toEqual([{ name: 'create', args: [{ customerId: CUSTOMER_B, ...PAYLOAD_B }, KEY_B] }])
    // A's pending record is unchanged and intact.
    expect(tab.items.get(scopedPendingKey(ACCOUNT_A))).toBe(aRecord)
    expect(tab.items.has(scopedRequestKey(ACCOUNT_A))).toBe(false)

    // B reloads: their own request comes back, still nothing of A's.
    const reloadB = await pageLoad(ownerB, tab.storage, asB.api)
    expect(reloadB.shown).toEqual(REQ_B)
    expect(mentions(asB.calls, [KEY_A, CUSTOMER_A, REQUEST_A, PAYLOAD_A.description])).toBe(false)

    // A signs back in: the same key K and payload resume — no replacement key.
    await controller.signOut()
    session.next = ASHA
    await controller.signIn('9800000001', 'password for asha')
    const asA = recordingApi((call) => (call.name === 'lookup' ? notFound() : REQ_A))
    const loadA = await pageLoad(ownerOf(controller), tab.storage, asA.api)
    expect(loadA.stored.pending).toEqual({ kind: 'record', submission: { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, source: 'scoped', persisted: true })
    expect(asA.calls).toEqual([
      { name: 'lookup', args: [KEY_A] },
      { name: 'create', args: [{ customerId: CUSTOMER_A, ...PAYLOAD_A }, KEY_A] },
    ])
    expect(loadA.shown).toEqual(REQ_A)
    expect(mentions(asA.calls, [KEY_B, CUSTOMER_B, REQUEST_B, PAYLOAD_B.description])).toBe(false)
    // A's submission is over; B's records were never touched.
    expect(tab.items.has(scopedPendingKey(ACCOUNT_A))).toBe(false)
    expect(JSON.parse(tab.items.get(scopedRequestKey(ACCOUNT_B))!)).toMatchObject({ ownerAccountId: ACCOUNT_B, serviceRequestId: REQUEST_B })
  })

  it('if the server says K’s request is not A’s, A’s record stays inert: no create, nothing shown, nothing removed', async () => {
    for (const answer of [serviceRequest(REQUEST_B, OTHER_CUSTOMER, PAYLOAD_A), forbidden()]) {
      const tab = stubStorage()
      savePending(OWNER_A, { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, tab.storage)
      const aRecord = tab.items.get(scopedPendingKey(ACCOUNT_A))
      const { api, calls } = recordingApi(() => answer)
      const load = await pageLoad(OWNER_A, tab.storage, api)
      expect(calls.map((c) => c.name)).toEqual(['lookup'])
      expect(load.shown).toBeNull()
      expect(tab.items.get(scopedPendingKey(ACCOUNT_A))).toBe(aRecord)
      // Still A's unresolved submission: no new key until it is resolved.
      expect(submitAction(load.pending)).toBe('resolve-pending')
    }
  })
})

describe('legacy (ownerless) records', () => {
  const legacyPending = (customerId: string | null, key = KEY_A) =>
    JSON.stringify({ version: 1, idempotencyKey: key, customerId, request: PAYLOAD_A })
  const legacyRequest = (customerId: string, id = REQUEST_A) => JSON.stringify({ version: 1, customerId, serviceRequestId: id })

  it.each([
    ['another customer’s submission', { [PENDING_SUBMISSION_KEY]: legacyPending(OTHER_CUSTOMER) }],
    ['an orphan with no customer', { [PENDING_SUBMISSION_KEY]: JSON.stringify({ version: 1, idempotencyKey: KEY_A, request: { broken: true } }) }],
    ['an unreadable record', { [PENDING_SUBMISSION_KEY]: '{broken' }],
    ['another customer’s saved request', { [RECOVERY_KEY]: legacyRequest(OTHER_CUSTOMER) }],
    ['an unreadable saved request', { [RECOVERY_KEY]: '[]' }],
  ])('stay inert and untouched when not safely this account’s: %s', async (_label, initial) => {
    const tab = stubStorage(initial)
    const { api, calls } = recordingApi(() => REQ_A)
    const load = await pageLoad(OWNER_A, tab.storage, api)
    expect(load.stored).toEqual({ pending: null, current: null, pendingSlotBlocked: false, unlinked: true, storageUnavailable: false })
    expect(load.shown).toBeNull()
    expect(calls).toEqual([]) // never looked up, sent, restored — so never cancelled or acted on either
    expect(tab.log).toEqual([]) // never written or removed
    expect(Object.fromEntries(tab.items)).toEqual(initial)
    // This account can still make its own submissions.
    expect(submitAction(load.pending)).toBe('new-submission')
  })

  it('is adopted when its customer is exactly this customer: scoped first, legacy removed once the backend confirms it', async () => {
    const tab = stubStorage({ [PENDING_SUBMISSION_KEY]: legacyPending(CUSTOMER_A) })
    const stored = readAccountRecovery(OWNER_A, tab.storage)
    expect(stored.pending).toEqual({ kind: 'record', submission: { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, source: 'legacy', persisted: false })
    let scopedAtLookup: string | undefined
    const { api, calls } = recordingApi((call) => {
      if (call.name === 'lookup') scopedAtLookup = tab.items.get(scopedPendingKey(ACCOUNT_A))
      return REQ_A
    })
    const load = await pageLoad(OWNER_A, tab.storage, api)
    expect(JSON.parse(scopedAtLookup!)).toMatchObject({ version: 2, ownerAccountId: ACCOUNT_A, idempotencyKey: KEY_A }) // scoped before the lookup
    expect(calls).toEqual([{ name: 'lookup', args: [KEY_A] }])
    expect(load.shown).toEqual(REQ_A)
    expect(tab.items.has(PENDING_SUBMISSION_KEY)).toBe(false)
    expect(tab.items.has(scopedPendingKey(ACCOUNT_A))).toBe(false)
    expect(JSON.parse(tab.items.get(scopedRequestKey(ACCOUNT_A))!)).toMatchObject({ ownerAccountId: ACCOUNT_A, serviceRequestId: REQUEST_A })
  })

  it('an adopted legacy submission with nothing committed is re-sent with its own key, never a new one', async () => {
    const tab = stubStorage({ [PENDING_SUBMISSION_KEY]: legacyPending(CUSTOMER_A) })
    const { api, calls } = recordingApi((call) => (call.name === 'lookup' ? notFound() : REQ_A))
    expect((await pageLoad(OWNER_A, tab.storage, api)).shown).toEqual(REQ_A)
    expect(calls[1]).toEqual({ name: 'create', args: [{ customerId: CUSTOMER_A, ...PAYLOAD_A }, KEY_A] })
  })

  it('an adopted legacy submission whose request is not this customer’s goes back to being inert, untouched', async () => {
    // The request found under the key is another customer's: the only ownership evidence there is.
    for (const answer of [serviceRequest(REQUEST_B, OTHER_CUSTOMER, PAYLOAD_A)]) {
      const raw = legacyPending(CUSTOMER_A)
      const tab = stubStorage({ [PENDING_SUBMISSION_KEY]: raw })
      const { api, calls } = recordingApi(() => answer)
      const load = await pageLoad(OWNER_A, tab.storage, api)
      expect(calls.map((c) => c.name)).toEqual(['lookup'])
      expect(load.shown).toBeNull()
      expect(load.pending).toBeNull()
      expect(tab.items.get(PENDING_SUBMISSION_KEY)).toBe(raw)
      expect(tab.items.has(scopedPendingKey(ACCOUNT_A))).toBe(false)
      expect(readAccountRecovery(OWNER_A, tab.storage).pending?.source).toBe('legacy') // still A's to retry later, never anyone else's
      expect(readAccountRecovery(OWNER_B, tab.storage)).toMatchObject({ pending: null, unlinked: true })
    }
  })

  it('a refused lookup (any 403) is not ownership evidence: the adopted legacy submission stays pending, both copies, same key', async () => {
    const refusals = [
      forbidden(),
      new MarketplaceApiError('this server only accepts local connections', 403, 'loopback_only'),
      new MarketplaceApiError('cross-origin request refused', 403, 'cross_origin_request'),
    ]
    for (const refusal of refusals) {
      const raw = legacyPending(CUSTOMER_A)
      const tab = stubStorage({ [PENDING_SUBMISSION_KEY]: raw })
      const { api, calls } = recordingApi(() => refusal)
      const load = await pageLoad(OWNER_A, tab.storage, api)
      expect(calls.map((c) => c.name)).toEqual(['lookup'])
      expect(load.shown).toBeNull()
      expect(load.pending).toMatchObject({ kind: 'record', source: 'legacy', submission: { idempotencyKey: KEY_A, request: PAYLOAD_A } })
      expect(tab.items.get(PENDING_SUBMISSION_KEY)).toBe(raw)
      expect(tab.log.filter((entry) => entry.startsWith('remove'))).toEqual([])
      expect(readAccountRecovery(OWNER_A, tab.storage).pending).toMatchObject({ kind: 'record', source: 'legacy', submission: { idempotencyKey: KEY_A } })
    }
  })

  it('an ambiguous adopted legacy submission keeps both copies, same key', async () => {
    const raw = legacyPending(CUSTOMER_A)
    const tab = stubStorage({ [PENDING_SUBMISSION_KEY]: raw })
    await pageLoad(OWNER_A, tab.storage, recordingApi(() => offline()).api)
    expect(tab.items.get(PENDING_SUBMISSION_KEY)).toBe(raw)
    expect(readAccountRecovery(OWNER_A, tab.storage).pending).toMatchObject({ kind: 'record', source: 'legacy', submission: { idempotencyKey: KEY_A } })
  })

  it('a saved legacy request is adopted only when its customer matches and the backend confirms it', async () => {
    const mine = stubStorage({ [RECOVERY_KEY]: legacyRequest(CUSTOMER_A) })
    let scopedAtGet: string | undefined
    const { api } = recordingApi(() => {
      scopedAtGet = mine.items.get(scopedRequestKey(ACCOUNT_A))
      return REQ_A
    })
    expect((await pageLoad(OWNER_A, mine.storage, api)).shown).toEqual(REQ_A)
    expect(JSON.parse(scopedAtGet!)).toMatchObject({ ownerAccountId: ACCOUNT_A, serviceRequestId: REQUEST_A }) // scoped before the lookup
    expect(mine.items.has(RECOVERY_KEY)).toBe(false)
    expect(mine.items.has(scopedRequestKey(ACCOUNT_A))).toBe(true)

    // The backend says it is someone else's: nothing shown, the legacy record untouched.
    const raw = legacyRequest(CUSTOMER_A, REQUEST_B)
    const theirs = stubStorage({ [RECOVERY_KEY]: raw })
    expect((await pageLoad(OWNER_A, theirs.storage, recordingApi(() => REQ_B).api)).shown).toBeNull()
    expect(theirs.items.get(RECOVERY_KEY)).toBe(raw)
    expect(theirs.items.has(scopedRequestKey(ACCOUNT_A))).toBe(false)
  })
})

// ---------------------------------------------------------------------------
// Storage failures: fail closed, never "empty"
// ---------------------------------------------------------------------------

type Op = 'get' | 'set' | 'remove'

/** A storage whose getItem / setItem / removeItem throw for chosen keys
 * (or every key), logging every attempted operation. */
function failingStorage(initial: Record<string, string>, fail: Partial<Record<Op, string[] | 'all'>>) {
  const items = new Map(Object.entries(initial))
  const attempts: string[] = []
  const fails = (op: Op, key: string) => fail[op] === 'all' || (Array.isArray(fail[op]) && fail[op]!.includes(key))
  const storage: RecoveryStorage = {
    getItem: (key) => {
      attempts.push(`get ${key}`)
      if (fails('get', key)) throw new Error('SecurityError: raw detail that must never be shown')
      return items.get(key) ?? null
    },
    setItem: (key, value) => {
      attempts.push(`set ${key}`)
      if (fails('set', key)) throw new Error('QuotaExceededError')
      items.set(key, value)
    },
    removeItem: (key) => {
      attempts.push(`remove ${key}`)
      if (fails('remove', key)) throw new Error('SecurityError')
      items.delete(key)
    },
  }
  return { storage, items, attempts, snapshot: () => Object.fromEntries(items) }
}

const scopedPendingRaw = (owner: RecoveryOwner, key: string, payload: PendingRequestPayload) =>
  JSON.stringify({ version: 2, ownerAccountId: owner.accountId, idempotencyKey: key, customerId: owner.customerId, request: payload })
const scopedRequestRaw = (owner: RecoveryOwner, id: string) =>
  JSON.stringify({ version: 2, ownerAccountId: owner.accountId, customerId: owner.customerId, serviceRequestId: id })
const legacyPendingRaw = JSON.stringify({ version: 1, idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A })
const writesOrRemovals = (attempts: string[]) => attempts.filter((a) => !a.startsWith('get '))

describe('storage read failures fail closed', () => {
  it('an unreadable pending slot is never "empty": no new submission, no POST, no recovery call', async () => {
    const tab = failingStorage({ [scopedPendingKey(ACCOUNT_A)]: scopedPendingRaw(OWNER_A, KEY_A, PAYLOAD_A) }, { get: [scopedPendingKey(ACCOUNT_A)] })
    const before = tab.snapshot()
    const { api, calls } = recordingApi(() => REQ_A)

    const load = await pageLoad(OWNER_A, tab.storage, api)
    expect(load.stored).toEqual({ pending: null, current: null, pendingSlotBlocked: false, unlinked: false, storageUnavailable: true })
    // A new submission can't be started over a slot that couldn't be read.
    expect(startSubmission(OWNER_A, PAYLOAD_B, tab.storage, KEY_B)).toEqual({ ok: false, reason: 'unavailable' })
    expect(calls).toEqual([])
    expect(writesOrRemovals(tab.attempts)).toEqual([])
    expect(tab.snapshot()).toEqual(before)
  })

  it('an unreadable saved-request slot means no lookup or restore — so nothing to cancel or request a worker for', async () => {
    const tab = failingStorage({ [scopedRequestKey(ACCOUNT_A)]: scopedRequestRaw(OWNER_A, REQUEST_A) }, { get: [scopedRequestKey(ACCOUNT_A)] })
    const { api, calls } = recordingApi(() => REQ_A)
    const load = await pageLoad(OWNER_A, tab.storage, api)
    expect(load.stored.storageUnavailable).toBe(true)
    expect(load.stored.current).toBeNull()
    expect(load.shown).toBeNull() // the page's cancel / request-worker act only on a shown request
    expect(calls).toEqual([])
    expect(writesOrRemovals(tab.attempts)).toEqual([])
  })

  it('an unreadable legacy slot fails closed too (it might hold an adoptable submission)', async () => {
    const tab = failingStorage({}, { get: [PENDING_SUBMISSION_KEY] })
    const { api, calls } = recordingApi(() => REQ_A)
    expect((await pageLoad(OWNER_A, tab.storage, api)).stored.storageUnavailable).toBe(true)
    expect(calls).toEqual([])
  })

  it('no storage at all is unavailable, not empty', () => {
    expect(readAccountRecovery(OWNER_A, null)).toMatchObject({ storageUnavailable: true, pending: null, current: null })
    expect(startSubmission(OWNER_A, PAYLOAD_A, null, KEY_A)).toEqual({ ok: false, reason: 'unavailable' })
  })

  it('a successful read of a genuinely empty slot still allows a normal new submission', async () => {
    const tab = failingStorage({}, {})
    expect(readAccountRecovery(OWNER_A, tab.storage)).toEqual({ pending: null, current: null, pendingSlotBlocked: false, unlinked: false, storageUnavailable: false })
    const { api, calls } = recordingApi(() => REQ_A)
    const settled = await settleOwnedPending(OWNER_A, begun(OWNER_A, PAYLOAD_A, tab.storage, KEY_A), api, signal(), { lookupFirst: false }, tab.storage)
    expect(settled?.resolution).toMatchObject({ kind: 'adopted', request: REQ_A })
    expect(calls).toEqual([{ name: 'create', args: [{ customerId: CUSTOMER_A, ...PAYLOAD_A }, KEY_A] }])
  })
})

describe('storage write failures never discard or replace a submission', () => {
  it('a new submission that can’t be stored is not sent at all', async () => {
    const tab = failingStorage({}, { set: [scopedPendingKey(ACCOUNT_A)] })
    expect(startSubmission(OWNER_A, PAYLOAD_A, tab.storage, KEY_A)).toEqual({ ok: false, reason: 'unavailable' })
    expect(tab.snapshot()).toEqual({})
  })

  it('an adopted legacy submission whose scoped copy can’t be written is not sent, and the legacy record is untouched', async () => {
    const tab = failingStorage({ [PENDING_SUBMISSION_KEY]: legacyPendingRaw }, { set: [scopedPendingKey(ACCOUNT_A)] })
    const stored = readAccountRecovery(OWNER_A, tab.storage)
    expect(stored.pending).toMatchObject({ kind: 'record', source: 'legacy', persisted: false })
    const { api, calls } = recordingApi(() => REQ_A)
    const settled = await settleOwnedPending(OWNER_A, stored.pending!, api, signal(), { lookupFirst: true }, tab.storage)
    // Not "as though it were stored": reported, nothing sent, still pending with its own key.
    expect(settled).toEqual({ resolution: { kind: 'unresolved', reason: 'storage-unavailable', error: null }, pending: stored.pending, recoveryWritten: false })
    expect(calls).toEqual([])
    expect(tab.items.get(PENDING_SUBMISSION_KEY)).toBe(legacyPendingRaw)
    expect(tab.items.has(scopedPendingKey(ACCOUNT_A))).toBe(false)
    expect(writesOrRemovals(tab.attempts)).toEqual([`set ${scopedPendingKey(ACCOUNT_A)}`])
  })

  it('an adopted legacy saved request whose scoped copy can’t be written is not looked up, and stays as it was', async () => {
    const raw = JSON.stringify({ version: 1, customerId: CUSTOMER_A, serviceRequestId: REQUEST_A })
    const tab = failingStorage({ [RECOVERY_KEY]: raw }, { set: [scopedRequestKey(ACCOUNT_A)] })
    const stored = readAccountRecovery(OWNER_A, tab.storage)
    const { api, calls } = recordingApi(() => REQ_A)
    expect(await restoreOwnedRequest(OWNER_A, stored.current!, api, signal(), tab.storage)).toEqual({ kind: 'storage-unavailable' })
    expect(calls).toEqual([])
    expect(tab.items.get(RECOVERY_KEY)).toBe(raw)
  })

  it('a submission already pending in memory keeps its key and payload when storage then fails: retries resend exactly it', async () => {
    const tab = failingStorage({}, {})
    const pending = begun(OWNER_A, PAYLOAD_A, tab.storage, KEY_A)
    const stored = tab.items.get(scopedPendingKey(ACCOUNT_A))
    // Storage now refuses everything.
    const broken = failingStorage(tab.snapshot(), { get: 'all', set: 'all', remove: 'all' })
    const answers: Array<MarketplaceServiceRequest | Error> = [offline(), notFound(), offline()]
    const { api, calls } = recordingApi(() => answers.shift()!)
    let current: PendingState | null = pending
    for (const lookupFirst of [false, true]) {
      const settled = await settleOwnedPending(OWNER_A, current!, api, signal(), { lookupFirst }, broken.storage)
      expect(settled?.resolution).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
      current = settled!.pending
      expect(current).toEqual(pending) // same key, same payload, in memory
    }
    expect(calls.filter((c) => c.name === 'create').map((c) => c.args[1])).toEqual([KEY_A, KEY_A])
    expect(broken.items.get(scopedPendingKey(ACCOUNT_A))).toBe(stored)
    expect(writesOrRemovals(broken.attempts)).toEqual([])
  })

  it('removal is never attempted on a slot that can’t be read', async () => {
    const tab = failingStorage({ [scopedPendingKey(ACCOUNT_A)]: scopedPendingRaw(OWNER_A, KEY_A, PAYLOAD_A) }, { get: [scopedPendingKey(ACCOUNT_A)] })
    const pending: PendingState = { kind: 'record', submission: { idempotencyKey: KEY_A, customerId: CUSTOMER_A, request: PAYLOAD_A }, source: 'scoped', persisted: true }
    // Rejected: the record would normally be released — but its slot can't be read, so it is left.
    const { api } = recordingApi(() => new MarketplaceApiError('x', 400, 'invalid_field'))
    const settled = await settleOwnedPending(OWNER_A, pending, api, signal(), { lookupFirst: false }, tab.storage)
    expect(settled?.resolution.kind).toBe('rejected')
    expect(writesOrRemovals(tab.attempts)).toEqual([])
    expect(tab.items.has(scopedPendingKey(ACCOUNT_A))).toBe(true)
  })

  it('failures on A’s slots never write or remove anything of B’s', async () => {
    const bRecords = {
      [scopedPendingKey(ACCOUNT_B)]: scopedPendingRaw(OWNER_B, KEY_B, PAYLOAD_B),
      [scopedRequestKey(ACCOUNT_B)]: scopedRequestRaw(OWNER_B, REQUEST_B),
    }
    for (const fail of [{ get: [scopedPendingKey(ACCOUNT_A)] }, { set: 'all' as const }, { remove: 'all' as const }, { get: 'all' as const, set: 'all' as const }]) {
      const tab = failingStorage({ ...bRecords, [PENDING_SUBMISSION_KEY]: legacyPendingRaw }, fail)
      const { api } = recordingApi((call) => (call.name === 'lookup' ? notFound() : REQ_A))
      await pageLoad(OWNER_A, tab.storage, api)
      startSubmission(OWNER_A, PAYLOAD_A, tab.storage, KEY_A)
      const touchedB = tab.attempts.filter((a) => !a.startsWith('get ') && (a.includes(ACCOUNT_B)))
      expect(touchedB).toEqual([])
      expect(tab.items.get(scopedPendingKey(ACCOUNT_B))).toBe(bRecords[scopedPendingKey(ACCOUNT_B)])
      expect(tab.items.get(scopedRequestKey(ACCOUNT_B))).toBe(bRecords[scopedRequestKey(ACCOUNT_B)])
    }
  })
})

describe('adopted, but the saved request can’t be written', () => {
  it('keeps this account’s pending record, so a reload still finds the request by its key', async () => {
    const tab = failingStorage({ [scopedPendingKey(ACCOUNT_A)]: scopedPendingRaw(OWNER_A, KEY_A, PAYLOAD_A) }, { set: [scopedRequestKey(ACCOUNT_A)] })
    const before = tab.items.get(scopedPendingKey(ACCOUNT_A))
    const { api, calls } = recordingApi(() => REQ_A)
    const stored = readAccountRecovery(OWNER_A, tab.storage)
    const settled = await settleOwnedPending(OWNER_A, stored.pending!, api, signal(), { lookupFirst: true }, tab.storage)
    expect(settled).toMatchObject({ resolution: { kind: 'adopted', request: REQ_A }, recoveryWritten: false })
    expect(calls).toEqual([{ name: 'lookup', args: [KEY_A] }])
    expect(tab.items.get(scopedPendingKey(ACCOUNT_A))).toBe(before) // not released
    expect(tab.items.has(scopedRequestKey(ACCOUNT_A))).toBe(false)
    expect(writesOrRemovals(tab.attempts)).toEqual([`set ${scopedRequestKey(ACCOUNT_A)}`])

    // Storage works again: the next load finds the request by the same key and finishes the job.
    const healed = stubStorage(tab.snapshot())
    const next = recordingApi(() => REQ_A)
    expect((await pageLoad(OWNER_A, healed.storage, next.api)).shown).toEqual(REQ_A)
    expect(next.calls).toEqual([{ name: 'lookup', args: [KEY_A] }])
    expect(healed.items.has(scopedPendingKey(ACCOUNT_A))).toBe(false)
  })

  it('for an adopted legacy submission, keeps both the scoped copy and the legacy record', async () => {
    const tab = failingStorage({ [PENDING_SUBMISSION_KEY]: legacyPendingRaw }, { set: [scopedRequestKey(ACCOUNT_A)] })
    const stored = readAccountRecovery(OWNER_A, tab.storage)
    const { api } = recordingApi(() => REQ_A)
    const settled = await settleOwnedPending(OWNER_A, stored.pending!, api, signal(), { lookupFirst: true }, tab.storage)
    expect(settled).toMatchObject({ resolution: { kind: 'adopted' }, recoveryWritten: false })
    expect(tab.items.get(PENDING_SUBMISSION_KEY)).toBe(legacyPendingRaw)
    expect(JSON.parse(tab.items.get(scopedPendingKey(ACCOUNT_A))!)).toMatchObject({ idempotencyKey: KEY_A, ownerAccountId: ACCOUNT_A })
  })
})
