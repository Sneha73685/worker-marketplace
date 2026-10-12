import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { MarketplaceServiceRequest, SignedInAccount } from '../lib/types'
import { readAccountRecovery, recoveryOwner, restoreOwnedRequest, saveCurrentRequest, scopedPendingKey, scopedRequestKey, startSubmission } from './accountRecovery'
import type { RestoreApi } from './accountRecovery'
import { RECOVERY_KEY } from './requestRecovery'
import type { RecoveryStorage } from './requestRecovery'
import { SessionController } from './session'
import type { SessionApi } from './session'
import marketplaceSource from './MarketplaceView.tsx?raw'

/**
 * A saved request is released on 404 `service_request_not_found` only once
 * a fresh /auth/me — the session controller's own 'verify' restore —
 * confirms that the account the record belongs to is still the one the
 * browser's shared session cookie signs in. Another account, nobody, or no
 * usable answer: the record is kept. The GET is never retried.
 */

const ACCOUNT_A = 'aaaaaaaa-0000-4000-8000-00000000000a'
const CUSTOMER_A = 'c0000000-0000-4000-8000-00000000000a'
const ACCOUNT_B = 'bbbbbbbb-0000-4000-8000-00000000000b'
const CUSTOMER_B = 'c0000000-0000-4000-8000-00000000000b'
const REQUEST_ID = '0a0a0a0a-0000-4000-8000-0000000000aa'
const KEY = '3f1c2b9a-7d4e-4a1b-9c3d-2e5f6a7b8c9d'

function customer(accountId: string, customerId: string, name: string): SignedInAccount {
  return {
    role: 'customer',
    account: { id: accountId, role: 'customer', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
    profile: { id: customerId, name, zoneId: 'jayanagar' },
  }
}
const ASHA = customer(ACCOUNT_A, CUSTOMER_A, 'Asha')
const BINA = customer(ACCOUNT_B, CUSTOMER_B, 'Bina')
const OWNER = recoveryOwner(ASHA)
const PAYLOAD = { description: 'Kitchen tap is leaking', zoneId: 'koramangala', categoryId: 'plumbing', budget: 500, urgency: 'soon' as const }

const notFound = () => new MarketplaceApiError('no service request', 404, 'service_request_not_found')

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

/** A tab holding this account's saved request (and, optionally, a pending submission); the log starts empty. */
function savedTab({ withPending = false } = {}) {
  const tab = stubStorage()
  if (withPending && !startSubmission(OWNER, PAYLOAD, tab.storage, KEY).ok) throw new Error('not started')
  expect(saveCurrentRequest(OWNER, REQUEST_ID, tab.storage)).toBe(true)
  tab.log.length = 0
  return tab
}

const SAVED = { serviceRequestId: REQUEST_ID, source: 'scoped' as const }
const signal = () => new AbortController().signal
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

/** A session API whose /auth/me calls the test settles; aborting rejects, like fetch. */
function sessionApi() {
  const me: Array<ReturnType<typeof deferred<SignedInAccount | null>>> = []
  const api: SessionApi = {
    getCurrentAccount: vi.fn((s?: AbortSignal) => {
      const call = deferred<SignedInAccount | null>()
      s?.addEventListener('abort', () => call.reject(new DOMException('aborted', 'AbortError')))
      me.push(call)
      return call.promise
    }),
    signIn: vi.fn(async () => BINA),
    signUp: vi.fn(async () => BINA),
    signOut: vi.fn(async () => undefined),
  }
  return { api, me }
}

/** A controller already showing ASHA signed in (the page's account). */
async function signedInAsAsha() {
  const { api, me } = sessionApi()
  const controller = new SessionController(api)
  controller.attachConsumer()
  me[0].resolve(ASHA)
  await settle()
  return { api, me, controller }
}

// ---------------------------------------------------------------------------
// restoreOwnedRequest: the 404 is released only when the owner is confirmed
// ---------------------------------------------------------------------------

describe('a 404 service_request_not_found on restore', () => {
  function api(confirmOwner: RestoreApi['confirmOwner']) {
    return { getRequest: vi.fn(async (): Promise<MarketplaceServiceRequest> => { throw notFound() }), confirmOwner: vi.fn(confirmOwner) }
  }

  it('confirmed owner: released, as before — one GET, one check', async () => {
    const { storage, log } = savedTab()
    const restore = api(async () => true)
    const s = signal()
    expect(await restoreOwnedRequest(OWNER, SAVED, restore, s, storage)).toEqual({ kind: 'lost' })
    expect(log).toEqual([`remove ${scopedRequestKey(ACCOUNT_A)}`])
    expect(restore.getRequest).toHaveBeenCalledTimes(1)
    expect(restore.confirmOwner).toHaveBeenCalledTimes(1)
    expect(restore.confirmOwner).toHaveBeenCalledWith(s)
  })

  it.each([
    ['another account (or nobody) is signed in', async () => false],
    ['the check fails', async (): Promise<boolean> => { throw new Error('auth/me unavailable') }],
  ])('%s: kept, reported as failed, and the GET is not retried', async (_label, confirmOwner) => {
    const { storage, log } = savedTab()
    const restore = api(confirmOwner)
    const outcome = await restoreOwnedRequest(OWNER, SAVED, restore, signal(), storage)
    expect(outcome).toMatchObject({ kind: 'failed', error: { status: 404, code: 'service_request_not_found' } })
    expect(log).toEqual([])
    expect(readAccountRecovery(OWNER, storage).current).toEqual(SAVED)
    expect(restore.getRequest).toHaveBeenCalledTimes(1)
    expect(restore.confirmOwner).toHaveBeenCalledTimes(1)
  })

  it('aborted while confirming: nothing changes, even if the check then confirms', async () => {
    const { storage, log } = savedTab()
    const controller = new AbortController()
    const restore = api(async () => {
      controller.abort()
      return true
    })
    expect(await restoreOwnedRequest(OWNER, SAVED, restore, controller.signal, storage)).toBeNull()
    expect(log).toEqual([])
  })

  it('aborted before the 404 arrived: no check at all, nothing changes', async () => {
    const { storage, log } = savedTab()
    const controller = new AbortController()
    const restore = {
      getRequest: vi.fn(async (): Promise<MarketplaceServiceRequest> => {
        controller.abort()
        throw notFound()
      }),
      confirmOwner: vi.fn(async () => true),
    }
    expect(await restoreOwnedRequest(OWNER, SAVED, restore, controller.signal, storage)).toBeNull()
    expect(restore.confirmOwner).not.toHaveBeenCalled()
    expect(log).toEqual([])
  })

  it('an adopted legacy saved request: kept whole when unconfirmed; when confirmed only this account’s copy goes, as before', async () => {
    const legacy = JSON.stringify({ version: 1, customerId: CUSTOMER_A, serviceRequestId: REQUEST_ID })
    const unconfirmed = stubStorage({ [RECOVERY_KEY]: legacy })
    const saved = readAccountRecovery(OWNER, unconfirmed.storage).current!
    expect(saved.source).toBe('legacy')
    expect(await restoreOwnedRequest(OWNER, saved, api(async () => false), signal(), unconfirmed.storage)).toMatchObject({ kind: 'failed' })
    expect(unconfirmed.log.filter((e) => e.startsWith('remove'))).toEqual([])
    expect(unconfirmed.items.get(RECOVERY_KEY)).toBe(legacy)

    const confirmed = stubStorage({ [RECOVERY_KEY]: legacy })
    expect(await restoreOwnedRequest(OWNER, saved, api(async () => true), signal(), confirmed.storage)).toEqual({ kind: 'lost' })
    expect(confirmed.items.has(scopedRequestKey(ACCOUNT_A))).toBe(false)
    expect(confirmed.items.get(RECOVERY_KEY)).toBe(legacy)
  })

  it('never touches a pending submission, confirmed or not', async () => {
    for (const confirmOwner of [async () => true, async () => false]) {
      const { storage, items } = savedTab({ withPending: true })
      const pending = items.get(scopedPendingKey(ACCOUNT_A))
      await restoreOwnedRequest(OWNER, SAVED, api(confirmOwner), signal(), storage)
      expect(items.get(scopedPendingKey(ACCOUNT_A))).toBe(pending)
    }
  })
})

// ---------------------------------------------------------------------------
// SessionController.confirmAccount: the existing 'verify' restore, reported
// ---------------------------------------------------------------------------

describe('SessionController.confirmAccount', () => {
  it('the owner is still signed in: confirmed, by exactly one /auth/me', async () => {
    const { api, me, controller } = await signedInAsAsha()
    const check = controller.confirmAccount(ACCOUNT_A)
    expect(controller.getModel()).toMatchObject({ state: { status: 'authenticated' }, restoring: expect.any(Number) }) // a background verify
    me[1].resolve(ASHA)
    expect(await check).toBe('confirmed')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
  })

  it('another account is signed in now: not this account, and the shared state shows who it is', async () => {
    const { me, controller } = await signedInAsAsha()
    const check = controller.confirmAccount(ACCOUNT_A)
    me[1].resolve(BINA)
    expect(await check).toBe('not-this-account')
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: BINA })
  })

  it('nobody is signed in now: not this account, and the state is signed out', async () => {
    const { me, controller } = await signedInAsAsha()
    const check = controller.confirmAccount(ACCOUNT_A)
    me[1].resolve(null)
    expect(await check).toBe('not-this-account')
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
  })

  it('a failed check is unknown, and the known state stays (never signed out)', async () => {
    const { me, controller } = await signedInAsAsha()
    const check = controller.confirmAccount(ACCOUNT_A)
    me[1].reject(new MarketplaceApiError('x', 503, null))
    expect(await check).toBe('unknown')
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: ASHA })
  })

  it('a check already in flight is not reused (it may predate the business call): unknown at once, no second request', async () => {
    const { api, controller } = await signedInAsAsha()
    expect(controller.verify()).toBe(true)
    expect(await controller.confirmAccount(ACCOUNT_A)).toBe('unknown')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
  })

  it('no loop: however many checks are asked for at once, one /auth/me', async () => {
    const { api, me, controller } = await signedInAsAsha()
    const checks = [controller.confirmAccount(ACCOUNT_A), controller.confirmAccount(ACCOUNT_A), controller.confirmAccount(ACCOUNT_A)]
    me[1].resolve(ASHA)
    expect(await Promise.all(checks)).toEqual(['confirmed', 'unknown', 'unknown'])
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
  })

  it('an answer made stale by a newer sign-in is unknown, never a confirmation', async () => {
    const { me, controller } = await signedInAsAsha()
    const check = controller.confirmAccount(ACCOUNT_A)
    await controller.signIn('9811111111', 'correct horse battery') // BINA signs in meanwhile
    me[1].resolve(ASHA) // too late (and aborted)
    expect(await check).toBe('unknown')
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: BINA })
  })

  it('the caller stops waiting when its signal aborts; the shared check still updates the state', async () => {
    const { me, controller } = await signedInAsAsha()
    const page = new AbortController()
    const check = controller.confirmAccount(ACCOUNT_A, page.signal)
    page.abort()
    expect(await check).toBe('unknown')
    me[1].resolve(BINA)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: BINA })
  })

  it('an already-aborted signal or an inactive controller asks nothing', async () => {
    const { api, controller } = await signedInAsAsha()
    const aborted = new AbortController()
    aborted.abort()
    expect(await controller.confirmAccount(ACCOUNT_A, aborted.signal)).toBe('unknown')
    controller.deactivate()
    expect(await controller.confirmAccount(ACCOUNT_A)).toBe('unknown')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(1)
  })

  it('verify() is unchanged: it still only reports whether it started', async () => {
    const { controller } = await signedInAsAsha()
    expect(controller.verify()).toBe(true)
    expect(controller.verify()).toBe(false)
  })
})

// ---------------------------------------------------------------------------
// Together, as the Marketplace page wires them
// ---------------------------------------------------------------------------

describe('restore wired to the real session controller', () => {
  async function restoreWith(controller: SessionController, storage: RecoveryStorage) {
    const restoreApi: RestoreApi = {
      getRequest: async () => {
        throw notFound()
      },
      confirmOwner: async (check) => (await controller.confirmAccount(OWNER.accountId, check)) === 'confirmed',
    }
    return restoreOwnedRequest(OWNER, SAVED, restoreApi, signal(), storage)
  }

  it('another customer signed in in another tab: the 404 does not release Asha’s saved request', async () => {
    const { me, controller } = await signedInAsAsha()
    const { storage, log } = savedTab()
    const restoring = restoreWith(controller, storage)
    await settle()
    me[1].resolve(BINA)
    expect(await restoring).toMatchObject({ kind: 'failed' })
    expect(log).toEqual([])
    expect(readAccountRecovery(OWNER, storage).current).toEqual(SAVED)
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: BINA }) // the page will remount for Bina
  })

  it('Asha is still signed in: released, as before', async () => {
    const { me, controller } = await signedInAsAsha()
    const { storage, log } = savedTab()
    const restoring = restoreWith(controller, storage)
    await settle()
    me[1].resolve(ASHA)
    expect(await restoring).toEqual({ kind: 'lost' })
    expect(log).toEqual([`remove ${scopedRequestKey(ACCOUNT_A)}`])
  })

  it('the identity can’t be checked: kept', async () => {
    const { me, controller } = await signedInAsAsha()
    const { storage, log } = savedTab()
    const restoring = restoreWith(controller, storage)
    await settle()
    me[1].reject(new MarketplaceApiError('We couldn’t reach the marketplace.', null, null))
    expect(await restoring).toMatchObject({ kind: 'failed' })
    expect(log).toEqual([])
  })
})

// ---------------------------------------------------------------------------
// MarketplaceView (source-level: the tests run without a DOM)
// ---------------------------------------------------------------------------

describe('MarketplaceView restore wiring', () => {
  it('confirms the page’s own account through the shared session before a 404 may release the saved request', () => {
    expect(marketplaceSource).toContain("confirmOwner: async (check) => (await auth.confirmAccount(owner.accountId, check)) === 'confirmed'")
    expect(marketplaceSource).toContain('const outcome = await restoreOwnedRequest(owner, saved, restoreApi, signal)')
    expect(marketplaceSource).not.toContain('RESTORE_API')
    expect(marketplaceSource.match(/restoreOwnedRequest\(/g)).toHaveLength(1)
  })
})
