import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { SignedInAccount, SignUpInput } from '../lib/types'
import {
  INITIAL_SESSION,
  SessionController,
  VISIBILITY_RECHECK_MS,
  restoreFailureMessage,
  sessionReducer,
  shouldRestore,
  watchVisibility,
} from './session'
import type { SessionApi, SessionModel, VisibilitySource } from './session'

const CUSTOMER: SignedInAccount = {
  role: 'customer',
  account: { id: 'acc-customer', role: 'customer', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
  profile: { id: 'cus-1', name: 'Asha', zoneId: 'jayanagar' },
}
const WORKER: SignedInAccount = {
  role: 'worker',
  account: { id: 'acc-worker', role: 'worker', phoneVerified: false, createdAt: '2026-10-11T12:00:00.000000+00:00' },
  profile: { id: 'wrk-1', name: 'Ravi', zoneId: 'jayanagar', categoryId: 'plumbing', availability: 'available', verificationStatus: 'unverified' },
}
const PASSWORD = 'correct horse battery'

// ---------------------------------------------------------------------------
// Test doubles
// ---------------------------------------------------------------------------

interface Deferred<T> {
  promise: Promise<T>
  resolve: (value: T) => void
  reject: (error: unknown) => void
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

/** An API whose every call waits until the test settles it. */
function fakeApi() {
  const me: Array<{ call: Deferred<SignedInAccount | null>; signal?: AbortSignal }> = []
  const logins: Array<Deferred<SignedInAccount>> = []
  const signups: Array<Deferred<SignedInAccount>> = []
  const logouts: Array<Deferred<void>> = []
  const api: SessionApi = {
    getCurrentAccount: vi.fn((signal?: AbortSignal) => {
      const call = deferred<SignedInAccount | null>()
      // A real fetch rejects when aborted; so does this one.
      signal?.addEventListener('abort', () => call.reject(new DOMException('aborted', 'AbortError')))
      me.push({ call, signal })
      return call.promise
    }),
    signIn: vi.fn(() => {
      const call = deferred<SignedInAccount>()
      logins.push(call)
      return call.promise
    }),
    signUp: vi.fn(() => {
      const call = deferred<SignedInAccount>()
      signups.push(call)
      return call.promise
    }),
    signOut: vi.fn(() => {
      const call = deferred<void>()
      logouts.push(call)
      return call.promise
    }),
  }
  return { api, me, logins, signups, logouts }
}

/** Let resolved promises' handlers run. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

class FakeDocument extends EventTarget implements VisibilitySource {
  visibilityState: DocumentVisibilityState = 'visible'
  become(state: DocumentVisibilityState) {
    this.visibilityState = state
    this.dispatchEvent(new Event('visibilitychange'))
  }
}

function setup(start = 1_000_000) {
  const fake = fakeApi()
  let now = start
  const clock = { advance: (ms: number) => (now += ms) }
  const controller = new SessionController(fake.api, () => now)
  return { ...fake, controller, clock, status: () => controller.getModel().state.status }
}

// ---------------------------------------------------------------------------
// Pure transitions
// ---------------------------------------------------------------------------

function apply(...events: Parameters<typeof sessionReducer>[1][]): SessionModel {
  return events.reduce(sessionReducer, INITIAL_SESSION)
}

describe('sessionReducer', () => {
  it('starts loading, with nothing in flight and nothing checked', () => {
    expect(INITIAL_SESSION).toEqual({ state: { status: 'loading' }, restoring: null, checkedAt: null })
  })

  it('loading → authenticated when /auth/me returns an account', () => {
    const model = apply({ type: 'restore-started', token: 1 }, { type: 'restore-succeeded', token: 1, account: WORKER, at: 5 })
    expect(model).toEqual({ state: { status: 'authenticated', account: WORKER }, restoring: null, checkedAt: 5 })
  })

  it('loading → anonymous only for the documented null', () => {
    const model = apply({ type: 'restore-started', token: 1 }, { type: 'restore-succeeded', token: 1, account: null, at: 5 })
    expect(model.state).toEqual({ status: 'anonymous' })
  })

  it('loading → unavailable on a failure, never anonymous', () => {
    const model = apply({ type: 'restore-started', token: 1 }, { type: 'restore-failed', token: 1, message: 'try again', at: 5 })
    expect(model.state).toEqual({ status: 'unavailable', message: 'try again' })
  })

  it('unavailable → loading when a retry starts', () => {
    const model = apply(
      { type: 'restore-started', token: 1 },
      { type: 'restore-failed', token: 1, message: 'x', at: 5 },
      { type: 'restore-started', token: 2 },
    )
    expect(model).toMatchObject({ state: { status: 'loading' }, restoring: 2 })
  })

  it('a background recheck keeps showing the known state, and a failed one changes nothing', () => {
    const known = apply({ type: 'restore-started', token: 1 }, { type: 'restore-succeeded', token: 1, account: CUSTOMER, at: 5 })
    const rechecking = sessionReducer(known, { type: 'restore-started', token: 2 })
    expect(rechecking.state).toEqual({ status: 'authenticated', account: CUSTOMER })
    expect(sessionReducer(rechecking, { type: 'restore-failed', token: 2, message: 'x', at: 9 }).state).toEqual(known.state)
    expect(sessionReducer(rechecking, { type: 'restore-succeeded', token: 2, account: null, at: 9 }).state).toEqual({ status: 'anonymous' })
  })

  it('sign-in and sign-out replace the identity and make any restore in flight stale', () => {
    const inFlight = apply({ type: 'restore-started', token: 1 })
    const signedIn = sessionReducer(inFlight, { type: 'signed-in', account: CUSTOMER })
    expect(signedIn).toMatchObject({ state: { status: 'authenticated', account: CUSTOMER }, restoring: null })
    expect(sessionReducer(signedIn, { type: 'restore-succeeded', token: 1, account: WORKER, at: 5 })).toBe(signedIn)
    expect(sessionReducer(signedIn, { type: 'restore-failed', token: 1, message: 'x', at: 5 })).toBe(signedIn)

    const signedOut = sessionReducer(sessionReducer(signedIn, { type: 'restore-started', token: 2 }), { type: 'signed-out' })
    expect(signedOut).toMatchObject({ state: { status: 'anonymous' }, restoring: null })
    expect(sessionReducer(signedOut, { type: 'restore-succeeded', token: 2, account: CUSTOMER, at: 5 })).toBe(signedOut)
  })

  it('a cancelled restore teaches nothing: same state, token released', () => {
    const cancelled = apply({ type: 'restore-started', token: 1 }, { type: 'restore-cancelled', token: 1 })
    expect(cancelled).toEqual({ state: { status: 'loading' }, restoring: null, checkedAt: null })
    expect(sessionReducer(cancelled, { type: 'restore-cancelled', token: 1 })).toBe(cancelled)
  })
})

describe('shouldRestore', () => {
  const at = (state: SessionModel['state'], extra: Partial<SessionModel> = {}): SessionModel => ({ state, restoring: null, checkedAt: null, ...extra })
  const now = 10 * VISIBILITY_RECHECK_MS

  it('never while a restore is in flight', () => {
    for (const reason of ['initial', 'retry', 'visibility', 'verify'] as const) {
      expect(shouldRestore(at({ status: 'loading' }, { restoring: 3 }), reason, now)).toBe(false)
    }
  })

  it('initial only when nothing is known; retry only after unavailable', () => {
    expect(shouldRestore(at({ status: 'loading' }), 'initial', now)).toBe(true)
    for (const state of [{ status: 'anonymous' as const }, { status: 'authenticated' as const, account: CUSTOMER }, { status: 'unavailable' as const, message: 'x' }]) {
      expect(shouldRestore(at(state), 'initial', now)).toBe(false)
    }
    expect(shouldRestore(at({ status: 'unavailable', message: 'x' }), 'retry', now)).toBe(true)
    expect(shouldRestore(at({ status: 'anonymous' }), 'retry', now)).toBe(false)
  })

  it('visibility rechecks a known state at most every VISIBILITY_RECHECK_MS, and never an unavailable one', () => {
    const known = { status: 'authenticated' as const, account: CUSTOMER }
    expect(shouldRestore(at(known, { checkedAt: now - VISIBILITY_RECHECK_MS + 1 }), 'visibility', now)).toBe(false)
    expect(shouldRestore(at(known, { checkedAt: now - VISIBILITY_RECHECK_MS }), 'visibility', now)).toBe(true)
    expect(shouldRestore(at({ status: 'anonymous' }, { checkedAt: 0 }), 'visibility', now)).toBe(true)
    expect(shouldRestore(at({ status: 'unavailable', message: 'x' }, { checkedAt: 0 }), 'visibility', now)).toBe(false)
    expect(shouldRestore(at({ status: 'loading' }), 'visibility', now)).toBe(false)
  })

  it('verify always asks (after a failed sign-out)', () => {
    expect(shouldRestore(at({ status: 'authenticated', account: WORKER }, { checkedAt: now }), 'verify', now)).toBe(true)
  })
})

describe('restoreFailureMessage', () => {
  it('is safe and never echoes the raw error', () => {
    const raw = new MarketplaceApiError('GET /api/marketplace/auth/me returned an unexpected shape: account.role is not one of customer, worker.', null, null)
    expect(restoreFailureMessage(raw)).toBe('We couldn’t check whether you’re signed in. Check your connection and try again.')
    expect(restoreFailureMessage(new MarketplaceApiError('database is locked at /srv', 500, 'internal_error'))).toBe(
      'The marketplace couldn’t check your sign-in right now (error 500). Please try again.',
    )
    expect(restoreFailureMessage(new TypeError('Failed to fetch'))).not.toContain('fetch')
  })
})

describe('watchVisibility', () => {
  it('calls back only when the document becomes visible, until unsubscribed', () => {
    const doc = new FakeDocument()
    const onVisible = vi.fn()
    const unsubscribe = watchVisibility(doc, onVisible)
    doc.become('hidden')
    expect(onVisible).not.toHaveBeenCalled()
    doc.become('visible')
    expect(onVisible).toHaveBeenCalledTimes(1)
    unsubscribe()
    doc.become('hidden')
    doc.become('visible')
    expect(onVisible).toHaveBeenCalledTimes(1)
  })
})

// ---------------------------------------------------------------------------
// SessionController
// ---------------------------------------------------------------------------

describe('SessionController restore', () => {
  it('makes no request until a marketplace consumer attaches', () => {
    const { api, controller } = setup()
    controller.subscribe(() => {})
    expect(api.getCurrentAccount).not.toHaveBeenCalled()
    expect(controller.getModel()).toEqual(INITIAL_SESSION)
  })

  it('restores once per need: no duplicate while in flight, none once known', async () => {
    const { api, me, controller, status } = setup()
    const detachA = controller.attachConsumer()
    const detachB = controller.attachConsumer()
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(1)
    me[0].call.resolve(CUSTOMER)
    await settle()
    expect(status()).toBe('authenticated')
    detachA()
    detachB()
    controller.attachConsumer()
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(1)
  })

  it.each([
    ['a customer', CUSTOMER],
    ['a worker', WORKER],
  ])('keeps %s exactly as validated, role and profile together', async (_label, account) => {
    const { me, controller } = setup()
    controller.attachConsumer()
    me[0].call.resolve(account)
    await settle()
    const state = controller.getModel().state
    expect(state).toEqual({ status: 'authenticated', account })
    if (state.status === 'authenticated') expect(state.account.role).toBe(state.account.account.role)
  })

  it('is anonymous only for the documented null', async () => {
    const { me, controller, status } = setup()
    controller.attachConsumer()
    me[0].call.resolve(null)
    await settle()
    expect(status()).toBe('anonymous')
  })

  it.each([
    ['a server error', new MarketplaceApiError('boom', 500, 'internal_error')],
    ['an unreachable backend', new MarketplaceApiError('We couldn’t reach the marketplace.', null, null)],
    ['a malformed response', new MarketplaceApiError('… returned an unexpected shape …', null, null)],
    ['an unexpected exception', new Error('bug')],
  ])('is unavailable, never anonymous, after %s — and does not retry by itself', async (_label, error) => {
    const { api, me, controller } = setup()
    controller.attachConsumer()
    me[0].call.reject(error)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'unavailable', message: restoreFailureMessage(error) })
    controller.attachConsumer() // another screen mounting is not a retry
    expect(controller.recheckOnVisible()).toBe(false)
    await settle()
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(1)
  })

  it('retries only when asked: unavailable → loading → authenticated', async () => {
    const { api, me, controller, status } = setup()
    controller.attachConsumer()
    me[0].call.reject(new MarketplaceApiError('x', 503, null))
    await settle()
    expect(controller.retry()).toBe(true)
    expect(status()).toBe('loading')
    expect(controller.retry()).toBe(false) // already in flight
    me[1].call.resolve(WORKER)
    await settle()
    expect(status()).toBe('authenticated')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
  })
})

describe('SessionController races', () => {
  it('a restore answering after a newer sign-in cannot replace it', async () => {
    const { me, logins, controller } = setup()
    controller.attachConsumer()
    const signingIn = controller.signIn('9811111111', PASSWORD)
    logins[0].resolve(WORKER)
    await signingIn
    expect(me[0].signal?.aborted).toBe(true) // the stale restore was aborted too
    me[0].call.resolve(CUSTOMER) // too late either way
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: WORKER })
  })

  it('a recheck answering after a newer sign-out cannot resurrect the account', async () => {
    const { me, logouts, controller, clock } = setup()
    controller.attachConsumer()
    me[0].call.resolve(CUSTOMER)
    await settle()
    clock.advance(VISIBILITY_RECHECK_MS)
    expect(controller.recheckOnVisible()).toBe(true)
    const signingOut = controller.signOut()
    logouts[0].resolve()
    expect(await signingOut).toEqual({ ok: true })
    me[1].call.resolve(CUSTOMER)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
  })

  it('a failed sign-in changes nothing and lets the restore in flight finish', async () => {
    const { me, logins, controller } = setup()
    controller.attachConsumer()
    const signingIn = controller.signIn('9811111111', 'wrong password!')
    logins[0].reject(new MarketplaceApiError('the phone number or password is incorrect', 401, 'invalid_credentials'))
    await expect(signingIn).rejects.toMatchObject({ status: 401, code: 'invalid_credentials' })
    expect(controller.getModel()).toMatchObject({ state: { status: 'loading' }, restoring: 1 })
    me[0].call.resolve(null)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
  })

  it('a successful sign-up signs the new account in', async () => {
    const { signups, controller } = setup()
    const input: SignUpInput = { role: 'customer', phone: '9800000000', password: PASSWORD, name: 'Asha', zoneId: 'jayanagar' }
    const signingUp = controller.signUp(input)
    signups[0].resolve(CUSTOMER)
    await expect(signingUp).resolves.toEqual(CUSTOMER)
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: CUSTOMER })
  })

  it('never keeps a password or anything but the validated account', async () => {
    const { logins, controller } = setup()
    const signingIn = controller.signIn('9811111111', PASSWORD)
    logins[0].resolve(WORKER)
    await signingIn
    const text = JSON.stringify(controller.getModel())
    expect(text).not.toContain(PASSWORD)
    expect(text).not.toContain('9811111111')
  })
})

describe('SessionController sign-out', () => {
  async function signedIn() {
    const harness = setup()
    harness.controller.attachConsumer()
    harness.me[0].call.resolve(CUSTOMER)
    await settle()
    return harness
  }

  it('clears the identity only once the server confirms', async () => {
    const { logouts, controller, status } = await signedIn()
    const signingOut = controller.signOut()
    expect(status()).toBe('authenticated') // not before the answer
    logouts[0].resolve()
    expect(await signingOut).toEqual({ ok: true })
    expect(status()).toBe('anonymous')
  })

  it('reports a failed sign-out and asks /auth/me what is true now', async () => {
    const { api, me, logouts, controller, status } = await signedIn()
    const error = new MarketplaceApiError('an unexpected server error occurred', 500, 'internal_error')
    const signingOut = controller.signOut()
    logouts[0].reject(error)
    expect(await signingOut).toEqual({ ok: false, error })
    expect(status()).toBe('authenticated') // never assumed signed out
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
    me[1].call.resolve(null) // the backend cleared the cookie: learned, not assumed
    await settle()
    expect(status()).toBe('anonymous')
  })

  it('keeps the identity when the server still knows the session after a failed sign-out', async () => {
    const { me, logouts, controller } = await signedIn()
    const signingOut = controller.signOut()
    logouts[0].reject(new MarketplaceApiError('We couldn’t reach the marketplace.', null, null))
    await signingOut
    me[1].call.resolve(CUSTOMER)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: CUSTOMER })
  })

  it('a failed verification after a failed sign-out still never claims signed out', async () => {
    const { me, logouts, controller } = await signedIn()
    const signingOut = controller.signOut()
    logouts[0].reject(new MarketplaceApiError('x', 500, 'internal_error'))
    await signingOut
    me[1].call.reject(new MarketplaceApiError('x', 503, null))
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: CUSTOMER })
  })
})

describe('SessionController verify', () => {
  async function signedIn(account: SignedInAccount = CUSTOMER) {
    const harness = setup()
    harness.controller.attachConsumer()
    harness.me[0].call.resolve(account)
    await settle()
    return harness
  }

  it('re-reads /auth/me through the existing verify restore, keeping the known state until it answers', async () => {
    const { api, me, controller, status } = await signedIn()
    expect(controller.verify()).toBe(true)
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
    expect(controller.getModel()).toMatchObject({ state: { status: 'authenticated' }, restoring: expect.any(Number) })
    me[1].call.resolve(null) // the session expired
    await settle()
    expect(status()).toBe('anonymous')
  })

  it('learns that another account is now signed in in this browser', async () => {
    const { me, controller } = await signedIn(CUSTOMER)
    controller.verify()
    me[1].call.resolve(WORKER)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: WORKER })
  })

  it('never starts a second verification while one is in flight (no loop)', async () => {
    const { api, me, controller } = await signedIn()
    expect(controller.verify()).toBe(true)
    expect(controller.verify()).toBe(false)
    expect(controller.verify()).toBe(false)
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
    me[1].call.resolve(CUSTOMER)
    await settle()
    expect(controller.verify()).toBe(true) // only another lost session asks again
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(3)
  })

  it('a failed verification keeps the known state and never signs anyone out', async () => {
    const { me, controller } = await signedIn()
    controller.verify()
    me[1].call.reject(new MarketplaceApiError('x', 503, null))
    await settle()
    expect(controller.getModel()).toMatchObject({ state: { status: 'authenticated', account: CUSTOMER }, restoring: null })
  })

  it('an answer made stale by a newer sign-in is ignored', async () => {
    const { me, logins, controller } = await signedIn(CUSTOMER)
    controller.verify()
    const signingIn = controller.signIn('9811111111', PASSWORD)
    logins[0].resolve(WORKER)
    await signingIn
    expect(me[1].signal?.aborted).toBe(true)
    me[1].call.resolve(null)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: WORKER })
  })

  it('an answer made stale by a newer sign-out cannot resurrect the account', async () => {
    const { me, logouts, controller } = await signedIn()
    controller.verify()
    const signingOut = controller.signOut()
    logouts[0].resolve()
    await signingOut
    me[1].call.resolve(CUSTOMER)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
  })

  it('does nothing while the provider is unmounted', async () => {
    const { api, controller } = await signedIn()
    controller.deactivate()
    expect(controller.verify()).toBe(false)
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(1)
  })

  it('only reads the identity: no sign-in, sign-up or sign-out is sent', async () => {
    const { api, controller } = await signedIn()
    controller.verify()
    expect(api.signIn).not.toHaveBeenCalled()
    expect(api.signUp).not.toHaveBeenCalled()
    expect(api.signOut).not.toHaveBeenCalled()
  })
})

describe('SessionController lifecycle', () => {
  it('an abort is never a failure: the state stays loading and a restore can start at once', async () => {
    const { api, me, controller } = setup()
    controller.attachConsumer()
    controller.deactivate()
    expect(me[0].signal?.aborted).toBe(true)
    expect(controller.getModel()).toEqual(INITIAL_SESSION) // released synchronously, not unavailable
    await settle()
    expect(controller.getModel()).toEqual(INITIAL_SESSION)
    controller.activate() // a consumer is still attached
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
  })

  it('survives StrictMode: consumer and provider effects run, clean up and run again', async () => {
    const { api, me, controller, status } = setup()
    // Mount: child effect, then provider effect.
    let detach = controller.attachConsumer()
    controller.activate()
    // StrictMode's simulated unmount (child cleanup, provider cleanup) and remount.
    detach()
    controller.deactivate()
    detach = controller.attachConsumer() // attaches while still inactive
    controller.activate()
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
    expect(me[0].signal?.aborted).toBe(true)
    me[1].call.resolve(WORKER)
    await settle()
    expect(status()).toBe('authenticated')
    detach()
  })

  it('applies nothing after the provider unmounts', async () => {
    const { me, controller } = setup()
    controller.attachConsumer()
    const listener = vi.fn()
    controller.subscribe(listener)
    controller.deactivate()
    listener.mockClear()
    me[0].call.resolve(CUSTOMER) // already aborted; even a late answer is ignored
    await settle()
    expect(listener).not.toHaveBeenCalled()
    expect(controller.getModel().state).toEqual({ status: 'loading' })
  })
})

describe('SessionController visibility rechecks', () => {
  async function known(account: SignedInAccount | null) {
    const harness = setup()
    const doc = new FakeDocument()
    const detach = harness.controller.attachConsumer(doc)
    harness.me[0].call.resolve(account)
    await settle()
    return { ...harness, doc, detach }
  }

  it('rechecks when the page becomes visible again, once the interval has passed', async () => {
    const { api, me, doc, clock, controller } = await known(CUSTOMER)
    doc.become('hidden')
    doc.become('visible')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(1) // too soon
    clock.advance(VISIBILITY_RECHECK_MS)
    doc.become('hidden')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(1) // hidden: nothing
    doc.become('visible')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
    me[1].call.resolve(null) // the session expired meanwhile
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
  })

  it('never starts a second recheck while one is in flight', async () => {
    const { api, doc, clock } = await known(WORKER)
    clock.advance(VISIBILITY_RECHECK_MS)
    doc.become('visible')
    clock.advance(VISIBILITY_RECHECK_MS)
    doc.become('visible')
    doc.become('visible')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2)
  })

  it('listens only while a marketplace consumer is mounted', async () => {
    const { api, me, doc, clock, detach, controller } = await known(null)
    const second = controller.attachConsumer(doc)
    detach()
    clock.advance(VISIBILITY_RECHECK_MS)
    doc.become('visible')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2) // still one consumer
    me[1].call.resolve(null) // finished, so only the listener could start another
    await settle()
    second()
    clock.advance(VISIBILITY_RECHECK_MS)
    doc.become('visible')
    expect(api.getCurrentAccount).toHaveBeenCalledTimes(2) // nobody listening any more
  })
})
