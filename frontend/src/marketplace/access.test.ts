import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { SignedInAccount, SignUpInput } from '../lib/types'
import {
  authErrorMessage,
  headerSession,
  postAuthPath,
  routeAccess,
  SESSION_LOST_ERRORS,
  sessionLost,
  SIGN_IN_PATH,
  signOutFailureMessage,
  submitAuth,
  wrongRoleText,
} from './access'
import { SessionController } from './session'
import type { SessionApi, SessionState } from './session'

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

const LOADING: SessionState = { status: 'loading' }
const ANONYMOUS: SessionState = { status: 'anonymous' }
const UNAVAILABLE: SessionState = { status: 'unavailable', message: 'We couldn’t check whether you’re signed in.' }
const signedIn = (account: SignedInAccount): SessionState => ({ status: 'authenticated', account })

/** Let resolved promises' handlers run. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

/** A SessionApi that answers at once: /auth/me says `me`; sign-in/up run `login`/`signup`. */
function api(overrides: Partial<SessionApi> = {}): SessionApi {
  return {
    getCurrentAccount: vi.fn(async () => null),
    signIn: vi.fn(async () => CUSTOMER),
    signUp: vi.fn(async () => WORKER),
    signOut: vi.fn(async () => undefined),
    ...overrides,
  }
}

describe('post-auth navigation', () => {
  it('sends each role to its own existing screen', () => {
    expect(postAuthPath(CUSTOMER)).toBe('/marketplace')
    expect(postAuthPath(WORKER)).toBe('/marketplace/worker-inbox')
    expect(SIGN_IN_PATH).toBe('/marketplace/sign-in')
  })
})

describe('routeAccess', () => {
  it('allows only the required role', () => {
    expect(routeAccess(signedIn(CUSTOMER), 'customer')).toEqual({ kind: 'allowed', account: CUSTOMER })
    expect(routeAccess(signedIn(WORKER), 'worker')).toEqual({ kind: 'allowed', account: WORKER })
  })

  it('explains a role mismatch, linking to the account’s own screen (no redirect)', () => {
    expect(routeAccess(signedIn(CUSTOMER), 'worker')).toEqual({ kind: 'wrong-role', account: CUSTOMER, required: 'worker' })
    expect(routeAccess(signedIn(WORKER), 'customer')).toEqual({ kind: 'wrong-role', account: WORKER, required: 'customer' })
    expect(wrongRoleText(CUSTOMER, 'worker')).toMatchObject({ linkTo: '/marketplace', linkLabel: 'Customer marketplace' })
    expect(wrongRoleText(WORKER, 'customer')).toMatchObject({ linkTo: '/marketplace/worker-inbox', linkLabel: 'Worker inbox' })
    expect(wrongRoleText(WORKER, 'customer').message).toContain('Ravi')
  })

  it('asks an anonymous visitor to sign in, for either role', () => {
    expect(routeAccess(ANONYMOUS, 'customer')).toEqual({ kind: 'sign-in' })
    expect(routeAccess(ANONYMOUS, 'worker')).toEqual({ kind: 'sign-in' })
  })

  it('never treats loading or unavailable as anonymous', () => {
    expect(routeAccess(LOADING, 'customer')).toEqual({ kind: 'checking' })
    expect(routeAccess(UNAVAILABLE, 'worker')).toEqual({ kind: 'unavailable', message: UNAVAILABLE.status === 'unavailable' ? UNAVAILABLE.message : '' })
  })
})

describe('headerSession', () => {
  it('shows checking, not a sign-in link, while loading', () => {
    expect(headerSession(LOADING)).toEqual({ kind: 'checking' })
  })

  it('shows unavailable as its own state, and sign-in only when anonymous', () => {
    expect(headerSession(UNAVAILABLE)).toEqual({ kind: 'unavailable' })
    expect(headerSession(ANONYMOUS)).toEqual({ kind: 'signed-out' })
  })

  it('shows the profile name and role, and nothing else about the account', () => {
    expect(headerSession(signedIn(CUSTOMER))).toEqual({
      kind: 'signed-in',
      name: 'Asha',
      roleLabel: 'Customer',
      homeLabel: 'Customer marketplace',
      homePath: '/marketplace',
    })
    expect(headerSession(signedIn(WORKER))).toMatchObject({ name: 'Ravi', roleLabel: 'Worker', homePath: '/marketplace/worker-inbox' })
  })
})

describe('messages', () => {
  it('explains invalid credentials without saying which part was wrong', () => {
    const message = authErrorMessage(new MarketplaceApiError('the phone number or password is incorrect', 401, 'invalid_credentials'), 'sign-in')
    expect(message).toMatch(/don’t match an account/)
  })

  it('points a duplicate phone at signing in', () => {
    expect(authErrorMessage(new MarketplaceApiError('this phone number is already registered', 409, 'phone_already_registered'), 'sign-up')).toMatch(/Sign in instead/)
  })

  it('never echoes the server’s own message (it can contain the input)', () => {
    const echo = new MarketplaceApiError("phone must be 10-15 digits, got '12345'", 400, 'invalid_field')
    for (const mode of ['sign-in', 'sign-up'] as const) expect(authErrorMessage(echo, mode)).not.toContain('12345')
    expect(authErrorMessage(new MarketplaceApiError('secret detail', 500, 'internal_error'), 'sign-in')).not.toContain('secret')
    expect(authErrorMessage(new Error('secret detail'), 'sign-up')).not.toContain('secret')
  })

  it('tells an unreachable backend apart from a refusal', () => {
    expect(authErrorMessage(new MarketplaceApiError('x', null, null), 'sign-in')).toMatch(/couldn’t reach/)
    expect(authErrorMessage(new MarketplaceApiError('x', 503, null), 'sign-up')).toMatch(/error 503/)
  })

  it('a failed sign-out never reads as a success', () => {
    expect(signOutFailureMessage({ ok: false, error: new MarketplaceApiError('x', 500, null) })).toMatch(/couldn’t confirm/)
    expect(signOutFailureMessage({ ok: false, error: new MarketplaceApiError('x', null, null) })).toMatch(/couldn’t reach/)
  })
})

describe('submitAuth through the session controller', () => {
  it('signs in through the controller, updates the shared session and goes to the customer screen', async () => {
    const fake = api({ signIn: vi.fn(async () => CUSTOMER) })
    const controller = new SessionController(fake)
    const outcome = await submitAuth(controller, { mode: 'sign-in', phone: '98765 43210', password: PASSWORD })
    expect(fake.signIn).toHaveBeenCalledWith('98765 43210', PASSWORD, undefined)
    expect(outcome).toEqual({ ok: true, account: CUSTOMER, destination: '/marketplace' })
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: CUSTOMER })
  })

  it('creates a worker account through the controller and goes to the worker inbox', async () => {
    const input: SignUpInput = {
      role: 'worker',
      phone: '9876543210',
      password: PASSWORD,
      name: 'Ravi',
      zoneId: 'jayanagar',
      serviceRadiusKm: 5,
      categoryId: 'plumbing',
      yearsExperience: 3,
      price: 400,
    }
    const fake = api({ signUp: vi.fn(async () => WORKER) })
    const controller = new SessionController(fake)
    const signal = new AbortController().signal
    const outcome = await submitAuth(controller, { mode: 'sign-up', input }, signal)
    expect(fake.signUp).toHaveBeenCalledWith(input, signal)
    expect(outcome).toEqual({ ok: true, account: WORKER, destination: '/marketplace/worker-inbox' })
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: WORKER })
  })

  it('a rejected password clears the password field and leaves the session as it was', async () => {
    const fake = api({
      signIn: vi.fn(async () => {
        throw new MarketplaceApiError('the phone number or password is incorrect', 401, 'invalid_credentials')
      }),
    })
    const controller = new SessionController(fake)
    controller.attachConsumer()
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
    const outcome = await submitAuth(controller, { mode: 'sign-in', phone: '9876543210', password: PASSWORD })
    expect(outcome).toEqual({ ok: false, message: expect.stringMatching(/don’t match/), clearPassword: true })
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
  })

  it('a service failure keeps the password (to retry) and is not reported as signed out', async () => {
    const fake = api({
      getCurrentAccount: vi.fn(async () => {
        throw new MarketplaceApiError('down', 503, null)
      }),
      signIn: vi.fn(async () => {
        throw new MarketplaceApiError('down', 503, null)
      }),
    })
    const controller = new SessionController(fake)
    controller.attachConsumer()
    await settle()
    expect(controller.getModel().state.status).toBe('unavailable')
    const outcome = await submitAuth(controller, { mode: 'sign-in', phone: '9876543210', password: PASSWORD })
    expect(outcome).toEqual({ ok: false, message: expect.stringMatching(/error 503/), clearPassword: false })
    expect(controller.getModel().state.status).toBe('unavailable')
    expect(routeAccess(controller.getModel().state, 'customer').kind).toBe('unavailable')
  })

  it('an aborted submission (the page unmounted) reports nothing', async () => {
    const aborter = new AbortController()
    const fake = api({
      signIn: vi.fn(async () => {
        aborter.abort()
        throw new DOMException('aborted', 'AbortError')
      }),
    })
    const outcome = await submitAuth(new SessionController(fake), { mode: 'sign-in', phone: '9876543210', password: PASSWORD }, aborter.signal)
    expect(outcome).toEqual({ ok: false, aborted: true })
  })

  it('header and guarded page share one restore: two consumers, one /auth/me', async () => {
    const fake = api({ getCurrentAccount: vi.fn(async () => WORKER) })
    const controller = new SessionController(fake)
    const detachHeader = controller.attachConsumer()
    const detachPage = controller.attachConsumer()
    await settle()
    expect(fake.getCurrentAccount).toHaveBeenCalledTimes(1)
    expect(headerSession(controller.getModel().state)).toMatchObject({ kind: 'signed-in', name: 'Ravi' })
    expect(routeAccess(controller.getModel().state, 'worker').kind).toBe('allowed')
    expect(routeAccess(controller.getModel().state, 'customer').kind).toBe('wrong-role')
    detachHeader()
    detachPage()
  })

  it('an unavailable session offers retry; retry asks once more and never loops', async () => {
    let fail = true
    const fake = api({
      getCurrentAccount: vi.fn(async () => {
        if (fail) throw new MarketplaceApiError('down', null, null)
        return CUSTOMER
      }),
    })
    const controller = new SessionController(fake)
    controller.attachConsumer()
    await settle()
    await settle()
    expect(routeAccess(controller.getModel().state, 'customer').kind).toBe('unavailable')
    expect(headerSession(controller.getModel().state).kind).toBe('unavailable')
    expect(fake.getCurrentAccount).toHaveBeenCalledTimes(1)
    fail = false
    controller.retry()
    expect(routeAccess(controller.getModel().state, 'customer').kind).toBe('checking')
    await settle()
    expect(routeAccess(controller.getModel().state, 'customer').kind).toBe('allowed')
    expect(fake.getCurrentAccount).toHaveBeenCalledTimes(2)
  })
})

describe('sessionLost', () => {
  const lost: Array<[number, string]> = [
    [401, 'not_authenticated'],
    [403, 'wrong_role'],
    [403, 'customer_mismatch'],
    [404, 'customer_not_found'],
    [404, 'worker_not_found'],
  ]

  it('covers exactly the approved answers', () => {
    expect(SESSION_LOST_ERRORS.map((e) => [e.status, e.code])).toEqual(lost)
  })

  it.each(lost)('%i %s asks the session to verify, once', (status, code) => {
    const session = { verify: vi.fn(() => true) }
    expect(sessionLost(new MarketplaceApiError('message', status, code), session)).toBe(true)
    expect(session.verify).toHaveBeenCalledTimes(1)
  })

  const unrelated: Array<[string, unknown]> = [
    ['a request that is not found', new MarketplaceApiError('x', 404, 'service_request_not_found')],
    ['a recommendation that is not found', new MarketplaceApiError('x', 404, 'recommendation_not_found')],
    ['a forged worker ID', new MarketplaceApiError('x', 403, 'worker_mismatch')],
    ['a CSRF refusal', new MarketplaceApiError('x', 403, 'cross_origin_request')],
    ['a wrong password', new MarketplaceApiError('x', 401, 'invalid_credentials')],
    ['a right code with the wrong status', new MarketplaceApiError('x', 403, 'customer_not_found')],
    ['a right status with no code', new MarketplaceApiError('x', 401, null)],
    ['a status conflict', new MarketplaceApiError('x', 409, 'request_not_cancellable')],
    ['a validation error', new MarketplaceApiError('x', 400, 'invalid_field')],
    ['a server error', new MarketplaceApiError('x', 500, 'internal_error')],
    ['an unreachable backend', new MarketplaceApiError('x', null, null)],
    ['a plain Error carrying the code', Object.assign(new Error('not_authenticated'), { status: 401, code: 'not_authenticated' })],
    ['an abort', new DOMException('aborted', 'AbortError')],
    ['nothing', undefined],
  ]

  it.each(unrelated)('ignores %s', (_label, error) => {
    const session = { verify: vi.fn(() => true) }
    expect(sessionLost(error, session)).toBe(false)
    expect(session.verify).not.toHaveBeenCalled()
  })

  it('drives the real controller’s verification: one /auth/me however many calls report it', async () => {
    const getCurrentAccount = vi.fn(async (): Promise<SignedInAccount | null> => CUSTOMER)
    const controller = new SessionController(api({ getCurrentAccount }))
    controller.attachConsumer()
    await settle()
    expect(getCurrentAccount).toHaveBeenCalledTimes(1)

    let answer!: (account: SignedInAccount | null) => void
    getCurrentAccount.mockImplementationOnce(() => new Promise((resolve) => { answer = resolve }))
    const expired = new MarketplaceApiError('sign in to continue', 401, 'not_authenticated')
    expect(sessionLost(expired, controller)).toBe(true)
    expect(sessionLost(expired, controller)).toBe(true) // still lost, but no second check
    expect(getCurrentAccount).toHaveBeenCalledTimes(2)
    answer(null)
    await settle()
    expect(controller.getModel().state).toEqual({ status: 'anonymous' })
  })
})
