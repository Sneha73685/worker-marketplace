import { afterEach, describe, expect, it, vi } from 'vitest'
import { generateRecommendations, getCurrentAccount, listDemoWorkers, MarketplaceApiError, signIn, signOut, signUp } from './marketplace'
import { recommendationApi, searchAgain } from '../../marketplace/recommendationActions'

const WORKER = {
  id: '7c0f3a52-6d1e-5b8a-9c4d-2e1f0a9b8c7d',
  name: 'Arjun Rao',
  zone_id: 'koramangala',
  service_radius_km: 8,
  category_id: 'electrical',
  years_experience: 9,
  price: 450,
  bio: 'Demo profile (fictional development data). Rewiring.',
  verification_status: 'verified',
  availability: 'available',
  skills: ['electrical_wiring'],
}

function stubFetch(status: number, body: unknown) {
  const fetch = vi.fn(async () => new Response(JSON.stringify(body), { status }))
  vi.stubGlobal('fetch', fetch)
  return fetch
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('listDemoWorkers', () => {
  it('GETs the development endpoint and maps public profiles', async () => {
    const fetch = stubFetch(200, { count: 1, workers: [WORKER] })

    const workers = await listDemoWorkers()

    expect(fetch).toHaveBeenCalledTimes(1)
    expect(fetch.mock.calls[0]).toEqual(['/api/marketplace/dev/demo-workers', expect.objectContaining({ method: 'GET' })])
    expect(workers).toEqual([
      {
        id: WORKER.id,
        name: 'Arjun Rao',
        zoneId: 'koramangala',
        serviceRadiusKm: 8,
        categoryId: 'electrical',
        yearsExperience: 9,
        price: 450,
        bio: WORKER.bio,
        verificationStatus: 'verified',
        availability: 'available',
        skills: ['electrical_wiring'],
      },
    ])
  })

  it('never carries fields outside the public profile', async () => {
    stubFetch(200, { count: 1, workers: [{ ...WORKER, phone: '0000000001', score: 0.9 }] })

    const [worker] = await listDemoWorkers()

    expect(Object.keys(worker).sort()).toEqual(
      ['availability', 'bio', 'categoryId', 'id', 'name', 'price', 'serviceRadiusKm', 'skills', 'verificationStatus', 'yearsExperience', 'zoneId'].sort(),
    )
  })

  it('returns an empty list before the database is seeded', async () => {
    stubFetch(200, { count: 0, workers: [] })
    await expect(listDemoWorkers()).resolves.toEqual([])
  })

  it('rejects a malformed response instead of filling in defaults', async () => {
    stubFetch(200, { count: 1, workers: [{ ...WORKER, availability: 'sometimes' }] })
    await expect(listDemoWorkers()).rejects.toBeInstanceOf(MarketplaceApiError)
  })
})

describe('generateRecommendations', () => {
  const REQUEST_ID = '0f0e0d0c-0b0a-4908-8706-050403020100'
  const REQUEST = {
    id: REQUEST_ID, customer_id: 'a1b2c3d4-e5f6-4789-8abc-def012345678', description: 'Ceiling fan sparks', category_id: 'electrical',
    zone_id: 'koramangala', budget: 500, urgency: null, status: 'OPEN', requested_worker_id: null, created_at: '2026-10-10T10:00:00+00:00',
    requested_at: null, accepted_at: null, completed_at: null, cancelled_at: null,
  }
  const SET = { id: 'bbbbbbbb-0000-4000-8000-000000000002', model_version: 'stub', generated_at: '2026-10-10T10:00:00+00:00', candidate_count: 1 }
  const EMPTY_SET = { id: 'aaaaaaaa-0000-4000-8000-000000000001', model_version: 'stub', generated_at: '2026-10-10T09:00:00+00:00', candidate_count: 0 }

  async function failure(promise: Promise<unknown>): Promise<MarketplaceApiError> {
    try {
      await promise
    } catch (error) {
      expect(error).toBeInstanceOf(MarketplaceApiError)
      return error as MarketplaceApiError
    }
    throw new Error('expected a MarketplaceApiError')
  }

  it('POSTs an empty JSON object and maps a valid 201', async () => {
    const fetch = stubFetch(201, { request: REQUEST, recommendation_set: SET, workers: [{ rank: 1, worker: WORKER }] })

    const result = await generateRecommendations(REQUEST_ID)

    expect(fetch.mock.calls[0]).toEqual([
      `/api/marketplace/service-requests/${REQUEST_ID}/recommendations`,
      expect.objectContaining({ method: 'POST', body: '{}', headers: { 'Content-Type': 'application/json' } }),
    ])
    expect(result.recommendationSet.id).toBe(SET.id)
  })

  it('keeps the 201 status when the body fails validation', async () => {
    stubFetch(201, { request: REQUEST, recommendation_set: SET, workers: 'oops' })
    const error = await failure(generateRecommendations(REQUEST_ID))
    expect(error.status).toBe(201)
    expect(error.code).toBeNull()
  })

  it('keeps the 201 status when the body is not JSON', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<html>gateway</html>', { status: 201 })))
    expect((await failure(generateRecommendations(REQUEST_ID))).status).toBe(201)
  })

  it('keeps the 201 status when the body cannot be read', async () => {
    const broken = () => new ReadableStream({ start(controller) { controller.error(new Error('connection reset')) } })
    vi.stubGlobal('fetch', vi.fn(async () => new Response(broken(), { status: 201 })))
    expect((await failure(generateRecommendations(REQUEST_ID))).status).toBe(201)
  })

  it('reports definite failures with their status, and an unreachable backend as null', async () => {
    stubFetch(503, { error: 'recommender_unavailable', message: 'The recommendation system is not ready.' })
    const unavailable = await failure(generateRecommendations(REQUEST_ID))
    expect([unavailable.status, unavailable.code]).toEqual([503, 'recommender_unavailable'])

    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
    expect((await failure(generateRecommendations(REQUEST_ID))).status).toBeNull()
  })

  it('Search again over the real client: an invalid 201 is an uncertain outcome, never a connectivity failure', async () => {
    const fetch = stubFetch(201, { request: REQUEST, recommendation_set: SET, workers: 'oops' })
    const shown = {
      request: { id: REQUEST_ID } as never,
      recommendationSet: { id: EMPTY_SET.id, modelVersion: 'stub', generatedAt: EMPTY_SET.generated_at, candidateCount: 0 },
      workers: [],
    }

    const outcome = await searchAgain(recommendationApi, shown, new AbortController().signal)

    expect(outcome).toMatchObject({ kind: 'failed', uncertain: true })
    expect(outcome.kind === 'failed' && outcome.message).toMatch(/may have saved a new result.*Refresh status/)
    expect(fetch).toHaveBeenCalledTimes(1)
    expect(fetch.mock.calls[0]).toEqual([expect.stringMatching(/\/recommendations$/), expect.objectContaining({ method: 'POST' })])
  })
})


// ---------------------------------------------------------------------------
// Accounts (/api/marketplace/auth/*) — shapes from marketplace/routes.py
// ---------------------------------------------------------------------------

const ACCOUNT = { id: 'acc00000-0000-4000-8000-000000000001', role: 'customer', phone_verified: false, created_at: '2026-10-11T12:00:00.000000+00:00' }
const CUSTOMER_ME = { account: ACCOUNT, profile: { id: 'cus00000-0000-4000-8000-000000000001', name: 'Asha', zone_id: 'jayanagar' } }
const WORKER_ME = {
  account: { ...ACCOUNT, id: 'acc00000-0000-4000-8000-000000000002', role: 'worker' },
  profile: {
    id: 'wrk00000-0000-4000-8000-000000000001', name: 'Ravi', zone_id: 'jayanagar', category_id: 'plumbing',
    availability: 'available', verification_status: 'unverified',
  },
}

async function rejection(promise: Promise<unknown>): Promise<MarketplaceApiError> {
  try {
    await promise
  } catch (error) {
    expect(error).toBeInstanceOf(MarketplaceApiError)
    return error as MarketplaceApiError
  }
  throw new Error('expected a MarketplaceApiError')
}

/** The RequestInit a stubbed fetch was called with (the stub declares no parameters). */
function requestInit(fetch: { mock: { calls: unknown[][] } }, call = 0): RequestInit {
  return (fetch.mock.calls[call] as [string, RequestInit])[1]
}

function sentBody(fetch: ReturnType<typeof stubFetch>, call = 0): unknown {
  const init = requestInit(fetch, call)
  return init.body === undefined ? undefined : JSON.parse(init.body as string)
}

describe('every marketplace request', () => {
  it('sends credentials same-origin only, for business and auth calls alike', async () => {
    const fetch = stubFetch(200, { count: 0, workers: [] })
    await listDemoWorkers()
    stubFetch(200, CUSTOMER_ME)
    const auth = vi.mocked(globalThis.fetch)
    await getCurrentAccount()
    expect(requestInit(fetch)).toMatchObject({ credentials: 'same-origin' })
    expect(requestInit(auth)).toMatchObject({ credentials: 'same-origin' })
  })
})

describe('signUp', () => {
  it('POSTs exactly the customer fields and maps the signed-in customer', async () => {
    const fetch = stubFetch(201, CUSTOMER_ME)

    const result = await signUp({ role: 'customer', phone: '98000 00000', password: 'correct horse battery', name: 'Asha', zoneId: 'jayanagar' })

    expect(fetch.mock.calls[0]).toEqual([
      '/api/marketplace/auth/signup',
      expect.objectContaining({ method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' } }),
    ])
    expect(sentBody(fetch)).toEqual({ role: 'customer', phone: '98000 00000', password: 'correct horse battery', name: 'Asha', zone_id: 'jayanagar' })
    expect(result).toEqual({
      role: 'customer',
      account: { id: ACCOUNT.id, role: 'customer', phoneVerified: false, createdAt: ACCOUNT.created_at },
      profile: { id: CUSTOMER_ME.profile.id, name: 'Asha', zoneId: 'jayanagar' },
    })
  })

  it('POSTs the worker fields, optional ones only when given, and maps the signed-in worker', async () => {
    const fetch = stubFetch(201, WORKER_ME)
    const base = {
      role: 'worker' as const, phone: '9811111111', password: 'correct horse battery', name: 'Ravi', zoneId: 'jayanagar',
      serviceRadiusKm: 8, categoryId: 'plumbing', yearsExperience: 6, price: 400,
    }

    const result = await signUp(base)
    await signUp({ ...base, bio: null, skills: ['plumbing_leak_repair'], availability: 'unavailable' })

    expect(sentBody(fetch, 0)).toEqual({
      role: 'worker', phone: '9811111111', password: 'correct horse battery', name: 'Ravi', zone_id: 'jayanagar',
      service_radius_km: 8, category_id: 'plumbing', years_experience: 6, price: 400,
    })
    expect(sentBody(fetch, 1)).toMatchObject({ bio: null, skills: ['plumbing_leak_repair'], availability: 'unavailable' })
    expect(result).toEqual({
      role: 'worker',
      account: { id: WORKER_ME.account.id, role: 'worker', phoneVerified: false, createdAt: ACCOUNT.created_at },
      profile: {
        id: WORKER_ME.profile.id, name: 'Ravi', zoneId: 'jayanagar', categoryId: 'plumbing',
        availability: 'available', verificationStatus: 'unverified',
      },
    })
  })

  it('keeps the status and code of a refused signup, without echoing the password', async () => {
    stubFetch(409, { error: 'phone_already_registered', message: 'this phone number is already registered' })
    const conflict = await rejection(signUp({ role: 'customer', phone: '9800000000', password: 'correct horse battery', name: 'Asha', zoneId: 'jayanagar' }))
    expect([conflict.status, conflict.code, conflict.message]).toEqual([409, 'phone_already_registered', 'this phone number is already registered'])
    expect(conflict.message).not.toContain('correct horse battery')

    stubFetch(400, { error: 'invalid_field', message: 'password must be 12 to 128 characters' })
    const invalid = await rejection(signUp({ role: 'customer', phone: '9800000000', password: 'short', name: 'Asha', zoneId: 'jayanagar' }))
    expect([invalid.status, invalid.code]).toEqual([400, 'invalid_field'])
  })
})

describe('signIn', () => {
  it('POSTs the phone and password and maps the account', async () => {
    const fetch = stubFetch(200, WORKER_ME)

    const result = await signIn('9811111111', 'correct horse battery')

    expect(fetch.mock.calls[0]).toEqual(['/api/marketplace/auth/login', expect.objectContaining({ method: 'POST', credentials: 'same-origin' })])
    expect(sentBody(fetch)).toEqual({ phone: '9811111111', password: 'correct horse battery' })
    expect(result.role).toBe('worker')
    expect(result.profile.id).toBe(WORKER_ME.profile.id)
  })

  it('throws the generic 401 with its code', async () => {
    stubFetch(401, { error: 'invalid_credentials', message: 'the phone number or password is incorrect' })
    const error = await rejection(signIn('9811111111', 'wrong password!'))
    expect([error.status, error.code]).toEqual([401, 'invalid_credentials'])
    expect(error.message).not.toContain('wrong password!')
  })
})

describe('signOut', () => {
  it('POSTs an empty JSON object and accepts {"signed_out": true}', async () => {
    const fetch = stubFetch(200, { signed_out: true })

    await expect(signOut()).resolves.toBeUndefined()

    expect(fetch.mock.calls[0]).toEqual([
      '/api/marketplace/auth/logout',
      expect.objectContaining({ method: 'POST', body: '{}', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' } }),
    ])
  })

  it('reports a failed server-side sign-out', async () => {
    stubFetch(500, { error: 'internal_error', message: 'an unexpected server error occurred' })
    const error = await rejection(signOut())
    expect([error.status, error.code]).toEqual([500, 'internal_error'])
  })

  it.each([{ signed_out: false }, {}, { signed_out: true, extra: 1 }, { signed_out: 'true' }])('rejects an unexpected body %j', async (body) => {
    stubFetch(200, body)
    expect((await rejection(signOut())).status).toBeNull() // a shape error, as for every mapped response
  })
})

describe('getCurrentAccount', () => {
  it('GETs /auth/me and maps a customer or a worker', async () => {
    const fetch = stubFetch(200, CUSTOMER_ME)
    const customer = await getCurrentAccount()
    expect(fetch.mock.calls[0]).toEqual(['/api/marketplace/auth/me', expect.objectContaining({ method: 'GET', credentials: 'same-origin' })])
    expect(requestInit(fetch).body).toBeUndefined()
    expect(customer?.role).toBe('customer')

    stubFetch(200, WORKER_ME)
    expect((await getCurrentAccount())?.role).toBe('worker')
  })

  it('is null for exactly the 401 not_authenticated answer', async () => {
    stubFetch(401, { error: 'not_authenticated', message: 'sign in to continue' })
    await expect(getCurrentAccount()).resolves.toBeNull()
  })

  it.each([
    [401, { error: 'invalid_credentials', message: 'x' }],
    [401, { message: 'no code' }],
    [403, { error: 'not_authenticated', message: 'wrong status' }],
    [403, { error: 'wrong_role', message: 'x' }],
    [500, { error: 'internal_error', message: 'an unexpected server error occurred' }],
    [503, { error: 'demo_unavailable', message: 'x' }],
  ])('throws for any other failure (%i %j)', async (status, body) => {
    stubFetch(status, body)
    const error = await rejection(getCurrentAccount())
    expect(error.status).toBe(status)
  })

  it('throws when the backend cannot be reached, which is not "signed out"', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
    expect((await rejection(getCurrentAccount())).status).toBeNull()
  })

  it('rethrows an abort instead of reporting anyone as signed out', async () => {
    const controller = new AbortController()
    vi.stubGlobal('fetch', vi.fn(async () => { controller.abort(); throw new DOMException('aborted', 'AbortError') }))
    await expect(getCurrentAccount(controller.signal)).rejects.toThrow('aborted')
  })
})

describe('account response validation', () => {
  const malformed: Array<[string, unknown]> = [
    ['an unknown role', { ...CUSTOMER_ME, account: { ...ACCOUNT, role: 'admin' } }],
    ['a capitalized role', { ...CUSTOMER_ME, account: { ...ACCOUNT, role: 'Customer' } }],
    ['a missing account', { profile: CUSTOMER_ME.profile }],
    ['an extra top-level field', { ...CUSTOMER_ME, token: 'x' }],
    ['a non-boolean phone_verified', { ...CUSTOMER_ME, account: { ...ACCOUNT, phone_verified: 'false' } }],
    ['an extra account field', { ...CUSTOMER_ME, account: { ...ACCOUNT, password_hash: 'scrypt:...' } }],
    ['a phone in the profile', { ...CUSTOMER_ME, profile: { ...CUSTOMER_ME.profile, phone: '9800000000' } }],
    ['a missing profile field', { ...CUSTOMER_ME, profile: { id: 'x', name: 'Asha' } }],
    ['a worker profile for a customer', { account: ACCOUNT, profile: WORKER_ME.profile }],
    ['a customer profile for a worker', { account: WORKER_ME.account, profile: CUSTOMER_ME.profile }],
    ['an unknown availability', { ...WORKER_ME, profile: { ...WORKER_ME.profile, availability: 'sometimes' } }],
    ['an unknown verification status', { ...WORKER_ME, profile: { ...WORKER_ME.profile, verification_status: 'pending' } }],
    ['a non-string id', { ...CUSTOMER_ME, profile: { ...CUSTOMER_ME.profile, id: 7 } }],
    ['a null profile', { account: ACCOUNT, profile: null }],
    ['an array', [CUSTOMER_ME]],
  ]

  it.each(malformed)('rejects %s from every auth endpoint', async (_label, body) => {
    for (const call of [
      () => getCurrentAccount(),
      () => signIn('9800000000', 'correct horse battery'),
      () => signUp({ role: 'customer', phone: '9800000000', password: 'correct horse battery', name: 'Asha', zoneId: 'jayanagar' }),
    ]) {
      stubFetch(200, body)
      const error = await rejection(call())
      expect(error.status).toBeNull() // a shape error, not an HTTP status
    }
  })
})
