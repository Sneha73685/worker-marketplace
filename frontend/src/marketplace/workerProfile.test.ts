import { afterEach, describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { SignedInAccount, WorkerProfile, WorkerProfileChanges } from '../lib/types'
import { SessionController } from './session'
import type { SessionApi } from './session'
import {
  bindWorkerProfile,
  editedFields,
  loadFailureMessage,
  loadProfile,
  profileChanges,
  profileForm,
  refreshSessionProfile,
  saveFailure,
  saveProfile,
  WORKER_PROFILE_API,
} from './workerProfile'
import type { ProfileForm, WorkerProfileApi, WorkerProfileCalls } from './workerProfile'
import profileSource from './WorkerProfileView.tsx?raw'
import inboxSource from './WorkerInboxView.tsx?raw'
import routerSource from '../app/router.tsx?raw'
import stagesSource from '../app/stages.ts?raw'

const WORKER_ID = '7c0f3a52-6d1e-4b8a-9c4d-2e1f0a9b8c7d'
const OTHER_WORKER_ID = '8d1f4b63-7e2f-4c9b-8d5e-3f2a1b0c9d8e'

function worker(accountId: string, workerId: string, name: string): SignedInAccount {
  return {
    role: 'worker',
    account: { id: accountId, role: 'worker', phoneVerified: false, createdAt: '2026-10-01T08:00:00.000000+00:00' },
    profile: { id: workerId, name, zoneId: 'koramangala', categoryId: 'electrical', availability: 'available', verificationStatus: 'unverified' },
  }
}
const ARJUN = worker('acc-arjun', WORKER_ID, 'Arjun Rao')
const MEENA = worker('acc-meena', OTHER_WORKER_ID, 'Meena')
const CUSTOMER: SignedInAccount = {
  role: 'customer',
  account: { id: 'acc-asha', role: 'customer', phoneVerified: false, createdAt: '2026-10-01T08:00:00.000000+00:00' },
  profile: { id: 'cus-asha', name: 'Asha', zoneId: 'jayanagar' },
}

const PROFILE: WorkerProfile = {
  id: WORKER_ID,
  name: 'Arjun Rao',
  phone: '98000 00001',
  zoneId: 'koramangala',
  serviceRadiusKm: 8,
  categoryId: 'electrical',
  yearsExperience: 9,
  price: 450,
  bio: 'Rewiring and fans.',
  verificationStatus: 'verified',
  availability: 'available',
  skills: ['electrical_wiring'],
  createdAt: '2026-10-01T08:00:00+00:00',
}

const CHOICES = { zoneIds: ['koramangala', 'jayanagar', 'indiranagar'], categoryIds: ['electrical', 'plumbing'] }
const EDITABLE_KEYS = ['name', 'phone', 'zoneId', 'categoryId', 'serviceRadiusKm', 'yearsExperience', 'price', 'bio']

const signal = () => new AbortController().signal
const session = () => ({ verify: vi.fn(() => true) })

function edit(changes: Partial<ProfileForm>, profile: WorkerProfile = PROFILE): ProfileForm {
  return { ...profileForm(profile), ...changes }
}

function changesFor(changes: Partial<ProfileForm>, profile: WorkerProfile = PROFILE): WorkerProfileChanges {
  const result = profileChanges(profile, edit(changes, profile), CHOICES)
  if (!result.ok) throw new Error(`unexpected errors: ${JSON.stringify(result.errors)}`)
  return result.value
}

function fakeCalls(overrides: Partial<WorkerProfileCalls> = {}): WorkerProfileCalls {
  return { workerId: WORKER_ID, accountId: 'acc-arjun', load: vi.fn(async () => PROFILE), save: vi.fn(async () => PROFILE), ...overrides }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

describe('bindWorkerProfile', () => {
  it('always uses the signed-in worker’s own ID, for reads and saves', async () => {
    const api = { get: vi.fn(async () => PROFILE), update: vi.fn(async () => PROFILE) } satisfies WorkerProfileApi
    const calls = bindWorkerProfile(ARJUN, api)
    expect([calls.workerId, calls.accountId]).toEqual([WORKER_ID, 'acc-arjun'])
    const s = signal()
    await calls.load(s)
    await calls.save({ price: 500 }, s)
    expect(api.get).toHaveBeenCalledWith(WORKER_ID, s)
    expect(api.update).toHaveBeenCalledWith(WORKER_ID, { price: 500 }, s)
  })

  it('another account gets its own binding, never the previous worker’s ID', async () => {
    const api = { get: vi.fn(async () => PROFILE), update: vi.fn(async () => PROFILE) } satisfies WorkerProfileApi
    await bindWorkerProfile(ARJUN, api).load(signal())
    await bindWorkerProfile(MEENA, api).load(signal())
    expect(api.get.mock.calls.map((c) => (c as unknown[])[0])).toEqual([WORKER_ID, OTHER_WORKER_ID])
  })

  it('a customer has no worker profile', () => {
    expect(() => bindWorkerProfile(CUSTOMER)).toThrow('Only a signed-in worker')
  })
})

// ---------------------------------------------------------------------------
// Only changed fields
// ---------------------------------------------------------------------------

describe('profileChanges — only what the worker changed', () => {
  it('an untouched form changes nothing', () => {
    expect(editedFields(PROFILE, profileForm(PROFILE))).toEqual([])
    expect(changesFor({})).toEqual({})
  })

  it.each([
    [{ name: 'Arjun R' }, { name: 'Arjun R' }],
    [{ phone: '+91 98000-00002' }, { phone: '+91 98000-00002' }],
    [{ zoneId: 'jayanagar' }, { zoneId: 'jayanagar' }],
    [{ categoryId: 'plumbing' }, { categoryId: 'plumbing' }],
    [{ serviceRadiusKm: '12.5' }, { serviceRadiusKm: 12.5 }],
    [{ yearsExperience: '10' }, { yearsExperience: 10 }],
    [{ price: '500' }, { price: 500 }],
    [{ bio: 'Fans, wiring, inverters.' }, { bio: 'Fans, wiring, inverters.' }],
  ] as Array<[Partial<ProfileForm>, WorkerProfileChanges]>)('editing %o sends exactly %o', (form, expected) => {
    expect(changesFor(form)).toEqual(expected)
  })

  it('several edits send exactly those fields', () => {
    expect(changesFor({ price: '600', bio: '' })).toEqual({ price: 600, bio: null })
  })

  it('an edit that comes back to the stored value is not sent', () => {
    expect(changesFor({ serviceRadiusKm: '8.0', yearsExperience: '09', price: ' 450 ', name: ' Arjun Rao ', bio: 'Rewiring and fans. ' })).toEqual({})
  })

  it('follows signup’s conventions: name and bio trimmed, the phone as typed', () => {
    expect(changesFor({ name: '  Arjun K  ' })).toEqual({ name: 'Arjun K' })
    expect(changesFor({ bio: '  Inverters.  ' })).toEqual({ bio: 'Inverters.' })
    expect(changesFor({ phone: ' 98000-00003 ' })).toEqual({ phone: ' 98000-00003 ' })
  })

  it('a bio cleared to blank is sent as null; an absent bio left blank is not sent', () => {
    expect(changesFor({ bio: '   ' })).toEqual({ bio: null })
    expect(changesFor({}, { ...PROFILE, bio: null })).toEqual({})
    expect(changesFor({ bio: ' ' }, { ...PROFILE, bio: null })).toEqual({})
  })

  it('a stored value is never re-sent or re-checked when untouched (even one the client’s rules wouldn’t accept)', () => {
    const odd = { ...PROFILE, name: 'Arjun Rao ', zoneId: 'retired_zone', phone: '9800000001' }
    expect(changesFor({}, odd)).toEqual({})
    expect(changesFor({ price: '500' }, odd)).toEqual({ price: 500 })
  })

  it.each([
    ['name', { name: '   ' }],
    ['phone', { phone: '12345' }],
    ['zoneId', { zoneId: 'atlantis' }],
    ['categoryId', { categoryId: 'astrology' }],
    ['serviceRadiusKm', { serviceRadiusKm: '0' }],
    ['serviceRadiusKm', { serviceRadiusKm: '51' }],
    ['yearsExperience', { yearsExperience: '2.5' }],
    ['yearsExperience', { yearsExperience: '61' }],
    ['price', { price: '0' }],
    ['price', { price: '100001' }],
    ['bio', { bio: 'x'.repeat(1001) }],
  ] as Array<[string, Partial<ProfileForm>]>)('refuses an invalid %s before anything is sent', (field, form) => {
    const result = profileChanges(PROFILE, edit(form), CHOICES)
    expect(result.ok).toBe(false)
    if (!result.ok) expect(Object.keys(result.errors)).toEqual([field])
  })

  it('never produces a read-only or out-of-scope field', () => {
    const everything = changesFor({
      name: 'A', phone: '9800000009', zoneId: 'jayanagar', categoryId: 'plumbing', serviceRadiusKm: '3', yearsExperience: '1', price: '2', bio: 'b',
    })
    expect(Object.keys(everything).sort()).toEqual([...EDITABLE_KEYS].sort())
    for (const key of ['id', 'createdAt', 'verificationStatus', 'skills', 'availability']) expect(everything).not.toHaveProperty(key)
  })
})

describe('the PATCH on the wire (real API client)', () => {
  it('carries only the changed fields, as API names, to the signed-in worker’s own profile', async () => {
    const fetch = vi.fn(async () => new Response(JSON.stringify({
      id: WORKER_ID, name: 'Arjun Rao', phone: '98000 00001', zone_id: 'koramangala', service_radius_km: 8, category_id: 'electrical',
      years_experience: 9, price: 600, bio: null, verification_status: 'verified', availability: 'available', skills: ['electrical_wiring'],
      created_at: '2026-10-01T08:00:00+00:00',
    }), { status: 200 }))
    vi.stubGlobal('fetch', fetch)
    const calls = bindWorkerProfile(ARJUN, WORKER_PROFILE_API)
    const saved = await calls.save(changesFor({ price: '600', bio: '' }), signal())
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toBe(`/api/marketplace/workers/${WORKER_ID}`)
    expect(init.method).toBe('PATCH')
    expect(JSON.parse(init.body as string)).toEqual({ price: 600, bio: null })
    expect(saved).toMatchObject({ price: 600, bio: null })
  })
})

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

describe('loadProfile', () => {
  it('ready with the backend’s profile', async () => {
    expect(await loadProfile(fakeCalls(), session(), signal())).toEqual({ kind: 'ready', profile: PROFILE })
  })

  it.each([
    [401, 'not_authenticated'],
    [403, 'wrong_role'],
    [404, 'worker_not_found'],
  ])('a lost session (%i %s) verifies once, shows no profile, and is not retried', async (status, code) => {
    const s = session()
    const calls = fakeCalls({ load: vi.fn(async () => { throw new MarketplaceApiError('x', status, code) }) })
    expect(await loadProfile(calls, s, signal())).toEqual({ kind: 'session-lost' })
    expect(s.verify).toHaveBeenCalledTimes(1)
    expect(calls.load).toHaveBeenCalledTimes(1)
  })

  it('403 worker_mismatch is not a lost session', async () => {
    const s = session()
    const calls = fakeCalls({ load: vi.fn(async () => { throw new MarketplaceApiError('x', 403, 'worker_mismatch') }) })
    expect(await loadProfile(calls, s, signal())).toMatchObject({ kind: 'failed' })
    expect(s.verify).not.toHaveBeenCalled()
  })

  it('other failures are fixed words, never the server’s message', async () => {
    const echoed = 'no worker with id "<b>x</b>"'
    const calls = fakeCalls({ load: vi.fn(async () => { throw new MarketplaceApiError(echoed, 500, 'internal_error') }) })
    const outcome = await loadProfile(calls, session(), signal())
    expect(outcome).toEqual({ kind: 'failed', message: 'The marketplace couldn’t load your profile right now (error 500). Please try again.' })
    expect(loadFailureMessage(new MarketplaceApiError(echoed, null, null))).toContain('Check your connection')
  })

  it('an aborted load (left the page, or a newer load) is never applied', async () => {
    const controller = new AbortController()
    const calls = fakeCalls({
      load: vi.fn(async () => {
        controller.abort()
        return PROFILE
      }),
    })
    expect(await loadProfile(calls, session(), controller.signal)).toBeNull()
    const s = session()
    const failing = fakeCalls({
      load: vi.fn(async () => {
        controller.abort()
        throw new MarketplaceApiError('x', 401, 'not_authenticated')
      }),
    })
    expect(await loadProfile(failing, s, controller.signal)).toBeNull()
    expect(s.verify).not.toHaveBeenCalled()
  })
})

// ---------------------------------------------------------------------------
// Saving
// ---------------------------------------------------------------------------

describe('saveProfile', () => {
  it('saved: the backend’s own record of the profile, from one PATCH', async () => {
    const updated = { ...PROFILE, price: 600 }
    const calls = fakeCalls({ save: vi.fn(async () => updated) })
    expect(await saveProfile(calls, { price: 600 }, session(), signal())).toEqual({ kind: 'saved', profile: updated })
    expect(calls.save).toHaveBeenCalledTimes(1)
  })

  it.each([
    [401, 'not_authenticated'],
    [403, 'wrong_role'],
    [404, 'worker_not_found'],
  ])('a lost session (%i %s) verifies once and is never retried', async (status, code) => {
    const s = session()
    const calls = fakeCalls({ save: vi.fn(async () => { throw new MarketplaceApiError('x', status, code) }) })
    expect(await saveProfile(calls, { price: 600 }, s, signal())).toEqual({ kind: 'session-lost' })
    expect(s.verify).toHaveBeenCalledTimes(1)
    expect(calls.save).toHaveBeenCalledTimes(1)
  })

  it('any other failure is classified and never retried', async () => {
    const s = session()
    const calls = fakeCalls({ save: vi.fn(async () => { throw new MarketplaceApiError('price must be an integer from 1 to 100000, got 0', 400, 'invalid_field') }) })
    expect(await saveProfile(calls, { price: 0 }, s, signal())).toEqual({
      kind: 'failed', failure: { kind: 'field', field: 'price', message: 'The marketplace didn’t accept this. Check it and try again.' },
    })
    expect(s.verify).not.toHaveBeenCalled()
    expect(calls.save).toHaveBeenCalledTimes(1)
  })

  it('an aborted save (the page went away) reports nothing', async () => {
    const controller = new AbortController()
    const calls = fakeCalls({
      save: vi.fn(async () => {
        controller.abort()
        return PROFILE
      }),
    })
    expect(await saveProfile(calls, { price: 600 }, session(), controller.signal)).toBeNull()
  })
})

describe('saveFailure — backend errors in fixed words', () => {
  it.each([
    ['name must be a non-empty string', 'name'],
    ['phone must be 10-15 digits (optional leading +), got \'1\'', 'phone'],
    ["zone_id 'x' is not a zone in config/zones.yaml", 'zoneId'],
    ["category_id 'x' is not a category in config/taxonomy.yaml", 'categoryId'],
    ['service_radius_km must be a number above 0 and at most 50, got 0', 'serviceRadiusKm'],
    ['years_experience must be an integer from 0 to 60, got 99', 'yearsExperience'],
    ['price must be an integer from 1 to 100000, got 0', 'price'],
    ['bio must be at most 1000 characters', 'bio'],
  ])('400 invalid_field “%s” marks the %s field, without echoing it', (message, field) => {
    const failure = saveFailure(new MarketplaceApiError(message, 400, 'invalid_field'))
    expect(failure).toEqual({ kind: 'field', field, message: 'The marketplace didn’t accept this. Check it and try again.' })
    expect(JSON.stringify(failure)).not.toContain('got')
  })

  it('distinguishes field errors from general refusals and from unknown outcomes', () => {
    expect(saveFailure(new MarketplaceApiError('skills must be a list', 400, 'invalid_field'))).toMatchObject({ kind: 'general' })
    expect(saveFailure(new MarketplaceApiError('x', 400, 'empty_update'))).toMatchObject({ kind: 'general' })
    expect(saveFailure(new MarketplaceApiError('x', 400, 'read_only_field'))).toMatchObject({ kind: 'general' })
    expect(saveFailure(new MarketplaceApiError('x', 403, 'cross_origin_request'))).toMatchObject({ kind: 'general' })
    expect(saveFailure(new MarketplaceApiError('x', 403, 'loopback_only'))).toMatchObject({ kind: 'general' })
    expect(saveFailure(new MarketplaceApiError('x', 413, 'request_too_large'))).toMatchObject({ kind: 'general' })
    // Not provably unsaved: the outcome is unknown, never reported as "nothing was saved".
    for (const error of [new MarketplaceApiError('x', null, null), new MarketplaceApiError('x', 200, null), new MarketplaceApiError('x', 500, 'internal_error'), new MarketplaceApiError('x', 502, null), new Error('boom')]) {
      const failure = saveFailure(error)
      expect(failure.kind).toBe('uncertain')
      expect(failure.message).not.toMatch(/nothing was saved/)
      expect(failure.message).toMatch(/Reload your profile/)
    }
  })
})

// ---------------------------------------------------------------------------
// The header refresh after a save: a separate outcome
// ---------------------------------------------------------------------------

describe('refreshSessionProfile', () => {
  it('maps the session check: only a confirmation counts as refreshed', async () => {
    for (const [check, expected] of [['confirmed', 'refreshed'], ['unknown', 'not-refreshed'], ['not-this-account', 'not-refreshed']] as const) {
      const confirmAccount = vi.fn(async () => check)
      expect(await refreshSessionProfile({ confirmAccount }, 'acc-arjun', signal())).toBe(expected)
      expect(confirmAccount).toHaveBeenCalledWith('acc-arjun', expect.any(AbortSignal))
    }
  })

  it('a check that throws is not-refreshed; an aborted one reports nothing', async () => {
    expect(await refreshSessionProfile({ confirmAccount: async () => { throw new Error('x') } }, 'acc-arjun', signal())).toBe('not-refreshed')
    const controller = new AbortController()
    controller.abort()
    expect(await refreshSessionProfile({ confirmAccount: async () => 'confirmed' }, 'acc-arjun', controller.signal)).toBeNull()
  })

  function sessionApi(me: () => Promise<SignedInAccount | null>): SessionApi {
    return { getCurrentAccount: vi.fn(me), signIn: vi.fn(), signUp: vi.fn(), signOut: vi.fn() }
  }

  it('with the real controller: a save, then a refresh that shows the new name in the shared session', async () => {
    let name = 'Arjun Rao'
    const api = sessionApi(async () => worker('acc-arjun', WORKER_ID, name))
    const controller = new SessionController(api)
    controller.attachConsumer()
    await new Promise((resolve) => setTimeout(resolve, 0))
    const saved = await saveProfile(fakeCalls({ save: vi.fn(async () => ({ ...PROFILE, name: 'Arjun K' })) }), { name: 'Arjun K' }, controller, signal())
    expect(saved).toMatchObject({ kind: 'saved', profile: { name: 'Arjun K' } })
    name = 'Arjun K'
    expect(await refreshSessionProfile(controller, 'acc-arjun', signal())).toBe('refreshed')
    const state = controller.getModel().state
    expect(state.status === 'authenticated' && state.account.profile.name).toBe('Arjun K')
  })

  it('with the real controller: a saved profile stays saved when the refresh fails', async () => {
    let failing = false
    const api = sessionApi(async () => {
      if (failing) throw new MarketplaceApiError('x', 503, null)
      return ARJUN
    })
    const controller = new SessionController(api)
    controller.attachConsumer()
    await new Promise((resolve) => setTimeout(resolve, 0))
    const saved = await saveProfile(fakeCalls({ save: vi.fn(async () => ({ ...PROFILE, name: 'Arjun K' })) }), { name: 'Arjun K' }, controller, signal())
    failing = true
    const header = await refreshSessionProfile(controller, 'acc-arjun', signal())
    expect(saved).toMatchObject({ kind: 'saved' })
    expect(header).toBe('not-refreshed')
    expect(controller.getModel().state).toEqual({ status: 'authenticated', account: ARJUN }) // still signed in, old name
  })
})

// ---------------------------------------------------------------------------
// The page, its route and its link (source-level: the tests run without a DOM)
// ---------------------------------------------------------------------------

describe('Your profile page wiring', () => {
  it('is a worker-only route at /marketplace/worker-profile, keyed by account', () => {
    expect(stagesSource).toContain("path: '/marketplace/worker-profile'")
    expect(routerSource).toMatch(
      /path=\{WORKER_PROFILE\.path\.slice\(1\)\}\s*element=\{\s*<RequireRole role="worker" title="Your profile">\s*\{\(account\) => <WorkerProfileView key=\{account\.account\.id\} account=\{account\} \/>\}/,
    )
  })

  it('is linked from the worker inbox, and links back to it', () => {
    expect(inboxSource).toMatch(/<Link to=\{WORKER_PROFILE\.path\}[^>]*>\s*Your profile/)
    expect(profileSource).toMatch(/<Link to=\{WORKER_INBOX\.path\}[^>]*>\s*Your inbox/)
  })

  it('takes its identity from the session only, never from the URL', () => {
    expect(profileSource).toContain('bindWorkerProfile(account)')
    for (const forbidden of ['useParams', 'useSearchParams', 'useLocation']) expect(profileSource).not.toContain(forbidden)
  })

  it('the details form edits only its eight fields: no skills, availability or verification status control', () => {
    expect(profileSource).not.toMatch(/update\('(skills|availability|verificationStatus)'/)
    expect(profileSource.match(/onChange=/g)).toHaveLength(8) // the eight editable fields only (availability is its own button)
    expect(profileSource).not.toMatch(/verificationStatus:|skills:/)
  })

  it('every save (details or availability) is guarded against duplicates, once, and never retried', () => {
    expect(profileSource.match(/await saveProfile\(/g)).toHaveLength(2)
    expect(profileSource).toMatch(/async function submit[\s\S]*?if \(savingRef\.current \|\| load\.status !== 'ready' \|\| !form\) return/)
    expect(profileSource).toMatch(/async function switchAvailability[\s\S]*?if \(savingRef\.current \|\| load\.status !== 'ready'\) return/)
    expect(profileSource).toContain('const busy = saving || switching')
    expect(profileSource).toContain('disabled={busy}')
  })

  it('shows the saved profile first, then refreshes the session as a separate outcome', () => {
    const saved = profileSource.slice(profileSource.indexOf("case 'saved': {"))
    expect(saved.indexOf("setLoad({ status: 'ready', profile: outcome.profile })")).toBeLessThan(saved.indexOf('await refreshHeader()'))
    expect(saved).toContain("setNotice({ kind: 'saved', header: 'checking' })")
    const refresh = profileSource.slice(profileSource.indexOf('async function refreshHeader()'))
    expect(refresh).toContain('const header = await refreshSessionProfile(session, calls.accountId, check.signal)')
    expect(refresh).toMatch(/if \(!header\) return/)
    expect(refresh).toContain("n?.kind === 'saved' && n.header === 'checking' ? { kind: 'saved', header } : n")
  })

  it('a lost session while loading clears the profile from the page', () => {
    expect(profileSource).toMatch(/case 'session-lost':\s*setLoad\(\{ status: 'session-lost' \}\)\s*setForm\(null\)/)
  })

  it('aborts loads and the header check when the page goes away', () => {
    expect(profileSource).toMatch(/controllerRef\.current\?\.abort\(\)\s*headerCheckRef\.current\?\.abort\(\)/)
    expect(profileSource).toMatch(/const outcome = await loadProfile\(calls, session, controller\.signal\)\s*if \(!outcome\) return/)
  })
})
