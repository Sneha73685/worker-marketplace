import { afterEach, describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { SignedInAccount, WorkerProfile } from '../lib/types'
import { SessionController } from './session'
import type { SessionApi } from './session'
import {
  AVAILABILITY_SCOPE,
  AVAILABILITY_TEXT,
  AVAILABILITY_VALUES,
  availabilityChanges,
  availabilityStatus,
  bindWorkerProfile,
  editedFields,
  INBOX_AVAILABILITY_TEXT,
  isAvailability,
  profileChanges,
  profileForm,
  rebaseForm,
  refreshSessionProfile,
  saveFailure,
  saveProfile,
  WORKER_PROFILE_API,
} from './workerProfile'
import type { WorkerProfileCalls } from './workerProfile'
import profileSource from './WorkerProfileView.tsx?raw'
import inboxSource from './WorkerInboxView.tsx?raw'

/**
 * Availability (Marketplace M7 Phase 4): exactly "available" or
 * "unavailable", changed by the signed-in worker through the existing
 * worker-profile PATCH — never with anything else in the body — and shown
 * on the profile page and the inbox. It affects new recommendations and new
 * requests only (backend: marketplace/recommender.py candidate filter,
 * db.request_worker); existing assignments and stored recommendation sets
 * are untouched.
 */

const WORKER_ID = '7c0f3a52-6d1e-4b8a-9c4d-2e1f0a9b8c7d'

function worker(availability: 'available' | 'unavailable', name = 'Arjun Rao'): SignedInAccount {
  return {
    role: 'worker',
    account: { id: 'acc-arjun', role: 'worker', phoneVerified: false, createdAt: '2026-10-01T08:00:00.000000+00:00' },
    profile: { id: WORKER_ID, name, zoneId: 'koramangala', categoryId: 'electrical', availability, verificationStatus: 'unverified' },
  }
}

const PROFILE: WorkerProfile = {
  id: WORKER_ID, name: 'Arjun Rao', phone: '98000 00001', zoneId: 'koramangala', serviceRadiusKm: 8, categoryId: 'electrical',
  yearsExperience: 9, price: 450, bio: 'Rewiring and fans.', verificationStatus: 'verified', availability: 'available',
  skills: ['electrical_wiring'], createdAt: '2026-10-01T08:00:00+00:00',
}
const UNAVAILABLE: WorkerProfile = { ...PROFILE, availability: 'unavailable' }

const signal = () => new AbortController().signal
const session = () => ({ verify: vi.fn(() => true) })

function fakeCalls(save: WorkerProfileCalls['save']): WorkerProfileCalls & { save: ReturnType<typeof vi.fn> } {
  return { workerId: WORKER_ID, accountId: 'acc-arjun', load: vi.fn(async () => PROFILE), save: vi.fn(save) }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

// ---------------------------------------------------------------------------
// The two values
// ---------------------------------------------------------------------------

describe('availability values', () => {
  it('are exactly "available" and "unavailable"', () => {
    expect(AVAILABILITY_VALUES).toEqual(['available', 'unavailable'])
    expect(AVAILABILITY_VALUES.filter(isAvailability)).toEqual(['available', 'unavailable'])
  })

  it.each([['busy'], ['Available'], ['UNAVAILABLE'], [''], [null], [undefined], [true], [1], [['available']]])('refuses %j', (value) => {
    expect(isAvailability(value)).toBe(false)
    expect(availabilityChanges(PROFILE, value)).toBeNull()
  })
})

// ---------------------------------------------------------------------------
// The PATCH: availability and nothing else
// ---------------------------------------------------------------------------

describe('availabilityChanges', () => {
  it('a switch is exactly { availability }', () => {
    expect(availabilityChanges(PROFILE, 'unavailable')).toEqual({ availability: 'unavailable' })
    expect(availabilityChanges(UNAVAILABLE, 'available')).toEqual({ availability: 'available' })
  })

  it('switching to the current value changes nothing', () => {
    expect(availabilityChanges(PROFILE, 'available')).toEqual({})
  })

  it('is built from the profile alone: unsaved details edits can’t reach it', () => {
    // The page passes only the profile and the chosen value — there is no form parameter to leak from.
    expect(availabilityChanges.length).toBe(2)
    expect(profileSource).toMatch(/const changes = availabilityChanges\(before, next\)/)
    const switchBody = profileSource.slice(profileSource.indexOf('async function switchAvailability'), profileSource.indexOf('/** The id and ARIA wiring'))
    expect(switchBody).not.toMatch(/profileChanges\(|\bform\b(?!\))/)
  })

  it('the details form never sends availability', () => {
    const result = profileChanges(UNAVAILABLE, { ...profileForm(UNAVAILABLE), price: '600' }, { zoneIds: ['koramangala'], categoryIds: ['electrical'] })
    expect(result).toEqual({ ok: true, value: { price: 600 } })
  })

  it('on the wire (real API client): only { "availability": … } to the worker’s own profile', async () => {
    const fetch = vi.fn(async () => new Response(JSON.stringify({
      id: WORKER_ID, name: 'Arjun Rao', phone: '98000 00001', zone_id: 'koramangala', service_radius_km: 8, category_id: 'electrical',
      years_experience: 9, price: 450, bio: 'Rewiring and fans.', verification_status: 'verified', availability: 'unavailable',
      skills: ['electrical_wiring'], created_at: '2026-10-01T08:00:00+00:00',
    }), { status: 200 }))
    vi.stubGlobal('fetch', fetch)
    const saved = await bindWorkerProfile(worker('available'), WORKER_PROFILE_API).save(availabilityChanges(PROFILE, 'unavailable')!, signal())
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toBe(`/api/marketplace/workers/${WORKER_ID}`)
    expect(init.method).toBe('PATCH')
    expect(init.body).toBe('{"availability":"unavailable"}')
    expect(saved.availability).toBe('unavailable')
  })

  it('a response with an unknown availability is refused, never shown', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({
      id: WORKER_ID, name: 'Arjun Rao', phone: '98000 00001', zone_id: 'koramangala', service_radius_km: 8, category_id: 'electrical',
      years_experience: 9, price: 450, bio: null, verification_status: 'verified', availability: 'busy', skills: [], created_at: '2026-10-01T08:00:00+00:00',
    }), { status: 200 })))
    await expect(bindWorkerProfile(worker('available'), WORKER_PROFILE_API).save({ availability: 'unavailable' }, signal())).rejects.toMatchObject({ status: 200 })
  })
})

describe('rebaseForm — unsaved details edits survive an availability save', () => {
  it('keeps edited fields, and takes the saved record for untouched ones', () => {
    const form = { ...profileForm(PROFILE), price: '600' }
    const after = { ...UNAVAILABLE, name: 'Arjun K' } // e.g. renamed in another tab meanwhile
    const rebased = rebaseForm(PROFILE, after, form)
    expect(rebased.price).toBe('600')
    expect(rebased.name).toBe('Arjun K') // not left stale, so never sent back with the old value
    expect(editedFields(after, rebased)).toEqual(['price'])
  })

  it('an untouched form simply shows the saved record', () => {
    expect(rebaseForm(PROFILE, UNAVAILABLE, profileForm(PROFILE))).toEqual(profileForm(UNAVAILABLE))
  })
})

// ---------------------------------------------------------------------------
// Saving: once, never retried; the session refresh is a separate outcome
// ---------------------------------------------------------------------------

describe('saving availability', () => {
  it('saved: the backend’s record, from one PATCH', async () => {
    const calls = fakeCalls(async () => UNAVAILABLE)
    expect(await saveProfile(calls, { availability: 'unavailable' }, session(), signal())).toEqual({ kind: 'saved', profile: UNAVAILABLE })
    expect(calls.save).toHaveBeenCalledTimes(1)
  })

  it.each([
    [401, 'not_authenticated'],
    [403, 'wrong_role'],
    [404, 'worker_not_found'],
  ])('a lost session (%i %s) verifies once and is never retried', async (status, code) => {
    const s = session()
    const calls = fakeCalls(async () => {
      throw new MarketplaceApiError('x', status, code)
    })
    expect(await saveProfile(calls, { availability: 'unavailable' }, s, signal())).toEqual({ kind: 'session-lost' })
    expect(s.verify).toHaveBeenCalledTimes(1)
    expect(calls.save).toHaveBeenCalledTimes(1)
  })

  it('403 worker_mismatch is not a lost session: a general failure, no verification, no retry', async () => {
    const s = session()
    const calls = fakeCalls(async () => {
      throw new MarketplaceApiError('worker_id must be the signed-in worker’s own id', 403, 'worker_mismatch')
    })
    expect(await saveProfile(calls, { availability: 'unavailable' }, s, signal())).toMatchObject({ kind: 'failed', failure: { kind: 'general' } })
    expect(s.verify).not.toHaveBeenCalled()
    expect(calls.save).toHaveBeenCalledTimes(1)
  })

  it('a backend refusal of the value is a general failure in fixed words (not a details-form field)', () => {
    const failure = saveFailure(new MarketplaceApiError("availability must be one of ['available', 'unavailable'], got 'x'", 400, 'invalid_field'))
    expect(failure.kind).toBe('general')
    expect(failure.message).not.toContain('got')
  })

  it('an aborted save (the page went away) reports nothing', async () => {
    const controller = new AbortController()
    const calls = fakeCalls(async () => {
      controller.abort()
      return UNAVAILABLE
    })
    expect(await saveProfile(calls, { availability: 'unavailable' }, session(), controller.signal)).toBeNull()
  })

  function sessionApi(me: () => Promise<SignedInAccount | null>): SessionApi {
    return { getCurrentAccount: vi.fn(me), signIn: vi.fn(), signUp: vi.fn(), signOut: vi.fn() }
  }

  async function controllerShowing(me: () => Promise<SignedInAccount | null>) {
    const controller = new SessionController(sessionApi(me))
    controller.attachConsumer()
    await new Promise((resolve) => setTimeout(resolve, 0))
    return controller
  }

  it('with the real session: after the save, the shared session — what the inbox reads — shows the new availability', async () => {
    let current = worker('available')
    const controller = await controllerShowing(async () => current)
    const saved = await saveProfile(fakeCalls(async () => UNAVAILABLE), { availability: 'unavailable' }, controller, signal())
    expect(saved).toMatchObject({ kind: 'saved' })
    current = worker('unavailable')
    expect(await refreshSessionProfile(controller, 'acc-arjun', signal())).toBe('refreshed')
    const state = controller.getModel().state
    expect(state.status === 'authenticated' && state.account.role === 'worker' && state.account.profile.availability).toBe('unavailable')
  })

  it('with the real session: a failed refresh leaves the save a success, reported separately', async () => {
    let failing = false
    const controller = await controllerShowing(async () => {
      if (failing) throw new MarketplaceApiError('x', 503, null)
      return worker('available')
    })
    const saved = await saveProfile(fakeCalls(async () => UNAVAILABLE), { availability: 'unavailable' }, controller, signal())
    failing = true
    expect(saved).toEqual({ kind: 'saved', profile: UNAVAILABLE })
    expect(await refreshSessionProfile(controller, 'acc-arjun', signal())).toBe('not-refreshed')
  })
})

// ---------------------------------------------------------------------------
// What the worker is told
// ---------------------------------------------------------------------------

describe('availability messaging', () => {
  it('says what availability does and does not affect', () => {
    expect(AVAILABILITY_SCOPE).toBe(
      'Availability affects new recommendations and new requests only. It does not cancel existing assignments or change previously generated recommendations.',
    )
    for (const phrase of ['new recommendations', 'new requests', 'does not cancel existing assignments', 'previously generated recommendations']) {
      expect(AVAILABILITY_SCOPE).toContain(phrase)
    }
  })

  it('says each state in words, and that earlier recommendations may still show an unavailable worker', () => {
    expect(AVAILABILITY_TEXT.available.label).toBe('Available')
    expect(AVAILABILITY_TEXT.unavailable.label).toBe('Unavailable')
    expect(AVAILABILITY_TEXT.unavailable.detail).toMatch(/recommendations made earlier/)
    expect(AVAILABILITY_TEXT.unavailable.detail).toMatch(/can’t send you a request/)
    expect(AVAILABILITY_TEXT.available.switchTo).toBe('Mark me as available')
    expect(AVAILABILITY_TEXT.unavailable.switchTo).toBe('Mark me as unavailable')
  })

  it('the profile page shows the scope beside the control, and the state as text plus a badge', () => {
    expect(profileSource).toMatch(/<p className=\{styles\.fieldHint\} id="wp-availability-scope">\s*\{AVAILABILITY_SCOPE\}/)
    expect(profileSource).toContain('aria-describedby="wp-availability-now wp-availability-scope"')
    expect(profileSource).toMatch(/data-availability=\{availability\}>\s*\{AVAILABILITY_TEXT\[availability\]\.label\}/)
    expect(profileSource).toContain('You’re {AVAILABILITY_TEXT[availability].label.toLowerCase()}.')
  })
})

// ---------------------------------------------------------------------------
// The inbox indicator
// ---------------------------------------------------------------------------

describe('the inbox indicator', () => {
  it('shows the two states, and "unknown" for anything else — never a guess', () => {
    expect(availabilityStatus('available')).toBe('available')
    expect(availabilityStatus('unavailable')).toBe('unavailable')
    for (const value of [undefined, null, '', 'busy', 'Available', 0]) expect(availabilityStatus(value)).toBe('unknown')
  })

  it('tells an unavailable worker that work already in the inbox is unaffected', () => {
    expect(INBOX_AVAILABILITY_TEXT.unavailable).toMatch(/won’t be recommended for new requests or receive new ones/)
    expect(INBOX_AVAILABILITY_TEXT.unavailable).toMatch(/Requests already in your inbox and jobs you’ve accepted are unaffected/)
    expect(INBOX_AVAILABILITY_TEXT.unavailable).toMatch(/accept, decline and complete/)
    expect(INBOX_AVAILABILITY_TEXT.unknown).not.toMatch(/\bare (un)?available\b/)
  })

  it('reads the signed-in session’s availability (no extra request), in words, with the scope and a link to change it', () => {
    expect(inboxSource).toContain('<AvailabilityIndicator availability={account.profile.availability} />')
    expect(inboxSource).not.toMatch(/getWorkerProfile|bindWorkerProfile|loadProfile/)
    expect(inboxSource).toMatch(/\{status === 'unknown' \? 'Not known' : AVAILABILITY_TEXT\[status\]\.label\}/)
    expect(inboxSource).toContain('{INBOX_AVAILABILITY_TEXT[status]}')
    expect(inboxSource).toContain('{AVAILABILITY_SCOPE}')
    expect(inboxSource).toMatch(/<Link to=\{WORKER_PROFILE\.path\}>Change it on your profile<\/Link>/)
  })

  it('never hides or disables existing work: the inbox’s own busy state ignores availability', () => {
    expect(inboxSource).toContain("const busy = acting !== null || refreshing || inbox.status === 'loading'")
    const body = inboxSource.slice(inboxSource.indexOf('function InboxBody('))
    expect(body).not.toMatch(/availab/)
  })
})

// ---------------------------------------------------------------------------
// The profile page's switch (source-level: the tests run without a DOM)
// ---------------------------------------------------------------------------

describe('the profile page’s availability switch', () => {
  const switchBody = profileSource.slice(profileSource.indexOf('async function switchAvailability'), profileSource.indexOf('/** The id and ARIA wiring'))

  it('one operation at a time, saved once, never retried', () => {
    expect(switchBody).toMatch(/if \(savingRef\.current \|\| load\.status !== 'ready'\) return/)
    expect(switchBody.match(/saveProfile\(/g)).toHaveLength(1)
    expect(switchBody).toMatch(/const outcome = await saveProfile\(calls, changes, session, controller\.signal\)\s*if \(!outcome\) return/)
  })

  it('shows the backend’s record first, keeps unsaved edits, then refreshes the session as a separate outcome', () => {
    const saved = switchBody.slice(switchBody.indexOf("case 'saved': {"))
    expect(saved.indexOf("setLoad({ status: 'ready', profile: after })")).toBeLessThan(saved.indexOf('await refreshHeader()'))
    expect(saved).toContain('setForm((f) => (f ? rebaseForm(before, after, f) : profileForm(after)))')
    expect(saved).toContain("setAvailabilityNotice({ kind: 'saved', header: 'checking' })")
  })

  it('a lost session or failure is reported on the switch, never as a successful save', () => {
    expect(switchBody).toMatch(/case 'session-lost':\s*setAvailabilityNotice\(\{ kind: 'session-lost' \}\)/)
    expect(switchBody).toContain("setAvailabilityNotice({ kind: 'error', message: outcome.failure.message, recheck: outcome.failure.kind === 'uncertain' })")
  })

  it('a newer session check settles an older save’s pending notice; an aborted one changes nothing', () => {
    const refresh = profileSource.slice(profileSource.indexOf('async function refreshHeader()'))
    expect(refresh).toMatch(/headerCheckRef\.current\?\.abort\(\)/)
    expect(refresh).toMatch(/if \(!header\) return/)
    expect(refresh).toMatch(/setNotice\(settle\)\s*setAvailabilityNotice\(settle\)/)
  })
})
