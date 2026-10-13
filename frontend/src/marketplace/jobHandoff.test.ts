import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { AcceptAnswer, MarketplaceServiceRequest, PublicWorkerProfile, ServiceRequestAssignment, SignedInAccount, WorkerJob } from '../lib/types'
import {
  assignmentPresentation,
  bindAssignment,
  classifyAcceptFailure,
  CONTACT_UNAVAILABLE_TEXT,
  jobOutcome,
  loadAssignment,
  loadConsentPhone,
  loadCustomerDetails,
  loadJobHistory,
  offeredAnswer,
  offeredChoice,
  stepAfterFailure,
  submitAccept,
} from './jobHandoff'
import type { ConsentStep } from './jobHandoff'
import { CONSENT_TEXT } from './jobHandoff'
import inboxSource from './WorkerInboxView.tsx?raw'
import historySource from './WorkerJobHistory.tsx?raw'
import assignedSource from './AssignedWorker.tsx?raw'
import marketplaceSource from './MarketplaceView.tsx?raw'

/**
 * Marketplace M8 in the frontend: accepting with consent (and the legacy
 * fallback), the customer's view of the assigned worker, the worker's view
 * of an accepted job's customer, and job history. Pure decisions are
 * tested directly; the pages are checked at source level (the tests run
 * without a DOM).
 */

const signal = () => new AbortController().signal
const session = () => ({ verify: vi.fn(() => true) })
const api = (status: number | null, code: string | null = null) => new MarketplaceApiError('x', status, code)

const ACCEPTED = { id: 'req-1', status: 'ACCEPTED' } as MarketplaceServiceRequest

const WORKER: PublicWorkerProfile = {
  id: 'wrk-1', name: 'Ravi', zoneId: 'koramangala', serviceRadiusKm: 8, categoryId: 'electrical', yearsExperience: 6, price: 400,
  bio: null, verificationStatus: 'unverified', availability: 'available', skills: [],
}

/** The two halves of the inbox page that make up one accept. */
const openAcceptSource = inboxSource.slice(inboxSource.indexOf('async function openAccept('), inboxSource.indexOf('/** Read the profile phone a consent would share'))
const submitSource = inboxSource.slice(inboxSource.indexOf('async function submitConsent('), inboxSource.indexOf('const busy ='))
const panelSource = inboxSource.slice(inboxSource.indexOf('function ConsentPanel('))

// ---------------------------------------------------------------------------
// A. Accepting, with consent
// ---------------------------------------------------------------------------

const SHARE: AcceptAnswer = { shareContact: true, contactPhone: '98111 11111' }
const WITHOUT: AcceptAnswer = { shareContact: false }

const CONSENT_DETAIL = CONSENT_TEXT.detail

describe('accepting: one answer per step', () => {
  const steps: Array<[ConsentStep, AcceptAnswer | null]> = [
    [{ step: 'checking-phone', phoneChanged: false }, null],
    [{ step: 'checking-phone', phoneChanged: true }, null],
    [{ step: 'phone-error', message: 'x' }, null],
    [{ step: 'confirm', phone: '98111 11111', phoneChanged: false }, SHARE],
    [{ step: 'confirm', phone: '98111 11111', phoneChanged: true }, SHARE],
    [{ step: 'no-sharing-possible' }, WITHOUT],
    [{ step: 'outcome-unknown', answer: SHARE, message: 'x' }, SHARE],
    [{ step: 'outcome-unknown', answer: WITHOUT, message: 'x' }, WITHOUT],
    [{ step: 'submitting', answer: SHARE }, null],
  ]
  it.each(steps)('%o offers %o', (step, answer) => {
    expect(offeredAnswer(step)).toEqual(answer)
    expect(offeredChoice(step)).toBe(answer === null ? null : answer.shareContact ? 'share' : 'without-sharing')
  })

  it('a “share” answer always names the exact phone the step showed', () => {
    expect(offeredAnswer({ step: 'confirm', phone: '+91 98111-11111', phoneChanged: false })).toEqual({
      shareContact: true,
      contactPhone: '+91 98111-11111',
    })
  })

  it('nothing can be sent before the phone is shown, or while a send is in flight', () => {
    expect(offeredAnswer({ step: 'checking-phone', phoneChanged: false })).toBeNull()
    expect(offeredAnswer({ step: 'submitting', answer: SHARE })).toBeNull()
  })
})

describe('submitAccept', () => {
  it('sends exactly the answer, once', async () => {
    for (const answer of [SHARE, WITHOUT]) {
      const accept = vi.fn(async () => ACCEPTED)
      const outcome = await submitAccept({ accept }, session(), 'req-1', answer, signal())
      expect(accept).toHaveBeenCalledTimes(1)
      expect(accept.mock.calls[0].slice(0, 2)).toEqual(['req-1', answer])
      expect(outcome).toEqual({ kind: 'accepted', request: ACCEPTED, shared: answer.shareContact })
    }
  })

  it('never retries, whatever the failure', async () => {
    for (const error of [
      api(null), api(500, 'internal_error'), api(409, 'contact_share_unavailable'), api(409, 'contact_phone_changed'), api(401, 'not_authenticated'),
    ]) {
      const accept = vi.fn(async () => {
        throw error
      })
      await submitAccept({ accept }, session(), 'req-1', SHARE, signal())
      expect(accept).toHaveBeenCalledTimes(1)
    }
  })

  it('a lost session re-checks the session and is not a fallback', async () => {
    const s = session()
    const outcome = await submitAccept({ accept: async () => Promise.reject(api(401, 'not_authenticated')) }, s, 'req-1', SHARE, signal())
    expect(outcome).toEqual({ kind: 'session-lost' })
    expect(s.verify).toHaveBeenCalledTimes(1)
  })

  it('an aborted accept shows nothing', async () => {
    const controller = new AbortController()
    controller.abort()
    expect(await submitAccept({ accept: async () => ACCEPTED }, session(), 'req-1', SHARE, controller.signal)).toBeNull()
  })
})

describe('what a failed accept means', () => {
  it('only the backend’s own 409 contact_share_unavailable means “sharing isn’t possible”', () => {
    expect(classifyAcceptFailure(api(409, 'contact_share_unavailable'))).toEqual({ kind: 'no-sharing-possible' })
    for (const error of [
      api(null), api(500, 'internal_error'), api(502, null), api(200, null), api(409, 'invalid_request_state'), api(409, null),
      api(409, 'contact_phone_changed'), api(404, 'contact_share_unavailable'), api(400, 'invalid_field'), api(403, 'worker_mismatch'),
      new Error('boom'), 'oops',
    ]) {
      expect(classifyAcceptFailure(error).kind).not.toBe('no-sharing-possible')
    }
  })

  it('only the backend’s own 409 contact_phone_changed means “the phone changed” — a definite refusal', () => {
    expect(classifyAcceptFailure(api(409, 'contact_phone_changed'))).toEqual({ kind: 'phone-changed' })
    for (const error of [api(null), api(500, 'contact_phone_changed'), api(400, 'contact_phone_changed'), api(409, 'invalid_request_state'), new Error('x')]) {
      expect(classifyAcceptFailure(error).kind).not.toBe('phone-changed')
    }
  })

  it('contact_share_required is its own refusal, never the fallback', () => {
    expect(classifyAcceptFailure(api(409, 'contact_share_required'))).toEqual({ kind: 'consent-required' })
    expect(stepAfterFailure({ kind: 'consent-required' }, SHARE)).toBeNull()
    expect(stepAfterFailure({ kind: 'consent-required' }, WITHOUT)).toBeNull()
  })

  it('a network failure, a 5xx or an unreadable answer is “unknown”, not a refusal', () => {
    for (const error of [api(null), api(500, 'internal_error'), api(503, 'server_busy'), api(201, null), new Error('x')]) {
      expect(classifyAcceptFailure(error).kind).toBe('unknown')
    }
  })

  it('another 409, or a request no longer assigned, is a conflict', () => {
    expect(classifyAcceptFailure(api(409, 'invalid_request_state'))).toEqual({ kind: 'conflict' })
    expect(classifyAcceptFailure(api(404, 'service_request_not_found'))).toEqual({ kind: 'conflict' })
  })
})

describe('a phone changed since it was shown', () => {
  it('goes back to reading the phone — never to the fallback, and never resends', () => {
    const next = stepAfterFailure({ kind: 'phone-changed' }, SHARE)
    expect(next).toEqual({ step: 'checking-phone', phoneChanged: true })
    expect(offeredAnswer(next!)).toBeNull()
  })

  it('the re-read shows the profile’s new number, flagged, and only that number can be agreed to', async () => {
    const next = await loadConsentPhone({ loadContactPhone: async () => '98222 22222' }, session(), signal(), true)
    expect(next).toEqual({ step: 'confirm', phone: '98222 22222', phoneChanged: true })
    expect(offeredAnswer(next as ConsentStep)).toEqual({ shareContact: true, contactPhone: '98222 22222' })
  })

  it('is not an outcome of accepting without sharing', () => {
    expect(stepAfterFailure({ kind: 'phone-changed' }, WITHOUT)).toBeNull()
  })
})

describe('the legacy fallback', () => {
  it('is offered only after a “share” accept was refused with contact_share_unavailable', () => {
    const next = stepAfterFailure({ kind: 'no-sharing-possible' }, SHARE)
    expect(next).toEqual({ step: 'no-sharing-possible' })
    expect(offeredAnswer(next!)).toEqual({ shareContact: false })
  })

  it('is never offered after a changed phone, a generic error, a conflict, a refusal, or a lost session', () => {
    for (const outcome of [
      { kind: 'phone-changed' }, { kind: 'conflict' }, { kind: 'refused', message: 'x' }, { kind: 'consent-required' }, { kind: 'session-lost' },
      { kind: 'unknown', message: 'x' },
    ] as const) {
      const next = stepAfterFailure(outcome, SHARE)
      expect(next === null || offeredChoice(next) !== 'without-sharing', outcome.kind).toBe(true)
    }
  })

  it('an unknown outcome keeps the exact answer that was sent — choice and phone', () => {
    for (const answer of [SHARE, WITHOUT]) {
      const next = stepAfterFailure({ kind: 'unknown', message: 'x' }, answer)
      expect(next).toMatchObject({ step: 'outcome-unknown', answer })
      expect(offeredAnswer(next!)).toEqual(answer)
    }
  })
})

describe('reading the phone a consent would share', () => {
  it('shows exactly the profile phone the backend returned', async () => {
    expect(await loadConsentPhone({ loadContactPhone: async () => '+91 98111-11111' }, session(), signal())).toEqual({
      step: 'confirm',
      phone: '+91 98111-11111',
      phoneChanged: false,
    })
  })

  it('a failure offers nothing to consent to', async () => {
    const next = await loadConsentPhone({ loadContactPhone: async () => Promise.reject(api(null)) }, session(), signal())
    expect(next).toMatchObject({ step: 'phone-error' })
    expect(offeredAnswer(next as ConsentStep)).toBeNull()
  })

  it('a lost session is reported as such', async () => {
    const s = session()
    expect(await loadConsentPhone({ loadContactPhone: async () => Promise.reject(api(404, 'worker_not_found')) }, s, signal())).toEqual({
      step: 'session-lost',
    })
    expect(s.verify).toHaveBeenCalled()
  })
})

describe('the inbox page’s accept (source)', () => {
  it('the Accept button opens the consent; it never sends an accept itself', () => {
    expect(inboxSource).toContain("onClick={() => (action === 'accept' ? onOpenAccept(request) : onOpenConfirm(request, action))}")
    expect(openAcceptSource).not.toMatch(/actions\.accept|submitAccept/)
  })

  it('opening Accept reads the phone first, unless an earlier answer is unresolved', () => {
    expect(openAcceptSource).toContain('readConsentPhone(request.id, false)')
    expect(openAcceptSource).toContain('const pendingAnswer = unresolved[request.id]')
    expect(openAcceptSource.indexOf('pendingAnswer')).toBeLessThan(openAcceptSource.indexOf('readConsentPhone'))
  })

  it('sends only the open step’s one answer, for this request, while it is still waiting', () => {
    expect(submitSource).toContain('if (actingRef.current || consent?.requestId !== request.id || offeredChoice(consent.step) !== choice) return')
    expect(submitSource).toContain('const answer = offeredAnswer(consent.step)')
    expect(submitSource).toContain("if (current?.status !== 'REQUESTED')")
    expect(submitSource).toContain('submitAccept(actions, session, request.id, answer, signal)')
  })

  it('prevents duplicate submissions while one is in flight', () => {
    expect(submitSource.indexOf('actingRef.current = true')).toBeLessThan(submitSource.indexOf('submitAccept('))
    expect(submitSource).toMatch(/finally \{\s*actingRef\.current = false/)
  })

  it('a changed phone re-reads the phone and waits for a fresh confirmation; it sends nothing itself', () => {
    const branch = submitSource.slice(submitSource.indexOf("case 'phone-changed'"), submitSource.indexOf("case 'no-sharing-possible'"))
    expect(branch).toContain('await readConsentPhone(request.id, true)')
    expect(branch).not.toMatch(/submitAccept|actions\.accept|WITHOUT|shareContact: false/)
    expect(branch).toContain('forget()')
  })

  it('remembers the answer of an unknown outcome, and forgets it on any definite answer', () => {
    expect(submitSource).toContain('setUnresolved((u) => ({ ...u, [request.id]: answer }))')
    for (const kind of ['accepted', 'phone-changed', 'no-sharing-possible', 'conflict', 'session-lost', 'consent-required', 'refused']) {
      const branch = submitSource.slice(submitSource.indexOf(`case '${kind}'`))
      expect(branch.slice(0, branch.indexOf('return')), kind).toContain('forget()')
    }
  })

  it('the panel offers one submit button, labelled for that choice, and “Not now” closes without sending', () => {
    expect(panelSource.match(/onClick=\{\(\) => onSubmit\(request, choice\)\}/g)).toHaveLength(1)
    expect(panelSource).toContain("choice === 'share' ? CONSENT_TEXT.confirm : CONSENT_TEXT.noShareConfirm")
    expect(panelSource).toMatch(/onClick=\{onClose\}[^>]*>\s*Not now/)
    expect(panelSource).toContain("step.step === 'confirm' && step.phoneChanged")
  })

  it('closing the consent never sends anything', () => {
    const close = inboxSource.slice(inboxSource.indexOf('function closeConsent()'), inboxSource.indexOf('/** Open Accept'))
    expect(close).not.toMatch(/accept\(|submitAccept|fetch/)
  })

  it('the consent wording says later phone changes change what the customer sees', () => {
    expect(CONSENT_DETAIL('98111 11111')).toMatch(/98111 11111/)
    expect(CONSENT_DETAIL('98111 11111')).toMatch(/change your profile contact phone later.*new number/)
  })
})

// ---------------------------------------------------------------------------
// B. The customer's view of the assigned worker
// ---------------------------------------------------------------------------

function assignment(overrides: Partial<ServiceRequestAssignment> = {}): ServiceRequestAssignment {
  return { requestId: 'req-1', status: 'ACCEPTED', worker: WORKER, contactPhone: '98111 11111', contactUnavailableReason: null, ...overrides }
}

describe('the assigned worker, for the customer', () => {
  it('shows the worker and the phone the endpoint returned', () => {
    expect(assignmentPresentation(assignment(), 'ACCEPTED')).toEqual({ kind: 'worker', worker: WORKER, phone: '98111 11111', note: null })
  })

  it.each([
    ['REQUESTED', 'not_accepted'],
    ['COMPLETED', 'job_closed'],
    ['CANCELLED', 'job_closed'],
    ['ACCEPTED', 'contact_not_shared'],
  ] as const)('%s / %s: the worker, no phone, a neutral note', (status, reason) => {
    const view = assignmentPresentation(assignment({ status, contactPhone: null, contactUnavailableReason: reason }), status)
    expect(view).toEqual({ kind: 'worker', worker: WORKER, phone: null, note: CONTACT_UNAVAILABLE_TEXT[reason] })
  })

  it('no worker: nothing while OPEN, a note once cancelled', () => {
    const none = assignment({ worker: null, contactPhone: null, contactUnavailableReason: 'no_worker_assigned' })
    expect(assignmentPresentation({ ...none, status: 'OPEN' }, 'OPEN')).toEqual({ kind: 'none' })
    expect(assignmentPresentation({ ...none, status: 'CANCELLED' }, 'CANCELLED')).toEqual({
      kind: 'no-worker',
      note: CONTACT_UNAVAILABLE_TEXT.no_worker_assigned,
    })
  })

  it('shows nothing from a response about another status than the one on screen — no stale phone', () => {
    expect(assignmentPresentation(assignment(), 'COMPLETED')).toEqual({ kind: 'stale' })
    expect(assignmentPresentation(assignment({ status: 'REQUESTED', contactPhone: null, contactUnavailableReason: 'not_accepted' }), 'ACCEPTED')).toEqual({
      kind: 'stale',
    })
  })

  it('contact_not_shared stays neutral: it never says why, or mentions an account', () => {
    expect(CONTACT_UNAVAILABLE_TEXT.contact_not_shared).not.toMatch(/disabled|account|suspend|block|banned|declin|refus/i)
    for (const text of Object.values(CONTACT_UNAVAILABLE_TEXT)) expect(text).not.toMatch(/disabled|suspend|banned/i)
  })

  it('loads through the bound call only; a lost session re-checks the session and shows nothing', async () => {
    const s = session()
    const load = vi.fn(async () => Promise.reject(api(401, 'not_authenticated')))
    expect(await loadAssignment({ load }, s, 'req-1', signal())).toEqual({ status: 'session-lost' })
    expect(s.verify).toHaveBeenCalled()
    expect(await loadAssignment({ load: async () => Promise.reject(api(500)) }, session(), 'req-1', signal())).toMatchObject({ status: 'error' })
    expect(await loadAssignment({ load: async () => assignment() }, session(), 'req-1', signal())).toEqual({ status: 'ready', assignment: assignment() })
  })

  it('only a customer reads an assignment', () => {
    const worker = { role: 'worker' } as SignedInAccount
    expect(() => bindAssignment(worker)).toThrow()
  })

  it('the panel shows a phone only from the presentation, and is remounted per request and status', () => {
    expect(assignedSource.match(/\{view\.phone\}/g)).toHaveLength(1)
    // No other source: no storage, no recommendation set, no worker record's own phone.
    expect(assignedSource).not.toMatch(/localStorage|sessionStorage|recs\b|requestedWorkerId|worker\.phone|worker\.id/)
    expect(marketplaceSource).toContain('key={`${serviceRequest.id}:${serviceRequest.status}`}')
  })
})

// ---------------------------------------------------------------------------
// C. An accepted job's customer, for the worker
// ---------------------------------------------------------------------------

describe('the customer’s name, for the worker', () => {
  it('is shown only from the endpoint’s success', async () => {
    expect(await loadCustomerDetails({ loadCustomer: async () => ({ requestId: 'req-1', customerName: 'Asha' }) }, session(), 'req-1', signal())).toEqual({
      status: 'ready',
      name: 'Asha',
    })
  })

  it('customer_details_unavailable is an unavailable state, with no name', async () => {
    const details = await loadCustomerDetails({ loadCustomer: async () => Promise.reject(api(409, 'customer_details_unavailable')) }, session(), 'req-1', signal())
    expect(details).toEqual({ status: 'unavailable' })
  })

  it('a request no longer assigned is “gone”; a lost session re-checks; anything else is an error — never a name', async () => {
    expect(
      await loadCustomerDetails({ loadCustomer: async () => Promise.reject(api(404, 'service_request_not_found')) }, session(), 'req-1', signal()),
    ).toEqual({ status: 'gone' })
    const s = session()
    expect(await loadCustomerDetails({ loadCustomer: async () => Promise.reject(api(401, 'not_authenticated')) }, s, 'req-1', signal())).toEqual({
      status: 'session-lost',
    })
    expect(s.verify).toHaveBeenCalled()
    const failed = await loadCustomerDetails({ loadCustomer: async () => Promise.reject(api(null)) }, session(), 'req-1', signal())
    expect(failed).toMatchObject({ status: 'error' })
    expect(JSON.stringify(failed)).not.toContain('Asha')
  })

  it('the inbox shows a name only for a job it shows as ACCEPTED, from the details map, and reloads them with every inbox', () => {
    expect(inboxSource).toContain("customer={request.status === 'ACCEPTED' ? (customers[request.id] ?? null) : null}")
    expect(inboxSource).toContain("loadCustomers(requests.filter((r) => r.status === 'ACCEPTED').map((r) => r.id))")
    const nameSource = inboxSource.slice(inboxSource.indexOf('function CustomerName('), inboxSource.indexOf('/** Accepting a job:'))
    expect(nameSource).toContain("details.status === 'ready' ? (\n          details.name")
    expect(nameSource).not.toMatch(/customerId|customer_id|phone/)
  })
})

// ---------------------------------------------------------------------------
// D. Job history
// ---------------------------------------------------------------------------

const COMPLETED: WorkerJob = {
  id: 'req-9', description: 'Fan', categoryId: 'electrical', zoneId: 'koramangala', budget: null, urgency: null, status: 'COMPLETED',
  createdAt: 't0', requestedAt: 't1', acceptedAt: 't2', completedAt: 't3', cancelledAt: null, rating: null,
}

describe('job history', () => {
  it('describes completed and assigned-then-cancelled jobs', () => {
    expect(jobOutcome(COMPLETED)).toEqual({ label: 'Completed', at: 't3' })
    expect(jobOutcome({ ...COMPLETED, status: 'CANCELLED', completedAt: null, cancelledAt: 't4' })).toEqual({
      label: 'Cancelled by the customer after you accepted',
      at: 't4',
    })
    expect(jobOutcome({ ...COMPLETED, status: 'CANCELLED', acceptedAt: null, completedAt: null, cancelledAt: 't4' })).toEqual({
      label: 'Cancelled by the customer before you answered',
      at: 't4',
    })
  })

  it('loads in the server’s order; empty, error and lost-session states', async () => {
    const other = { ...COMPLETED, id: 'req-8' }
    expect(await loadJobHistory({ loadJobHistory: async () => ({ workerId: 'w', count: 2, jobs: [other, COMPLETED] }) }, session(), signal())).toEqual({
      status: 'ready',
      jobs: [other, COMPLETED],
    })
    expect(await loadJobHistory({ loadJobHistory: async () => ({ workerId: 'w', count: 0, jobs: [] }) }, session(), signal())).toEqual({
      status: 'ready',
      jobs: [],
    })
    expect(await loadJobHistory({ loadJobHistory: async () => Promise.reject(api(503)) }, session(), signal())).toMatchObject({ status: 'error' })
    const s = session()
    expect(await loadJobHistory({ loadJobHistory: async () => Promise.reject(api(404, 'worker_not_found')) }, s, signal())).toEqual({
      status: 'session-lost',
    })
    expect(s.verify).toHaveBeenCalled()
  })

  it('renders loading, empty, error and job states, and never a customer field', () => {
    expect(historySource).toContain('Loading your past jobs…')
    expect(historySource).toContain('No past jobs yet.')
    expect(historySource).toContain('We couldn’t load your past jobs.')
    expect(historySource).not.toMatch(/customer(Id|Name|_id|_name)|phone|requestedWorkerId/i)
    expect(historySource).toContain('state.jobs.map((job) =>')
  })

  it('reloads after a completion and on Refresh', () => {
    expect(inboxSource).toContain("if (action === 'complete') setHistoryKey((k) => k + 1)")
    expect(inboxSource).toContain('<WorkerJobHistory key={historyKey}')
  })
})
