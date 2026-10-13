import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  acceptServiceRequest,
  completeServiceRequest,
  declineServiceRequest,
  getAcceptedJobCustomer,
  getServiceRequestAssignment,
  getWorkerJobHistory,
  MarketplaceApiError,
} from './marketplace'

/** Marketplace M8's client calls: the accept body's consent answer, and the
 * strict mapping of the three handoff responses. */

const REQUEST = {
  id: 'req-1', customer_id: 'cus-1', description: 'Fan sparks', category_id: 'electrical', zone_id: 'koramangala', budget: 500,
  urgency: 'soon', status: 'ACCEPTED', requested_worker_id: 'wrk-1', created_at: 't0', requested_at: 't1', accepted_at: 't2',
  completed_at: null, cancelled_at: null,
}
const PUBLIC_WORKER = {
  id: 'wrk-1', name: 'Ravi', zone_id: 'koramangala', service_radius_km: 8, category_id: 'electrical', years_experience: 6,
  price: 400, bio: null, verification_status: 'unverified', availability: 'available', skills: ['electrical_wiring'],
}
const ASSIGNMENT = { request_id: 'req-1', status: 'ACCEPTED', worker: PUBLIC_WORKER, contact_phone: '98111 11111', contact_unavailable_reason: null }
const JOB = {
  id: 'req-9', description: 'Fan sparks', category_id: 'electrical', zone_id: 'koramangala', budget: null, urgency: null,
  status: 'COMPLETED', created_at: 't0', requested_at: 't1', accepted_at: 't2', completed_at: 't3', cancelled_at: null,
  rating: null,
}

function stubFetch(status: number, body: unknown) {
  const fetch = vi.fn(async () => new Response(JSON.stringify(body), { status }))
  vi.stubGlobal('fetch', fetch)
  return fetch
}

function sentBody(fetch: ReturnType<typeof stubFetch>) {
  return JSON.parse((fetch.mock.calls[0] as unknown as [string, RequestInit])[1].body as string)
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('acceptServiceRequest', () => {
  it('a sharing answer sends the phone that was shown; accepting without sharing sends none', async () => {
    let fetch = stubFetch(200, REQUEST)
    await acceptServiceRequest('req-1', 'wrk-1', { shareContact: true, contactPhone: '+91 98111-11111' })
    expect(fetch.mock.calls[0]).toEqual(['/api/marketplace/service-requests/req-1/accept', expect.anything()])
    expect(sentBody(fetch)).toEqual({ worker_id: 'wrk-1', share_contact: true, contact_phone: '+91 98111-11111' })
    vi.unstubAllGlobals()
    fetch = stubFetch(200, REQUEST)
    await acceptServiceRequest('req-1', 'wrk-1', { shareContact: false })
    expect(sentBody(fetch)).toEqual({ worker_id: 'wrk-1', share_contact: false })
  })

  it('refuses to send anything without a complete answer', async () => {
    const fetch = stubFetch(200, REQUEST)
    for (const answer of [
      undefined, null, true, 'share', {}, { shareContact: 'true' }, { shareContact: true }, { shareContact: true, contactPhone: '' },
      { shareContact: true, contactPhone: 98111 }, { shareContact: false, contactPhone: '98111 11111' },
    ]) {
      expect(() => acceptServiceRequest('req-1', 'wrk-1', answer as never), JSON.stringify(answer)).toThrow()
    }
    expect(fetch).not.toHaveBeenCalled()
  })

  it('keeps the consent refusals’ status and code', async () => {
    for (const code of ['contact_share_required', 'contact_share_unavailable', 'contact_phone_changed']) {
      stubFetch(409, { error: code, message: 'x' })
      await expect(acceptServiceRequest('req-1', 'wrk-1', { shareContact: true, contactPhone: '1' })).rejects.toMatchObject({ status: 409, code })
      vi.unstubAllGlobals()
    }
  })

  it('decline and complete still send only the worker ID', async () => {
    let fetch = stubFetch(200, { ...REQUEST, status: 'OPEN' })
    await declineServiceRequest('req-1', 'wrk-1')
    expect(sentBody(fetch)).toEqual({ worker_id: 'wrk-1' })
    vi.unstubAllGlobals()
    fetch = stubFetch(200, { ...REQUEST, status: 'COMPLETED' })
    await completeServiceRequest('req-1', 'wrk-1')
    expect(sentBody(fetch)).toEqual({ worker_id: 'wrk-1' })
  })
})

describe('getServiceRequestAssignment', () => {
  it('GETs the request’s assignment and maps the worker and phone', async () => {
    const fetch = stubFetch(200, ASSIGNMENT)
    const assignment = await getServiceRequestAssignment('req-1')
    expect(fetch.mock.calls[0]).toEqual(['/api/marketplace/service-requests/req-1/assignment', expect.objectContaining({ method: 'GET' })])
    expect(assignment).toEqual({
      requestId: 'req-1',
      status: 'ACCEPTED',
      worker: {
        id: 'wrk-1', name: 'Ravi', zoneId: 'koramangala', serviceRadiusKm: 8, categoryId: 'electrical', yearsExperience: 6, price: 400,
        bio: null, verificationStatus: 'unverified', availability: 'available', skills: ['electrical_wiring'],
      },
      contactPhone: '98111 11111',
      contactUnavailableReason: null,
    })
  })

  it('maps every reason, with no phone', async () => {
    for (const [status, reason, worker] of [
      ['OPEN', 'no_worker_assigned', null], ['REQUESTED', 'not_accepted', PUBLIC_WORKER], ['COMPLETED', 'job_closed', PUBLIC_WORKER],
      ['ACCEPTED', 'contact_not_shared', PUBLIC_WORKER],
    ] as const) {
      stubFetch(200, { request_id: 'req-1', status, worker, contact_phone: null, contact_unavailable_reason: reason })
      const assignment = await getServiceRequestAssignment('req-1')
      expect(assignment.contactPhone).toBeNull()
      expect(assignment.contactUnavailableReason).toBe(reason)
      vi.unstubAllGlobals()
    }
  })

  it.each([
    ['an extra top-level field', { ...ASSIGNMENT, customer_id: 'cus-1' }],
    ['a private field on the worker', { ...ASSIGNMENT, worker: { ...PUBLIC_WORKER, phone: '98111 11111' } }],
    ['a login phone on the worker', { ...ASSIGNMENT, worker: { ...PUBLIC_WORKER, login_phone: '98111 11111' } }],
    ['a phone together with a reason', { ...ASSIGNMENT, contact_unavailable_reason: 'contact_not_shared' }],
    ['neither phone nor reason', { ...ASSIGNMENT, contact_phone: null }],
    ['a phone for a job that is not ACCEPTED', { ...ASSIGNMENT, status: 'COMPLETED' }],
    ['a phone with no worker', { ...ASSIGNMENT, worker: null }],
    ['an unknown reason', { ...ASSIGNMENT, contact_phone: null, contact_unavailable_reason: 'account_disabled' }],
    ['another request', { ...ASSIGNMENT, request_id: 'req-2' }],
  ])('refuses %s rather than showing any of it', async (_name, body) => {
    stubFetch(200, body)
    await expect(getServiceRequestAssignment('req-1')).rejects.toBeInstanceOf(MarketplaceApiError)
  })

  it('keeps the 404 another customer’s request gets', async () => {
    stubFetch(404, { error: 'service_request_not_found', message: 'x' })
    await expect(getServiceRequestAssignment('req-1')).rejects.toMatchObject({ status: 404, code: 'service_request_not_found' })
  })
})

describe('getAcceptedJobCustomer', () => {
  it('GETs the worker’s own job’s customer and maps only the name', async () => {
    const fetch = stubFetch(200, { request_id: 'req-1', customer_name: 'Asha' })
    expect(await getAcceptedJobCustomer('wrk-1', 'req-1')).toEqual({ requestId: 'req-1', customerName: 'Asha' })
    expect(fetch.mock.calls[0]).toEqual(['/api/marketplace/workers/wrk-1/service-requests/req-1/customer', expect.anything()])
  })

  it('refuses any other field, or another request', async () => {
    for (const body of [
      { request_id: 'req-1', customer_name: 'Asha', customer_phone: '98000 00000' },
      { request_id: 'req-1', customer_name: 'Asha', customer_id: 'cus-1' },
      { request_id: 'req-2', customer_name: 'Asha' },
    ]) {
      stubFetch(200, body)
      await expect(getAcceptedJobCustomer('wrk-1', 'req-1')).rejects.toBeInstanceOf(MarketplaceApiError)
      vi.unstubAllGlobals()
    }
  })

  it('keeps the 409 customer_details_unavailable', async () => {
    stubFetch(409, { error: 'customer_details_unavailable', message: 'x' })
    await expect(getAcceptedJobCustomer('wrk-1', 'req-1')).rejects.toMatchObject({ status: 409, code: 'customer_details_unavailable' })
  })
})

describe('getWorkerJobHistory', () => {
  it('maps the jobs in the server’s order', async () => {
    const cancelled = { ...JOB, id: 'req-8', status: 'CANCELLED', accepted_at: null, completed_at: null, cancelled_at: 't4' }
    const fetch = stubFetch(200, { worker_id: 'wrk-1', count: 2, jobs: [cancelled, JOB] })
    const history = await getWorkerJobHistory('wrk-1')
    expect(fetch.mock.calls[0]).toEqual(['/api/marketplace/workers/wrk-1/jobs', expect.anything()])
    expect(history.jobs.map((job) => [job.id, job.status])).toEqual([['req-8', 'CANCELLED'], ['req-9', 'COMPLETED']])
    expect(history.jobs[1]).toEqual({
      id: 'req-9', description: 'Fan sparks', categoryId: 'electrical', zoneId: 'koramangala', budget: null, urgency: null,
      status: 'COMPLETED', createdAt: 't0', requestedAt: 't1', acceptedAt: 't2', completedAt: 't3', cancelledAt: null, rating: null,
    })
  })

  it('maps an empty history', async () => {
    stubFetch(200, { worker_id: 'wrk-1', count: 0, jobs: [] })
    expect(await getWorkerJobHistory('wrk-1')).toEqual({ workerId: 'wrk-1', count: 0, jobs: [] })
  })

  it.each([
    ['a customer ID on a job', { worker_id: 'wrk-1', count: 1, jobs: [{ ...JOB, customer_id: 'cus-1' }] }],
    ['a customer name on a job', { worker_id: 'wrk-1', count: 1, jobs: [{ ...JOB, customer_name: 'Asha' }] }],
    ['an active job', { worker_id: 'wrk-1', count: 1, jobs: [{ ...JOB, status: 'ACCEPTED' }] }],
    ['a wrong count', { worker_id: 'wrk-1', count: 2, jobs: [JOB] }],
    ['another worker’s history', { worker_id: 'wrk-2', count: 1, jobs: [JOB] }],
  ])('refuses %s', async (_name, body) => {
    stubFetch(200, body)
    await expect(getWorkerJobHistory('wrk-1')).rejects.toBeInstanceOf(MarketplaceApiError)
  })
})
