import { afterEach, describe, expect, it, vi } from 'vitest'
import { getServiceRequestRating, getWorkerJobHistory, MarketplaceApiError, submitServiceRequestRating } from './marketplace'

/** Marketplace M9's client calls: the rating body, and the strict mapping
 * of the rating responses and of a job history's ratings. */

const RATING = { score: 4, comment: 'Tidy work', created_at: '2026-10-13T10:00:00+00:00' }
const UNRATED = { request_id: 'req-1', status: 'COMPLETED', rating: null, can_rate: true }
const RATED = { request_id: 'req-1', status: 'COMPLETED', rating: RATING, can_rate: false }
const JOB = {
  id: 'req-9', description: 'Fan sparks', category_id: 'electrical', zone_id: 'koramangala', budget: null, urgency: null,
  status: 'COMPLETED', created_at: 't0', requested_at: 't1', accepted_at: 't2', completed_at: 't3', cancelled_at: null, rating: null,
}

function stubFetch(status: number, body: unknown) {
  const fetch = vi.fn(async () => new Response(typeof body === 'string' ? body : JSON.stringify(body), { status }))
  vi.stubGlobal('fetch', fetch)
  return fetch
}

function sent(fetch: ReturnType<typeof stubFetch>) {
  const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit]
  return { url, method: init.method, body: init.body === undefined ? undefined : JSON.parse(init.body as string) }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('getServiceRequestRating', () => {
  it('maps an unrated and a rated request', async () => {
    const fetch = stubFetch(200, UNRATED)
    expect(await getServiceRequestRating('req-1')).toEqual({ requestId: 'req-1', status: 'COMPLETED', rating: null, canRate: true })
    expect(sent(fetch)).toEqual({ url: '/api/marketplace/service-requests/req-1/rating', method: 'GET', body: undefined })

    stubFetch(200, RATED)
    expect(await getServiceRequestRating('req-1')).toEqual({
      requestId: 'req-1', status: 'COMPLETED', canRate: false,
      rating: { score: 4, comment: 'Tidy work', createdAt: '2026-10-13T10:00:00+00:00' },
    })
  })

  it('maps a request that cannot be rated yet', async () => {
    stubFetch(200, { request_id: 'req-1', status: 'ACCEPTED', rating: null, can_rate: false })
    expect(await getServiceRequestRating('req-1')).toMatchObject({ status: 'ACCEPTED', rating: null, canRate: false })
  })

  it.each([
    ['another request', { ...RATED, request_id: 'req-2' }],
    ['an extra field', { ...RATED, customer_id: 'cus-1' }],
    ['a customer ID in the rating', { ...RATED, rating: { ...RATING, customer_id: 'cus-1' } }],
    ['a worker ID in the rating', { ...RATED, rating: { ...RATING, worker_id: 'wrk-1' } }],
    ['a score of 0', { ...RATED, rating: { ...RATING, score: 0 } }],
    ['a score of 6', { ...RATED, rating: { ...RATING, score: 6 } }],
    ['a fractional score', { ...RATED, rating: { ...RATING, score: 4.5 } }],
    ['a string score', { ...RATED, rating: { ...RATING, score: '4' } }],
    ['a blank comment', { ...RATED, rating: { ...RATING, comment: '  ' } }],
    // The backend refuses these since M9's finalization; the client still
    // refuses one rather than show a blank comment.
    ['a comment of only a byte-order mark', { ...RATED, rating: { ...RATING, comment: '﻿' } }],
    ['a rating on an unfinished request', { ...RATED, status: 'ACCEPTED' }],
    ['can_rate on a rated request', { ...RATED, can_rate: true }],
    ['can_rate on an unfinished request', { ...UNRATED, status: 'ACCEPTED' }],
    ['no can_rate on an unrated completed request', { ...UNRATED, can_rate: false }],
    ['a can_rate that is not a boolean', { ...UNRATED, can_rate: 'yes' }],
  ])('refuses %s', async (_name, body) => {
    stubFetch(200, body)
    await expect(getServiceRequestRating('req-1')).rejects.toBeInstanceOf(MarketplaceApiError)
  })
})

describe('submitServiceRequestRating', () => {
  it('sends the score and the comment, and maps a new rating (201)', async () => {
    const fetch = stubFetch(201, RATED)
    const result = await submitServiceRequestRating('req-1', { score: 4, comment: 'Tidy work' })
    expect(sent(fetch)).toEqual({ url: '/api/marketplace/service-requests/req-1/rating', method: 'POST', body: { score: 4, comment: 'Tidy work' } })
    expect(result).toEqual({
      created: true,
      rating: { requestId: 'req-1', status: 'COMPLETED', canRate: false, rating: { score: 4, comment: 'Tidy work', createdAt: RATING.created_at } },
    })
  })

  it('sends no comment field when there is no comment', async () => {
    const fetch = stubFetch(201, { ...RATED, rating: { ...RATING, comment: null } })
    await submitServiceRequestRating('req-1', { score: 4, comment: null })
    expect(sent(fetch).body).toEqual({ score: 4 })
  })

  it('reports an identical resend (200) as not created', async () => {
    stubFetch(200, RATED)
    expect((await submitServiceRequestRating('req-1', { score: 4, comment: 'Tidy work' })).created).toBe(false)
  })

  it('keeps the backend’s status and code on a refusal', async () => {
    stubFetch(409, { error: 'rating_already_submitted', message: 'already rated' })
    await expect(submitServiceRequestRating('req-1', { score: 1, comment: null })).rejects.toMatchObject({ status: 409, code: 'rating_already_submitted' })
  })

  it('an unreachable backend is a null status', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))))
    await expect(submitServiceRequestRating('req-1', { score: 4, comment: null })).rejects.toMatchObject({ status: null })
  })

  it('a stored rating whose answer can’t be read keeps its 2xx status (read it back)', async () => {
    stubFetch(201, 'not json')
    await expect(submitServiceRequestRating('req-1', { score: 4, comment: null })).rejects.toMatchObject({ status: 201 })
    stubFetch(201, { ...RATED, request_id: 'req-2' })
    await expect(submitServiceRequestRating('req-1', { score: 4, comment: null })).rejects.toMatchObject({ status: 201 })
  })
})

describe('job history ratings', () => {
  it('maps a rated and an unrated job', async () => {
    const rated = { ...JOB, id: 'req-8', rating: RATING }
    stubFetch(200, { worker_id: 'wrk-1', count: 2, jobs: [rated, JOB] })
    const history = await getWorkerJobHistory('wrk-1')
    expect(history.jobs.map((job) => [job.id, job.rating])).toEqual([
      ['req-8', { score: 4, comment: 'Tidy work', createdAt: RATING.created_at }],
      ['req-9', null],
    ])
  })

  it.each([
    ['a job without the rating field', (() => { const { rating: _omit, ...job } = JOB; return job })()],
    ['a rating on a cancelled job', { ...JOB, status: 'CANCELLED', completed_at: null, cancelled_at: 't4', rating: RATING }],
    ['a customer ID in a rating', { ...JOB, rating: { ...RATING, customer_id: 'cus-1' } }],
    ['a customer name in a rating', { ...JOB, rating: { ...RATING, customer_name: 'Asha' } }],
    ['an out-of-range score', { ...JOB, rating: { ...RATING, score: 9 } }],
    ['a comment of only a byte-order mark', { ...JOB, rating: { ...RATING, comment: '﻿ ﻿' } }],
  ])('refuses %s', async (_name, job) => {
    stubFetch(200, { worker_id: 'wrk-1', count: 1, jobs: [job] })
    await expect(getWorkerJobHistory('wrk-1')).rejects.toBeInstanceOf(MarketplaceApiError)
  })
})
