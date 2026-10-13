import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { JobRating, RatingSubmission, ServiceRequestRating, ServiceRequestStatus } from '../lib/types'
import { RatingForm } from './CustomerRating'
import { RatingSummary } from './RatingSummary'
import {
  classifySubmitFailure,
  confirmRating,
  EMPTY_DRAFT,
  loadRating,
  RATING_TEXT,
  runSubmit,
  scoreText,
  stateFromRating,
  validateDraft,
} from './ratings'
import type { RatingApi, RatingDraft, RatingPanelState } from './ratings'
import ratingSource from './CustomerRating.tsx?raw'
import summarySource from './RatingSummary.tsx?raw'
import ratingsSource from './ratings.ts?raw'
import requestsSource from './CustomerRequestsView.tsx?raw'
import historySource from './WorkerJobHistory.tsx?raw'

/**
 * Marketplace M9 in the frontend: the customer rates a completed job once
 * (CustomerRating, on Your requests), and the worker sees the rating in
 * their past jobs. Decisions are tested directly — above all that a rating
 * is never sent twice without the customer asking — and the views are
 * rendered to static markup (the tests run without a DOM) or checked at
 * source level.
 */

const signal = () => new AbortController().signal
const session = () => ({ verify: vi.fn(() => true) })
const apiError = (status: number | null, code: string | null = null) => new MarketplaceApiError('x', status, code)

const STORED: JobRating = { score: 4, comment: 'Tidy work', createdAt: '2026-10-13T10:00:00+00:00' }
const SUBMISSION: RatingSubmission = { score: 4, comment: 'Tidy work' }
const DRAFT: RatingDraft = { score: 4, comment: '  Tidy work ' }

function read(status: ServiceRequestStatus, rating: JobRating | null): ServiceRequestRating {
  return { requestId: 'req-1', status, rating, canRate: status === 'COMPLETED' && rating === null }
}

/** A fake API that counts every call: `submits` answers each POST in turn,
 * `gets` each GET (a value resolves, an Error rejects). */
function fakeApi(submits: Array<ServiceRequestRating | Error>, gets: Array<ServiceRequestRating | Error> = []) {
  const api = {
    submit: vi.fn(async (_requestId: string, _submission: RatingSubmission, _signal: AbortSignal) => {
      const next = submits.shift()
      if (next === undefined) throw new Error('unexpected POST')
      if (next instanceof Error) throw next
      return next
    }),
    get: vi.fn(async (_requestId: string, _signal: AbortSignal) => {
      const next = gets.shift()
      if (next === undefined) throw new Error('unexpected GET')
      if (next instanceof Error) throw next
      return next
    }),
  }
  return api satisfies RatingApi
}

async function submit(api: RatingApi, draft = DRAFT, submission = SUBMISSION, s = session()) {
  const seen: RatingPanelState[] = []
  const final = await runSubmit(api, s, 'req-1', draft, submission, signal(), (state) => seen.push(state))
  return { final, seen }
}

// ---------------------------------------------------------------------------
// 1–2. What a request shows
// ---------------------------------------------------------------------------

describe('which requests offer the form', () => {
  it('a completed, unrated request shows an empty form', () => {
    expect(stateFromRating(read('COMPLETED', null))).toEqual({ step: 'form', draft: EMPTY_DRAFT, errors: {}, notice: null })
  })

  it('a rated request shows its rating, never the form', () => {
    expect(stateFromRating(read('COMPLETED', STORED))).toEqual({ step: 'saved', rating: STORED, note: null })
  })

  it.each(['OPEN', 'REQUESTED', 'ACCEPTED', 'CANCELLED'] as const)('a %s request shows no form', (status) => {
    expect(stateFromRating(read(status, null))).toEqual({ step: 'not-ratable', message: null })
  })

  it('Your requests mounts the panel only for COMPLETED requests', () => {
    expect(requestsSource).toContain("{request.status === 'COMPLETED' ? <CustomerRating requestId={request.id} session={session} /> : null}")
    expect(requestsSource.match(/<CustomerRating /g)).toHaveLength(1)
  })

  it('loads the rating; a lost session, a missing request and a failure', async () => {
    expect(await loadRating(fakeApi([], [read('COMPLETED', null)]), session(), 'req-1', signal())).toMatchObject({ step: 'form' })
    const s = session()
    expect(await loadRating(fakeApi([], [apiError(401, 'not_authenticated')]), s, 'req-1', signal())).toEqual({
      step: 'load-failed', message: RATING_TEXT.loadSessionLost,
    })
    expect(s.verify).toHaveBeenCalled()
    expect(await loadRating(fakeApi([], [apiError(404, 'service_request_not_found')]), session(), 'req-1', signal())).toEqual({
      step: 'not-ratable', message: RATING_TEXT.notFound,
    })
    expect(await loadRating(fakeApi([], [apiError(null)]), session(), 'req-1', signal())).toEqual({
      step: 'load-failed', message: RATING_TEXT.loadFailed,
    })
  })
})

// ---------------------------------------------------------------------------
// 3–4. Validation: the backend's rules
// ---------------------------------------------------------------------------

describe('validating a rating', () => {
  it.each([1, 2, 3, 4, 5])('accepts a score of %i', (score) => {
    expect(validateDraft({ score, comment: '' })).toEqual({ submission: { score, comment: null } })
  })

  it.each([null, 0, 6, -1, 2.5, Number.NaN])('refuses a score of %s', (score) => {
    const result = validateDraft({ score, comment: '' })
    expect('errors' in result && result.errors.score).toBe('Choose a score from 1 to 5.')
  })

  it('an empty comment is no comment; a comment is trimmed', () => {
    expect(validateDraft({ score: 3, comment: '' })).toEqual({ submission: { score: 3, comment: null } })
    expect(validateDraft({ score: 3, comment: '\n  Good job\t ' })).toEqual({ submission: { score: 3, comment: 'Good job' } })
    expect(validateDraft({ score: 3, comment: 'Line one\nLine two' })).toEqual({ submission: { score: 3, comment: 'Line one\nLine two' } })
  })

  it('trims a byte-order mark like whitespace, as the backend does, and keeps one inside the text', () => {
    expect(validateDraft({ score: 3, comment: '﻿Good job﻿' })).toEqual({ submission: { score: 3, comment: 'Good job' } })
    expect(validateDraft({ score: 3, comment: 'Go﻿od' })).toEqual({ submission: { score: 3, comment: 'Go﻿od' } })
  })

  it.each([' ', '   ', '\n\t', '　', '﻿', ' ﻿\n'])('refuses a comment of only whitespace (%j)', (comment) => {
    const result = validateDraft({ score: 3, comment })
    expect('errors' in result && result.errors.comment).toMatch(/only spaces/)
  })

  it('allows 500 characters after trimming, and no more', () => {
    expect(validateDraft({ score: 3, comment: 'x'.repeat(500) })).toEqual({ submission: { score: 3, comment: 'x'.repeat(500) } })
    expect(validateDraft({ score: 3, comment: `  ${'x'.repeat(500)}  ` })).toEqual({ submission: { score: 3, comment: 'x'.repeat(500) } })
    const over = validateDraft({ score: 3, comment: 'x'.repeat(501) })
    expect('errors' in over && over.errors.comment).toMatch(/500 characters/)
  })

  it('counts characters as the backend does (an emoji is one)', () => {
    expect(validateDraft({ score: 3, comment: '👍'.repeat(500) })).toEqual({ submission: { score: 3, comment: '👍'.repeat(500) } })
    expect('errors' in validateDraft({ score: 3, comment: '👍'.repeat(501) })).toBe(true)
  })

  it('refuses text the marketplace can’t store', () => {
    const result = validateDraft({ score: 3, comment: 'bad \ud800 text' })
    expect('errors' in result && result.errors.comment).toMatch(/can’t be saved/)
  })

  it('reports both problems at once', () => {
    expect(validateDraft({ score: null, comment: '  ' })).toEqual({
      errors: { score: 'Choose a score from 1 to 5.', comment: 'A comment can’t be only spaces. Write something, or leave it empty.' },
    })
  })
})

// ---------------------------------------------------------------------------
// 5–6. Sending
// ---------------------------------------------------------------------------

describe('sending a rating', () => {
  it('a stored rating replaces the form, after exactly one POST', async () => {
    const api = fakeApi([read('COMPLETED', STORED)])
    const { final, seen } = await submit(api)
    expect(final).toEqual({ step: 'saved', rating: STORED, note: null })
    expect(api.submit).toHaveBeenCalledTimes(1)
    expect(api.submit.mock.calls[0].slice(0, 2)).toEqual(['req-1', SUBMISSION])
    expect(api.get).not.toHaveBeenCalled()
    expect(seen).toEqual([])
  })

  it('an identical resend’s answer (the original rating) is shown the same way', async () => {
    const original = { ...STORED, createdAt: '2026-10-13T09:00:00+00:00' }
    const { final } = await submit(fakeApi([read('COMPLETED', original)]))
    expect(final).toEqual({ step: 'saved', rating: original, note: null })
  })

  it('a different rating already stored is read back and shown, with a note', async () => {
    const earlier = { ...STORED, score: 2, comment: null }
    const api = fakeApi([apiError(409, 'rating_already_submitted')], [read('COMPLETED', earlier)])
    const { final } = await submit(api)
    expect(final).toEqual({ step: 'saved', rating: earlier, note: RATING_TEXT.alreadyRated })
    expect(api.submit).toHaveBeenCalledTimes(1)
  })

  it.each([
    ['a 400', apiError(400, 'invalid_field'), { step: 'form', draft: DRAFT, errors: {}, notice: RATING_TEXT.refused(400) }],
    ['a 403 CSRF refusal', apiError(403, 'cross_origin_request'), { step: 'form', draft: DRAFT, errors: {}, notice: RATING_TEXT.refused(403) }],
    ['a request that isn’t completed', apiError(409, 'request_not_completed'), { step: 'not-ratable', message: RATING_TEXT.notCompleted }],
    ['a missing request', apiError(404, 'service_request_not_found'), { step: 'not-ratable', message: RATING_TEXT.notFound }],
  ])('%s is a definite refusal: no read-back, no resend', async (_name, error, expected) => {
    const api = fakeApi([error])
    const { final, seen } = await submit(api)
    expect(final).toEqual(expected)
    expect(api.submit).toHaveBeenCalledTimes(1)
    expect(api.get).not.toHaveBeenCalled()
    expect(seen).toEqual([])
  })

  it('classifies only unreachable, 5xx and unreadable-2xx answers as unknown', () => {
    for (const error of [apiError(null), apiError(500, 'internal_error'), apiError(503), apiError(201), apiError(200), new TypeError('x')]) {
      expect(classifySubmitFailure(error, session())).toEqual({ kind: 'unknown' })
    }
    for (const error of [apiError(400, 'invalid_field'), apiError(409, 'rating_already_submitted'), apiError(404, 'service_request_not_found')]) {
      expect(classifySubmitFailure(error, session()).kind).not.toBe('unknown')
    }
  })
})

// ---------------------------------------------------------------------------
// 7–9. Unknown outcomes: read back, never resend by itself
// ---------------------------------------------------------------------------

describe('an unknown outcome', () => {
  it.each([
    ['unreachable', apiError(null)],
    ['a 500 after the write', apiError(500, 'internal_error')],
    ['an unreadable 201', apiError(201)],
  ])('(%s) is read back; a stored rating is then shown', async (_name, error) => {
    const api = fakeApi([error], [read('COMPLETED', STORED)])
    const { final, seen } = await submit(api)
    expect(seen).toEqual([{ step: 'checking', draft: DRAFT, submission: SUBMISSION }])
    expect(final).toEqual({ step: 'saved', rating: STORED, note: null })
    expect(api.submit).toHaveBeenCalledTimes(1)
    expect(api.get).toHaveBeenCalledTimes(1)
  })

  it('when the read finds no rating, offers the same rating again — sent only by an explicit second call', async () => {
    const api = fakeApi([apiError(null), read('COMPLETED', STORED)], [read('COMPLETED', null)])
    const { final } = await submit(api)
    expect(final).toEqual({ step: 'not-saved', draft: DRAFT, submission: SUBMISSION })
    expect(api.submit).toHaveBeenCalledTimes(1) // nothing was resent

    // The customer presses "Send the same rating again": the very same rating.
    const again = await submit(api, (final as { draft: RatingDraft }).draft, (final as { submission: RatingSubmission }).submission)
    expect(again.final).toEqual({ step: 'saved', rating: STORED, note: null })
    expect(api.submit).toHaveBeenCalledTimes(2)
    expect(api.submit.mock.calls[1][1]).toEqual(api.submit.mock.calls[0][1])
  })

  it('when the read fails too, keeps the rating unconfirmed; checking again only reads', async () => {
    const api = fakeApi([apiError(null)], [apiError(null), apiError(503), read('COMPLETED', STORED)])
    const { final } = await submit(api)
    expect(final).toEqual({ step: 'unconfirmed', draft: DRAFT, submission: SUBMISSION, message: RATING_TEXT.unconfirmed })

    // "Check again", twice: GETs only.
    const second = await confirmRating(api, session(), 'req-1', DRAFT, SUBMISSION, signal())
    expect(second).toMatchObject({ step: 'unconfirmed' })
    const third = await confirmRating(api, session(), 'req-1', DRAFT, SUBMISSION, signal())
    expect(third).toEqual({ step: 'saved', rating: STORED, note: null })
    expect(api.submit).toHaveBeenCalledTimes(1)
    expect(api.get).toHaveBeenCalledTimes(3)
  })

  it('a session lost during the read-back keeps the rating unconfirmed and re-checks the session', async () => {
    const s = session()
    const api = fakeApi([apiError(null)], [apiError(401, 'not_authenticated')])
    const { final } = await submit(api, DRAFT, SUBMISSION, s)
    expect(final).toEqual({ step: 'unconfirmed', draft: DRAFT, submission: SUBMISSION, message: RATING_TEXT.unconfirmedSession })
    expect(s.verify).toHaveBeenCalled()
    expect(api.submit).toHaveBeenCalledTimes(1)
  })

  it('a request that is no longer ratable is explained, and nothing is offered', async () => {
    const api = fakeApi([apiError(null)], [read('CANCELLED', null)])
    expect((await submit(api)).final).toEqual({ step: 'not-ratable', message: RATING_TEXT.notCompleted })
  })

  it('leaving the page stops everything: nothing is applied or sent', async () => {
    const controller = new AbortController()
    const api = fakeApi([apiError(null)], [read('COMPLETED', null)])
    api.submit.mockImplementationOnce(async () => {
      controller.abort()
      throw apiError(null)
    })
    const seen: RatingPanelState[] = []
    expect(await runSubmit(api, session(), 'req-1', DRAFT, SUBMISSION, controller.signal, (state) => seen.push(state))).toBeNull()
    expect(api.get).not.toHaveBeenCalled()
    expect(seen).toEqual([])
  })
})

// ---------------------------------------------------------------------------
// 10. Sessions
// ---------------------------------------------------------------------------

describe('a lost session', () => {
  it.each([
    [401, 'not_authenticated'],
    [403, 'wrong_role'],
  ])('(%i %s) keeps the draft, re-checks the session, and sends nothing else', async (status, code) => {
    const s = session()
    const api = fakeApi([apiError(status, code)])
    const { final } = await submit(api, DRAFT, SUBMISSION, s)
    expect(final).toEqual({ step: 'form', draft: DRAFT, errors: {}, notice: RATING_TEXT.sessionLost })
    expect(s.verify).toHaveBeenCalledTimes(1)
    expect(api.submit).toHaveBeenCalledTimes(1)
    expect(api.get).not.toHaveBeenCalled()
  })
})

// ---------------------------------------------------------------------------
// The views
// ---------------------------------------------------------------------------

const render = (element: Parameters<typeof renderToStaticMarkup>[0]) => renderToStaticMarkup(element)
const noop = () => {}

describe('the rating form', () => {
  const form = (state: Extract<RatingPanelState, { step: 'form' | 'submitting' }>) =>
    render(createElement(RatingForm, { state, onEdit: noop, onSubmit: noop }))

  it('is one radio group of five scores, a comment box, the privacy warning and a counter', () => {
    const html = form({ step: 'form', draft: { score: 3, comment: 'Good' }, errors: {}, notice: null })
    const radios = html.match(/<input type="radio"[^>]*>/g) ?? []
    expect(radios).toHaveLength(5)
    expect(new Set(radios.map((radio) => radio.match(/name="([^"]+)"/)?.[1])).size).toBe(1)
    expect(radios.filter((radio) => radio.includes('checked=""'))).toEqual([expect.stringContaining('value="3"')])
    expect(html).toMatch(/<fieldset[^>]*><legend[^>]*>Rate this job<\/legend>/)
    expect(html).toContain('<textarea')
    expect(html).toContain(RATING_TEXT.privacy.replace(/’/g, '’'))
    expect(html).toContain('4 / 500 characters')
    expect(html).toContain('>Send rating</button>')
    expect(html).not.toContain('maxLength')
  })

  it('shows errors, and marks the comment invalid', () => {
    const html = form({ step: 'form', draft: { score: null, comment: '  ' }, errors: { score: 'Choose a score from 1 to 5.', comment: 'too long' }, notice: null })
    expect(html).toContain('Choose a score from 1 to 5.')
    expect(html).toContain('aria-invalid="true"')
  })

  it('is locked while sending, so it can’t be sent twice', () => {
    const html = form({ step: 'submitting', draft: DRAFT, submission: SUBMISSION })
    expect(html).toMatch(/<fieldset[^>]*disabled=""/)
    expect(html).toMatch(/<textarea[^>]*disabled=""/)
    expect(html).toMatch(/<button type="submit"[^>]*disabled=""[^>]*>Sending…<\/button>/)
  })
})

describe('a stored rating', () => {
  it('shows the score and the comment, as text', () => {
    const html = render(createElement(RatingSummary, { rating: STORED, title: 'Your rating' }))
    expect(html).toContain('Your rating')
    expect(html).toContain(scoreText(4))
    expect(html).toContain('Tidy work')
  })

  it('renders a hostile comment as escaped text, never markup', () => {
    const comment = '<img src=x onerror="alert(1)"><script>alert(2)</script>'
    const html = render(createElement(RatingSummary, { rating: { ...STORED, comment }, title: 'The customer’s rating' }))
    expect(html).not.toContain('<img')
    expect(html).not.toContain('<script')
    expect(html).toContain('&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&lt;script&gt;')
  })

  it('shows no comment area for a rating without one', () => {
    const html = render(createElement(RatingSummary, { rating: { ...STORED, comment: null }, title: 'Your rating' }))
    expect(html).toContain(scoreText(4))
    expect(html).not.toContain('ratingComment')
  })

  it('no rating code injects HTML', () => {
    for (const source of [ratingSource, summarySource, ratingsSource, historySource, requestsSource]) {
      expect(source).not.toMatch(/dangerouslySetInnerHTML|innerHTML|insertAdjacentHTML/)
    }
  })
})

// ---------------------------------------------------------------------------
// The panel's wiring: one POST per press, and only from the customer
// ---------------------------------------------------------------------------

describe('the panel never sends by itself', () => {
  it('sends only from the form submit and the explicit "send again" button', () => {
    expect(ratingSource.match(/void send\(/g)).toHaveLength(2)
    expect(ratingSource).toContain('if (state.step === \'not-saved\') void send(state.draft, state.submission)')
    expect(ratingSource).toMatch(/function submitForm\(event: FormEvent<HTMLFormElement>\) \{\s*event\.preventDefault\(\)\s*if \(state\.step !== 'form'\) return/)
    expect(ratingSource.match(/runSubmit\(/g)).toHaveLength(1)
  })

  it('guards against a second send before React re-renders', () => {
    expect(ratingSource).toMatch(/async function send\([^)]*\) \{\s*if \(busyRef\.current\) return\s*busyRef\.current = true/)
  })

  it('"Check again" reads; it never posts', () => {
    const check = ratingSource.slice(ratingSource.indexOf('async function checkAgain('), ratingSource.indexOf('function edit('))
    expect(check).toContain('confirmRating(')
    expect(check).not.toMatch(/send\(|runSubmit|submit\(/)
  })

  it('has no timers or automatic retries', () => {
    for (const source of [ratingSource, ratingsSource]) expect(source).not.toMatch(/setTimeout|setInterval|retry\(/)
  })
})

// ---------------------------------------------------------------------------
// 11, 13. The worker's past jobs
// ---------------------------------------------------------------------------

describe('the worker’s past jobs', () => {
  it('shows a rating only on a completed job that has one', () => {
    expect(historySource).toContain(
      "{job.status === 'COMPLETED' && job.rating !== null ? <RatingSummary rating={job.rating} title=\"The customer’s rating\" /> : null}",
    )
  })

  it('still shows nothing about the customer', () => {
    for (const source of [historySource, summarySource]) expect(source).not.toMatch(/customer(Id|Name|_id|_name)|phone|requestedWorkerId/i)
  })
})
