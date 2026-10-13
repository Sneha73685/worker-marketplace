import { useEffect, useId, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import type { RatingSubmission } from '../lib/types'
import { RatingSummary } from './RatingSummary'
import {
  commentLength,
  confirmRating,
  loadRating,
  RATING_API,
  RATING_COMMENT_MAX,
  RATING_SCORES,
  RATING_TEXT,
  runSubmit,
  SCORE_LABEL,
  scoreText,
  validateDraft,
} from './ratings'
import type { RatingApi, RatingDraft, RatingPanelState } from './ratings'
import styles from './Marketplace.module.css'

/**
 * The customer's rating of one COMPLETED request (Marketplace M9), on Your
 * requests: the stored rating if there is one, else — only while the
 * request can be rated — the form. The decisions live in ratings.ts.
 *
 * Sending is the customer's action only, one POST per press, and never
 * while one is in flight. If its outcome is unknown the rating is read back
 * (a GET); after that only the customer can send it again, unchanged, or
 * check again. A pending rating lives in this view until it is resolved.
 */
export function CustomerRating({ requestId, session, api = RATING_API }: { requestId: string; session: { verify(): boolean }; api?: RatingApi }) {
  const [state, setState] = useState<RatingPanelState>({ step: 'loading' })
  const controllerRef = useRef<AbortController | null>(null)
  // Set before any await: a second press can't start a second POST, even
  // before React has re-rendered the disabled button.
  const busyRef = useRef(false)

  useEffect(() => {
    void load()
    return () => controllerRef.current?.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  /** A new controller; a newer call (or leaving the page) aborts the older
   * one, whose answer is then never applied. */
  function freshSignal() {
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    return controller.signal
  }

  async function load() {
    if (busyRef.current) return
    const signal = freshSignal()
    setState({ step: 'loading' })
    const next = await loadRating(api, session, requestId, signal)
    if (next) setState(next)
  }

  async function send(draft: RatingDraft, submission: RatingSubmission) {
    if (busyRef.current) return
    busyRef.current = true
    const signal = freshSignal()
    setState({ step: 'submitting', draft, submission })
    try {
      const next = await runSubmit(api, session, requestId, draft, submission, signal, setState)
      if (next) setState(next)
    } finally {
      busyRef.current = false
    }
  }

  function submitForm(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (state.step !== 'form') return
    const result = validateDraft(state.draft)
    if ('errors' in result) {
      setState({ ...state, errors: result.errors, notice: null })
      return
    }
    void send(state.draft, result.submission)
  }

  /** "Send the same rating again": only after a read confirmed nothing was stored. */
  function sendAgain() {
    if (state.step === 'not-saved') void send(state.draft, state.submission)
  }

  /** "Check again": a GET only — never a POST. */
  async function checkAgain() {
    if (state.step !== 'unconfirmed' || busyRef.current) return
    busyRef.current = true
    const { draft, submission } = state
    const signal = freshSignal()
    setState({ step: 'checking', draft, submission })
    try {
      const next = await confirmRating(api, session, requestId, draft, submission, signal)
      if (next) setState(next)
    } finally {
      busyRef.current = false
    }
  }

  function edit(change: Partial<RatingDraft>) {
    setState((current) =>
      current.step === 'form'
        ? {
            ...current,
            draft: { ...current.draft, ...change },
            errors: { ...current.errors, ...('score' in change ? { score: undefined } : {}), ...('comment' in change ? { comment: undefined } : {}) },
          }
        : current,
    )
  }

  switch (state.step) {
    case 'loading':
      return <p className={styles.detailNote}>Checking this job’s rating…</p>
    case 'load-failed':
      return (
        <div className={styles.ratingPanel}>
          <p className={styles.cardError} role="alert">
            {state.message}
          </p>
          <div className={styles.actions}>
            <button type="button" className={styles.secondaryButton} onClick={() => void load()}>
              Try again
            </button>
          </div>
        </div>
      )
    case 'not-ratable':
      return state.message ? (
        <p className={styles.notice} role="status">
          {state.message}
        </p>
      ) : null
    case 'saved':
      return (
        <div className={styles.ratingPanel}>
          {state.note ? (
            <p className={styles.notice} role="status">
              {state.note}
            </p>
          ) : null}
          <RatingSummary rating={state.rating} title="Your rating" />
          <p className={styles.fieldHint}>{RATING_TEXT.final}</p>
        </div>
      )
    case 'form':
    case 'submitting':
      return <RatingForm state={state} onEdit={edit} onSubmit={submitForm} />
    case 'checking':
      return (
        <div className={styles.ratingPanel} aria-busy="true">
          <p className={styles.notice} role="status">
            {RATING_TEXT.checking}
          </p>
          <PendingRating submission={state.submission} />
        </div>
      )
    case 'unconfirmed':
      return (
        <div className={styles.ratingPanel}>
          <p className={styles.cardError} role="alert">
            {state.message}
          </p>
          <PendingRating submission={state.submission} />
          <div className={styles.actions}>
            <button type="button" className={styles.secondaryButton} onClick={() => void checkAgain()}>
              Check again
            </button>
          </div>
        </div>
      )
    case 'not-saved':
      return (
        <div className={styles.ratingPanel}>
          <p className={styles.notice} role="status">
            {RATING_TEXT.notSaved}
          </p>
          <PendingRating submission={state.submission} />
          <div className={styles.actions}>
            <button type="button" className={styles.primaryButton} onClick={sendAgain}>
              Send the same rating again
            </button>
          </div>
        </div>
      )
  }
}

/** A rating that was sent but isn't confirmed as stored. Text only. */
function PendingRating({ submission }: { submission: RatingSubmission }) {
  return (
    <div className={styles.ratingSummary}>
      <p className={styles.ratingTitle}>The rating you sent</p>
      <p className={styles.ratingScore}>{scoreText(submission.score)}</p>
      {submission.comment !== null ? <p className={styles.ratingComment}>{submission.comment}</p> : null}
    </div>
  )
}

export function RatingForm({
  state,
  onEdit,
  onSubmit,
}: {
  state: Extract<RatingPanelState, { step: 'form' | 'submitting' }>
  onEdit: (change: Partial<RatingDraft>) => void
  onSubmit: (event: FormEvent<HTMLFormElement>) => void
}) {
  const baseId = useId()
  const sending = state.step === 'submitting'
  const { draft } = state
  const errors = state.step === 'form' ? state.errors : {}
  const notice = state.step === 'form' ? state.notice : null
  const length = commentLength(draft.comment)
  const ids = {
    legend: `${baseId}-legend`,
    scoreError: `${baseId}-score-error`,
    comment: `${baseId}-comment`,
    privacy: `${baseId}-privacy`,
    count: `${baseId}-count`,
    commentError: `${baseId}-comment-error`,
  }
  return (
    <form className={styles.ratingPanel} onSubmit={onSubmit} noValidate aria-busy={sending}>
      <fieldset className={styles.scoreGroup} disabled={sending} aria-describedby={errors.score ? ids.scoreError : undefined}>
        <legend className={styles.label} id={ids.legend}>
          Rate this job
        </legend>
        <div className={styles.scoreOptions}>
          {RATING_SCORES.map((score) => (
            <label key={score} className={styles.scoreOption}>
              <input
                type="radio"
                className="visually-hidden"
                name={`${baseId}-score`}
                value={score}
                checked={draft.score === score}
                onChange={() => onEdit({ score })}
              />
              <span>
                {score} <span className={styles.scoreWord}>{SCORE_LABEL[score]}</span>
              </span>
            </label>
          ))}
        </div>
        {errors.score ? (
          <p className={styles.fieldError} id={ids.scoreError}>
            {errors.score}
          </p>
        ) : null}
      </fieldset>

      <div className={styles.field}>
        <label className={styles.label} htmlFor={ids.comment}>
          Comment <span className={styles.optional}>(optional)</span>
        </label>
        <textarea
          id={ids.comment}
          className={styles.textarea}
          rows={3}
          value={draft.comment}
          onChange={(event) => onEdit({ comment: event.target.value })}
          disabled={sending}
          aria-invalid={errors.comment ? true : undefined}
          aria-describedby={[ids.privacy, ids.count, errors.comment ? ids.commentError : null].filter(Boolean).join(' ')}
        />
        <p className={styles.ratingPrivacy} id={ids.privacy} role="note">
          {RATING_TEXT.privacy}
        </p>
        <p className={styles.fieldHint} id={ids.count} data-over={length > RATING_COMMENT_MAX ? 'true' : undefined}>
          {length} / {RATING_COMMENT_MAX} characters
        </p>
        {errors.comment ? (
          <p className={styles.fieldError} id={ids.commentError}>
            {errors.comment}
          </p>
        ) : null}
      </div>

      {notice ? (
        <p className={styles.cardError} role="alert">
          {notice}
        </p>
      ) : null}

      <div className={styles.actions}>
        <button type="submit" className={styles.primaryButton} disabled={sending} aria-busy={sending}>
          {sending ? 'Sending…' : 'Send rating'}
        </button>
        <span className={styles.fieldHint}>{RATING_TEXT.final}</span>
      </div>
    </form>
  )
}
