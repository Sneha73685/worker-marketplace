import { MarketplaceApiError } from '../lib/api'
import type { SignedInAccount, SignUpInput } from '../lib/types'

/**
 * The marketplace's sign-in state, independent of React (SessionProvider
 * wraps it). The browser holds the session as an HttpOnly cookie; this
 * module only ever holds what GET /api/marketplace/auth/me (or a sign-in)
 * returned — the validated SignedInAccount — and never a password, token,
 * phone number or cookie value.
 *
 * This state only decides what the browser shows: the marketplace's
 * business endpoints check the session themselves, acting only for the
 * signed-in customer (M3) or worker (M4).
 */

export type SessionState =
  /** Not known yet: a restore has not finished (or not started). */
  | { status: 'loading' }
  /** /auth/me said nobody is signed in, or a sign-out was confirmed. */
  | { status: 'anonymous' }
  | { status: 'authenticated'; account: SignedInAccount }
  /** The sign-in could not be checked; `retry` asks again. Never "signed out". */
  | { status: 'unavailable'; message: string }

export interface SessionModel {
  state: SessionState
  /** The token of the restore in flight, or null. A result is applied only
   * while its token is still this one. */
  restoring: number | null
  /** When /auth/me last answered (ms), for spacing out visibility rechecks. */
  checkedAt: number | null
}

export const INITIAL_SESSION: SessionModel = { state: { status: 'loading' }, restoring: null, checkedAt: null }

export type SessionEvent =
  | { type: 'restore-started'; token: number }
  | { type: 'restore-succeeded'; token: number; account: SignedInAccount | null; at: number }
  | { type: 'restore-failed'; token: number; message: string; at: number }
  /** Aborted (unmount, a newer action): not an answer, so nothing is learned. */
  | { type: 'restore-cancelled'; token: number }
  | { type: 'signed-in'; account: SignedInAccount }
  | { type: 'signed-out' }

/**
 * Pure transitions. A restore result whose token is no longer the one in
 * flight is ignored — a sign-in or sign-out clears the token, so an older
 * /auth/me answer can never resurrect or replace a newer identity.
 *
 * A restore while the state is already known (a visibility recheck)
 * keeps showing that state until the answer arrives; if that recheck
 * fails, the known state stays (a transient error neither signs anyone
 * out nor in). Only a first restore, or a retry, can fail to `unavailable`.
 */
export function sessionReducer(model: SessionModel, event: SessionEvent): SessionModel {
  switch (event.type) {
    case 'restore-started': {
      const background = model.state.status === 'authenticated' || model.state.status === 'anonymous'
      return { ...model, restoring: event.token, state: background ? model.state : { status: 'loading' } }
    }
    case 'restore-succeeded':
      if (model.restoring !== event.token) return model
      return {
        restoring: null,
        checkedAt: event.at,
        state: event.account ? { status: 'authenticated', account: event.account } : { status: 'anonymous' },
      }
    case 'restore-failed': {
      if (model.restoring !== event.token) return model
      const known = model.state.status === 'authenticated' || model.state.status === 'anonymous'
      return { restoring: null, checkedAt: event.at, state: known ? model.state : { status: 'unavailable', message: event.message } }
    }
    case 'restore-cancelled':
      return model.restoring === event.token ? { ...model, restoring: null } : model
    case 'signed-in':
      return { ...model, restoring: null, state: { status: 'authenticated', account: event.account } }
    case 'signed-out':
      return { ...model, restoring: null, state: { status: 'anonymous' } }
  }
}

/** Why a restore might start. */
export type RestoreReason =
  /** A marketplace consumer needs to know: only when nothing is known yet. */
  | 'initial'
  /** The user asked to try again after `unavailable`. */
  | 'retry'
  /** The page became visible again: recheck a known state, at most every VISIBILITY_RECHECK_MS. */
  | 'visibility'
  /** A sign-out failed: find out what the server now says. */
  | 'verify'

/** Rechecks on visibility are spaced out so switching tabs does not hammer /auth/me. */
export const VISIBILITY_RECHECK_MS = 60_000

/** Whether a restore should start now. Never while one is in flight, and
 * never on its own after a failure (`unavailable` waits for `retry`), so
 * there is no automatic retry loop. */
export function shouldRestore(model: SessionModel, reason: RestoreReason, now: number): boolean {
  if (model.restoring !== null) return false
  const status = model.state.status
  switch (reason) {
    case 'initial':
      return status === 'loading'
    case 'retry':
      return status === 'unavailable'
    case 'visibility':
      return (status === 'authenticated' || status === 'anonymous') && (model.checkedAt === null || now - model.checkedAt >= VISIBILITY_RECHECK_MS)
    case 'verify':
      return true
  }
}

/** A safe, user-facing message for a failed check: never the raw error. */
export function restoreFailureMessage(error: unknown): string {
  if (error instanceof MarketplaceApiError && error.status !== null) {
    return `The marketplace couldn’t check your sign-in right now (error ${error.status}). Please try again.`
  }
  return 'We couldn’t check whether you’re signed in. Check your connection and try again.'
}

// ---------------------------------------------------------------------------
// Visibility
// ---------------------------------------------------------------------------

/** The part of `document` the visibility recheck needs (a stub in tests). */
export interface VisibilitySource {
  readonly visibilityState: DocumentVisibilityState
  addEventListener(type: 'visibilitychange', listener: () => void): void
  removeEventListener(type: 'visibilitychange', listener: () => void): void
}

/** Calls `onVisible` each time `source` becomes visible; returns the unsubscribe. */
export function watchVisibility(source: VisibilitySource, onVisible: () => void): () => void {
  const listener = () => {
    if (source.visibilityState === 'visible') onVisible()
  }
  source.addEventListener('visibilitychange', listener)
  return () => source.removeEventListener('visibilitychange', listener)
}

// ---------------------------------------------------------------------------
// Controller: the model plus the API calls, still without React
// ---------------------------------------------------------------------------

/** `promise`'s value, or null once `signal` aborts (the caller stops
 * waiting; the shared check itself carries on). */
function untilAborted<T>(promise: Promise<T>, signal: AbortSignal): Promise<T | null> {
  return new Promise((resolve) => {
    const onAbort = () => resolve(null)
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then((value) => {
      signal.removeEventListener('abort', onAbort)
      resolve(signal.aborted ? null : value)
    })
  })
}

/** The API calls the session needs (lib/api in the app, fakes in tests). */
export interface SessionApi {
  getCurrentAccount(signal?: AbortSignal): Promise<SignedInAccount | null>
  signIn(phone: string, password: string, signal?: AbortSignal): Promise<SignedInAccount>
  signUp(input: SignUpInput, signal?: AbortSignal): Promise<SignedInAccount>
  signOut(signal?: AbortSignal): Promise<void>
}

export type SignOutResult = { ok: true } | { ok: false; error: unknown }

/** Who a fresh /auth/me said is signed in, compared with one account
 * (SessionController.confirmAccount). 'unknown' whenever that could not be
 * established by a check started for the purpose: it never means "someone
 * else". */
export type AccountCheck = 'confirmed' | 'not-this-account' | 'unknown'

/** How one restore ended: answered (and whether that answer was applied,
 * i.e. not made stale by a newer sign-in or sign-out), or not answered at
 * all (failed or aborted). */
type RestoreResult = { kind: 'answered'; account: SignedInAccount | null; applied: boolean } | { kind: 'unanswered' }

/**
 * Owns one SessionModel and runs restores and sign-in/sign-out against a
 * SessionApi. It makes no request until something asks: `attachConsumer`
 * (a marketplace screen mounting), `retry`, a visibility recheck, or a
 * sign-in/up/out. At most one restore runs at a time; a SUCCESSFUL
 * sign-in, sign-up or sign-out aborts it and makes its answer stale (a
 * failed one leaves it running). While inactive (provider unmounted)
 * nothing runs and no answer is applied.
 */
export class SessionController {
  private model: SessionModel = INITIAL_SESSION
  private readonly listeners = new Set<() => void>()
  private nextToken = 0
  private inFlight: { token: number; controller: AbortController } | null = null
  private active = true
  private consumers = 0
  private unwatch: (() => void) | null = null
  private readonly api: SessionApi
  private readonly clock: () => number

  constructor(api: SessionApi, clock: () => number = () => Date.now()) {
    this.api = api
    this.clock = clock
  }

  getModel = (): SessionModel => this.model

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private dispatch(event: SessionEvent) {
    const next = sessionReducer(this.model, event)
    if (next === this.model) return
    this.model = next
    for (const listener of this.listeners) listener()
  }

  private start(reason: RestoreReason): boolean {
    return this.run(reason) !== null
  }

  /** Start a restore if one may start now (see `start`); null if not. The
   * promise says how THIS restore ended; it never rejects. */
  private run(reason: RestoreReason): Promise<RestoreResult> | null {
    if (!this.active || !shouldRestore(this.model, reason, this.clock())) return null
    const token = ++this.nextToken
    const controller = new AbortController()
    this.inFlight = { token, controller }
    this.dispatch({ type: 'restore-started', token })
    return this.api.getCurrentAccount(controller.signal).then(
      (account): RestoreResult => {
        // Applied only if no newer sign-in, sign-out or abort replaced it.
        const applied = this.active && this.model.restoring === token
        if (this.active) this.dispatch({ type: 'restore-succeeded', token, account, at: this.clock() })
        return { kind: 'answered', account, applied }
      },
      (error: unknown): RestoreResult => {
        if (controller.signal.aborted) {
          // An abort is not an answer: never a failure, never "signed out".
          this.dispatch({ type: 'restore-cancelled', token })
        } else if (this.active) {
          this.dispatch({ type: 'restore-failed', token, message: restoreFailureMessage(error), at: this.clock() })
        }
        return { kind: 'unanswered' }
      },
    ).finally(() => {
      if (this.inFlight?.token === token) this.inFlight = null
    })
  }

  /** Abort the restore in flight. Its token is released synchronously, so
   * a restore can start again at once (StrictMode's immediate remount);
   * the late rejection from the abort is then a stale no-op. */
  private cancelRestore() {
    const current = this.inFlight
    if (!current) return
    this.inFlight = null
    this.dispatch({ type: 'restore-cancelled', token: current.token })
    current.controller.abort()
  }

  /** A marketplace consumer mounted: restore if nothing is known yet, and
   * recheck on visibility while any consumer stays mounted. Returns the
   * detach for its unmount. Safe under StrictMode's mount → unmount → mount. */
  attachConsumer(visibility?: VisibilitySource): () => void {
    this.consumers += 1
    if (this.consumers === 1 && visibility) this.unwatch = watchVisibility(visibility, () => this.recheckOnVisible())
    this.start('initial')
    let attached = true
    return () => {
      if (!attached) return
      attached = false
      this.consumers -= 1
      if (this.consumers === 0) {
        this.unwatch?.()
        this.unwatch = null
      }
    }
  }

  /** Ask again after `unavailable`. */
  retry(): boolean {
    return this.start('retry')
  }

  /** Ask /auth/me who is signed in now, because a business call said the
   * session this page acts for is gone or belongs to someone else
   * (access.ts `sessionLost`). The existing 'verify' restore: never a
   * second one while one is in flight; a known state keeps showing until
   * the answer arrives; a failure never signs anyone out; an answer made
   * stale by a newer sign-in or sign-out is ignored. It re-reads the
   * identity only — it never retries the call that failed, and it touches
   * no stored submission or saved request. Returns whether it started. */
  verify(): boolean {
    return this.start('verify')
  }

  /** Whether `accountId` is the account signed in NOW — asked because a
   * business answer (a 404 that would release a saved record) only
   * describes whoever the browser's shared session cookie belongs to.
   *
   * It is `verify()` with its answer reported: it starts the same 'verify'
   * restore (one /auth/me, applied to the shared state as usual, so a
   * different account or a signed-out session is shown at once), and says
   * 'confirmed' only if THAT restore was answered, its answer was applied
   * (no newer sign-in or sign-out replaced it), and it names `accountId`.
   * A restore already in flight is not reused — it may have been asked
   * before the business call — so it is 'unknown', as is a failed or
   * aborted check, an inactive controller, or `signal` aborting first. A
   * signed-out answer or another account is 'not-this-account'. One check
   * per call: never retried, never looped. */
  async confirmAccount(accountId: string, signal?: AbortSignal): Promise<AccountCheck> {
    if (signal?.aborted) return 'unknown'
    const run = this.run('verify')
    if (!run) return 'unknown'
    const result = signal ? await untilAborted(run, signal) : await run
    if (!result || result.kind !== 'answered' || !result.applied) return 'unknown'
    return result.account?.account.id === accountId ? 'confirmed' : 'not-this-account'
  }

  /** The page became visible: recheck a known state (rate-limited, never twice at once). */
  recheckOnVisible(): boolean {
    return this.start('visibility')
  }

  /** Sign in; on success the new identity replaces whatever any restore
   * in flight would have said. A failure throws and changes nothing. */
  async signIn(phone: string, password: string, signal?: AbortSignal): Promise<SignedInAccount> {
    const account = await this.api.signIn(phone, password, signal)
    this.signedIn(account)
    return account
  }

  /** Create an account (signed in on success), like signIn. */
  async signUp(input: SignUpInput, signal?: AbortSignal): Promise<SignedInAccount> {
    const account = await this.api.signUp(input, signal)
    this.signedIn(account)
    return account
  }

  private signedIn(account: SignedInAccount) {
    if (!this.active) return
    this.cancelRestore()
    this.dispatch({ type: 'signed-in', account })
  }

  /** Sign out. Only a confirmed sign-out clears the identity. If the server
   * fails, the result says so and /auth/me is asked what is true now (the
   * backend clears the cookie even then, so this usually shows anonymous —
   * learned from the server, not assumed). */
  async signOut(signal?: AbortSignal): Promise<SignOutResult> {
    try {
      await this.api.signOut(signal)
    } catch (error) {
      this.start('verify')
      return { ok: false, error }
    }
    if (this.active) {
      this.cancelRestore()
      this.dispatch({ type: 'signed-out' })
    }
    return { ok: true }
  }

  /** Provider mounted (or remounted under StrictMode). Consumers' effects
   * run before the provider's, so one may have attached while inactive:
   * start the restore it asked for now. */
  activate() {
    this.active = true
    if (this.consumers > 0) this.start('initial')
  }

  /** Provider unmounted: abort the restore in flight; nothing is applied
   * until activated again (a cancelled restore leaves `loading`, so the
   * next consumer starts a fresh one). */
  deactivate() {
    this.active = false
    this.cancelRestore()
  }
}
