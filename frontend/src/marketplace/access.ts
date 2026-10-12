import { MARKETPLACE, WORKER_INBOX } from '../app/stages'
import { MarketplaceApiError } from '../lib/api'
import type { AccountRole, SignedInAccount, SignUpInput } from '../lib/types'
import type { SessionState, SignOutResult } from './session'

/**
 * Pure decisions for the marketplace's sign-in UI: which screen a guarded
 * route shows, what the header shows, where to go after signing in, and
 * the safe messages for failures. No React, so they are unit-tested.
 *
 * Route guards decide what the BROWSER shows; they secure nothing. The
 * marketplace's business endpoints enforce the session themselves (M3
 * customer and M4 worker authorization).
 */

export const SIGN_IN_PATH = `${MARKETPLACE.path}/sign-in`

/** Each role's existing marketplace screen. */
export const ROLE_HOME: Record<AccountRole, string> = { customer: MARKETPLACE.path, worker: WORKER_INBOX.path }

export const ROLE_LABEL: Record<AccountRole, string> = { customer: 'Customer', worker: 'Worker' }

export const ROLE_HOME_LABEL: Record<AccountRole, string> = { customer: 'Customer marketplace', worker: 'Worker inbox' }

/** Where a successful sign-in or signup goes: always the account's own
 * role's screen (no `next` parameter, so no open redirect). */
export function postAuthPath(account: SignedInAccount): string {
  return ROLE_HOME[account.role]
}

// ---------------------------------------------------------------------------
// Route guards
// ---------------------------------------------------------------------------

export type RouteAccess =
  /** Not known yet: show a checking state, never a sign-in prompt. */
  | { kind: 'checking' }
  | { kind: 'allowed'; account: SignedInAccount }
  | { kind: 'sign-in' }
  /** Signed in with the other role: explain, and link to that role's screen. */
  | { kind: 'wrong-role'; account: SignedInAccount; required: AccountRole }
  /** The sign-in could not be checked: offer a retry, never a sign-in prompt. */
  | { kind: 'unavailable'; message: string }

export function routeAccess(state: SessionState, required: AccountRole): RouteAccess {
  switch (state.status) {
    case 'loading':
      return { kind: 'checking' }
    case 'anonymous':
      return { kind: 'sign-in' }
    case 'unavailable':
      return { kind: 'unavailable', message: state.message }
    case 'authenticated':
      return state.account.role === required ? { kind: 'allowed', account: state.account } : { kind: 'wrong-role', account: state.account, required }
  }
}

/** The explanation on a role-mismatch screen. */
export function wrongRoleText(account: SignedInAccount, required: AccountRole): { title: string; message: string; linkLabel: string; linkTo: string } {
  const title = required === 'worker' ? 'The worker inbox is for worker accounts' : 'The customer marketplace is for customer accounts'
  const message =
    required === 'worker'
      ? `You’re signed in as ${account.profile.name}, a customer. Requests you send to workers are managed from the customer marketplace.`
      : `You’re signed in as ${account.profile.name}, a worker. Requests customers send you are in your worker inbox.`
  return { title, message, linkLabel: ROLE_HOME_LABEL[account.role], linkTo: ROLE_HOME[account.role] }
}

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------

export type HeaderSession =
  | { kind: 'checking' }
  | { kind: 'signed-out' }
  | { kind: 'signed-in'; name: string; roleLabel: string; homeLabel: string; homePath: string }
  | { kind: 'unavailable' }

/** What the header shows. `loading` is "checking", never the sign-in link
 * (no flash of a wrong signed-out state); `unavailable` is its own state. */
export function headerSession(state: SessionState): HeaderSession {
  switch (state.status) {
    case 'loading':
      return { kind: 'checking' }
    case 'anonymous':
      return { kind: 'signed-out' }
    case 'unavailable':
      return { kind: 'unavailable' }
    case 'authenticated': {
      const { role, profile } = state.account
      return { kind: 'signed-in', name: profile.name, roleLabel: ROLE_LABEL[role], homeLabel: ROLE_HOME_LABEL[role], homePath: ROLE_HOME[role] }
    }
  }
}

// ---------------------------------------------------------------------------
// A lost session
// ---------------------------------------------------------------------------

/** The backend answers (status and `error` code, exactly) that mean the
 * session a page acts for is gone or is now someone else's: signed out or
 * expired; another account — of another role, or another customer or
 * worker — signed in in this browser since the page loaded (the session
 * cookie is shared by every tab); or the page's own profile ID no longer
 * being the session's. Nothing else qualifies: a request or worker that
 * isn't found, a status conflict or a refused value is about the record,
 * not the session. */
export const SESSION_LOST_ERRORS: ReadonlyArray<{ status: number; code: string }> = [
  { status: 401, code: 'not_authenticated' },
  { status: 403, code: 'wrong_role' },
  { status: 403, code: 'customer_mismatch' },
  { status: 404, code: 'customer_not_found' },
  { status: 404, code: 'worker_not_found' },
]

/** Whether `error` is one of SESSION_LOST_ERRORS — and nothing else. No
 * side effects: the recovery code uses it to keep, never discard, records
 * on such an answer (it says nothing about the record itself). */
export function isSessionLost(error: unknown): boolean {
  return error instanceof MarketplaceApiError && SESSION_LOST_ERRORS.some((e) => e.status === error.status && e.code === error.code)
}

/** Whether `error` says the session was lost; if so, asks the session to
 * re-read who is signed in (`verify`), so the guarded page shows sign-in or
 * remounts for the account now signed in. It never retries the call that
 * failed: the caller reports the failure and stops. A verification already
 * in flight is not repeated, and nothing stored in the tab (an unconfirmed
 * submission, a saved request) is touched. */
export function sessionLost(error: unknown, session: { verify(): boolean }): boolean {
  const lost = isSessionLost(error)
  if (lost) session.verify()
  return lost
}

/** sessionLost for the customer Marketplace page. There, a 404
 * `worker_not_found` only ever comes from requesting a worker and means
 * that WORKER's profile is gone — a fact about the record, not the
 * session — so it keeps its own handling and never verifies. */
export function customerSessionLost(error: unknown, session: { verify(): boolean }): boolean {
  if (error instanceof MarketplaceApiError && error.code === 'worker_not_found') return false
  return sessionLost(error, session)
}

// ---------------------------------------------------------------------------
// Messages: safe and useful, never a raw server message (which can echo
// input) and never anything about the password beyond "incorrect".
// ---------------------------------------------------------------------------

export type AuthMode = 'sign-in' | 'sign-up'

export function authErrorMessage(error: unknown, mode: AuthMode): string {
  if (error instanceof MarketplaceApiError) {
    if (error.status === null) return 'We couldn’t reach the marketplace. Check your connection and try again.'
    if (mode === 'sign-in' && error.status === 401 && error.code === 'invalid_credentials') {
      return 'That phone number and password don’t match an account. Check them and try again.'
    }
    if (mode === 'sign-up' && error.status === 409 && error.code === 'phone_already_registered') {
      return 'An account already uses this phone number. Sign in instead, or use a different number.'
    }
    if (error.status === 400 || error.status === 413) {
      return mode === 'sign-in'
        ? 'The marketplace couldn’t read that sign-in. Check the phone number and try again.'
        : 'The marketplace didn’t accept these details. Check each field and try again.'
    }
    if (error.status === 403) return 'The marketplace refused this request from this page. Reload the page and try again.'
    if (error.status >= 500) return `The marketplace couldn’t ${mode === 'sign-in' ? 'sign you in' : 'create the account'} right now (error ${error.status}). Please try again.`
    return `The marketplace couldn’t ${mode === 'sign-in' ? 'sign you in' : 'create the account'} (error ${error.status}). Please try again.`
  }
  return mode === 'sign-in' ? 'Something went wrong while signing in. Please try again.' : 'Something went wrong while creating the account. Please try again.'
}

/** Shown when a sign-out could not be confirmed. The controller has
 * already asked /auth/me what is true now; the header shows that state. */
export function signOutFailureMessage(result: Extract<SignOutResult, { ok: false }>): string {
  const error = result.error
  if (error instanceof MarketplaceApiError && error.status === null) {
    return 'We couldn’t reach the marketplace to sign you out. Check your connection and try again.'
  }
  return 'The marketplace couldn’t confirm the sign-out. Check whether you’re still signed in before leaving this device.'
}

// ---------------------------------------------------------------------------
// Submitting the forms through the session controller
// ---------------------------------------------------------------------------

/** The two session operations the forms use (useMarketplaceSession()). */
export interface AuthActions {
  signIn(phone: string, password: string, signal?: AbortSignal): Promise<SignedInAccount>
  signUp(input: SignUpInput, signal?: AbortSignal): Promise<SignedInAccount>
}

export type AuthRequest = { mode: 'sign-in'; phone: string; password: string } | { mode: 'sign-up'; input: SignUpInput }

export type AuthOutcome =
  | { ok: true; account: SignedInAccount; destination: string }
  /** `clearPassword`: the password was wrong, so it should not stay in the form. */
  | { ok: false; message: string; clearPassword: boolean }
  /** Aborted (the page unmounted): nothing to show. */
  | { ok: false; aborted: true }

/** Run a validated sign-in or signup through the session (the controller
 * updates the shared state) and decide what the page does next. */
export async function submitAuth(actions: AuthActions, request: AuthRequest, signal?: AbortSignal): Promise<AuthOutcome> {
  try {
    const account =
      request.mode === 'sign-in' ? await actions.signIn(request.phone, request.password, signal) : await actions.signUp(request.input, signal)
    return { ok: true, account, destination: postAuthPath(account) }
  } catch (error) {
    if (signal?.aborted) return { ok: false, aborted: true }
    const clearPassword = error instanceof MarketplaceApiError && error.status === 401 && error.code === 'invalid_credentials'
    return { ok: false, message: authErrorMessage(error, request.mode), clearPassword }
  }
}
