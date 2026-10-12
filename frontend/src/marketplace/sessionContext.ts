import { createContext, useContext, useEffect, useMemo, useSyncExternalStore } from 'react'
import { getCurrentAccount, signIn, signOut, signUp } from '../lib/api'
import type { SignedInAccount, SignUpInput } from '../lib/types'
import type { AccountCheck, SessionApi, SessionController, SessionState, SignOutResult } from './session'

/** The real API calls the session runs (lib/api; tests inject fakes). */
export const MARKETPLACE_SESSION_API: SessionApi = { getCurrentAccount, signIn, signUp, signOut }

export const SessionContext = createContext<SessionController | null>(null)

export interface MarketplaceSession {
  state: SessionState
  /** A check of /auth/me is in flight (including a background recheck). */
  checking: boolean
  /** Ask again after `unavailable`. */
  retry: () => void
  /** Re-read who is signed in after a business call reported the session
   * lost (access.ts `sessionLost`); see SessionController.verify. */
  verify: () => boolean
  /** Whether `accountId` is the account signed in now, by one fresh check;
   * see SessionController.confirmAccount. */
  confirmAccount: (accountId: string, signal?: AbortSignal) => Promise<AccountCheck>
  signIn: (phone: string, password: string, signal?: AbortSignal) => Promise<SignedInAccount>
  signUp: (input: SignUpInput, signal?: AbortSignal) => Promise<SignedInAccount>
  /** Resolves { ok: false } — never a false success — if the server failed. */
  signOut: (signal?: AbortSignal) => Promise<SignOutResult>
}

/**
 * The marketplace session, for marketplace screens only. Mounting a
 * consumer is what starts the first /auth/me check and the
 * visibility rechecks (while any consumer is mounted); research pages
 * never call this, so they never touch /auth/me.
 */
export function useMarketplaceSession(): MarketplaceSession {
  const controller = useContext(SessionContext)
  if (!controller) throw new Error('useMarketplaceSession needs a SessionProvider above it')
  const model = useSyncExternalStore(controller.subscribe, controller.getModel)
  useEffect(() => controller.attachConsumer(typeof document === 'undefined' ? undefined : document), [controller])
  const actions = useMemo(
    () => ({
      retry: () => {
        controller.retry()
      },
      verify: () => controller.verify(),
      confirmAccount: (accountId: string, signal?: AbortSignal) => controller.confirmAccount(accountId, signal),
      signIn: (phone: string, password: string, signal?: AbortSignal) => controller.signIn(phone, password, signal),
      signUp: (input: SignUpInput, signal?: AbortSignal) => controller.signUp(input, signal),
      signOut: (signal?: AbortSignal) => controller.signOut(signal),
    }),
    [controller],
  )
  return { state: model.state, checking: model.restoring !== null, ...actions }
}
