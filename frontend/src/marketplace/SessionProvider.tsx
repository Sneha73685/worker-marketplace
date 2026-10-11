import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { SessionController } from './session'
import type { SessionApi } from './session'
import { MARKETPLACE_SESSION_API, SessionContext } from './sessionContext'

/**
 * Holds the marketplace session (session.ts). Mounted once around the app
 * so the marketplace's own header and pages share one session, but it
 * makes NO request by itself: the first /auth/me check starts only when a
 * marketplace screen calls useMarketplaceSession(). Unmounting aborts any
 * check in flight; StrictMode's remount resumes it.
 */
export function SessionProvider({ children, api = MARKETPLACE_SESSION_API }: { children: ReactNode; api?: SessionApi }) {
  const [controller] = useState(() => new SessionController(api))
  useEffect(() => {
    controller.activate()
    return () => controller.deactivate()
  }, [controller])
  return <SessionContext.Provider value={controller}>{children}</SessionContext.Provider>
}
