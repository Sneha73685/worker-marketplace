import { useEffect, useRef } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import { MARKETPLACE } from '../app/stages'
import { PipelineRail } from './PipelineRail'
import { CustomerHeader } from './CustomerHeader'
import { TopBar } from './TopBar'
import { StageErrorBoundary } from './StageErrorBoundary'
import styles from './AppShell.module.css'
import routeStyles from '../app/route-transition.module.css'

/**
 * Application shell: skip link, the pipeline rail (top stage bar under
 * 900px) and the routed stage — or, on the customer Marketplace, a
 * customer header with no research navigation. Focus moves to <main> on
 * stage changes (never on first load); query-string-only changes
 * (selections) keep focus where the user is.
 */
export function AppShell() {
  const location = useLocation()
  const mainRef = useRef<HTMLElement>(null)
  // The customer Marketplace gets its own header instead of the research rail.
  const customer = location.pathname.startsWith(MARKETPLACE.path)
  // Focus moves only when the pathname actually CHANGES from the one last
  // seen. Redirects (/ → /marketplace, legacy URLs) settle before the first
  // effect, and StrictMode's dev-only second effect run sees the same
  // pathname — neither steals focus from the skip link on first load.
  const prevPathRef = useRef<string | null>(null)

  useEffect(() => {
    const prev = prevPathRef.current
    prevPathRef.current = location.pathname
    if (prev !== null && prev !== location.pathname) mainRef.current?.focus()
  }, [location.pathname])

  return (
    <div className={styles.shell} data-surface={customer ? 'customer' : 'workbench'}>
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>
      {customer ? null : <PipelineRail />}
      <div className={styles.column}>
        {customer ? <CustomerHeader /> : <TopBar />}
        <main id="main-content" className={styles.main} tabIndex={-1} ref={mainRef}>
          <div key={location.pathname} className={routeStyles.routeFade}>
            <StageErrorBoundary resetKey={location.pathname}>
              <Outlet />
            </StageErrorBoundary>
          </div>
        </main>
      </div>
    </div>
  )
}
