import { useEffect, useRef } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import { NavRail } from '../components/navigation/NavRail'
import styles from './Layout.module.css'
import routeStyles from './route-transition.module.css'

/**
 * Application shell: skip link, a left navigation rail (a horizontal
 * strip on narrow viewports — see NavRail.module.css), and the routed
 * page content. The route-transition wrapper is keyed by pathname so
 * each page gets one small, purposeful fade-in on entry — see
 * route-transition.module.css for the actual motion, which is disabled
 * entirely under prefers-reduced-motion via global.css.
 */
export function Layout() {
  const location = useLocation()
  const mainRef = useRef<HTMLElement>(null)
  // The key this Layout instance first observed — not necessarily
  // react-router's literal "default" history key. The index route's
  // <Navigate to="/overview" replace /> fires a real navigation before
  // Layout's effect ever runs, so by the time we see a location its key
  // is already the post-redirect one, not "default" — checking for that
  // literal string would (and did) misfire focus() on every initial load,
  // auto-scrolling the page away from the top. Storing whatever key we
  // first see and comparing against *that* is correct regardless of how
  // many redirects happened before mount, and — since a redirect chain
  // is over well before the first effect run — also survives
  // StrictMode's dev-only mount/cleanup/remount cycle: the synthetic
  // remount observes the same, already-settled location.
  const firstKeyRef = useRef<string | null>(null)

  useEffect(() => {
    if (firstKeyRef.current === null) {
      firstKeyRef.current = location.key
    }
    if (location.key === firstKeyRef.current) return
    mainRef.current?.focus()
  }, [location.pathname, location.key])

  return (
    <div className={styles.shell}>
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>
      <NavRail />
      <main id="main-content" className={styles.main} tabIndex={-1} ref={mainRef}>
        <div key={location.pathname} className={routeStyles.routeFade}>
          <Outlet />
        </div>
      </main>
    </div>
  )
}
