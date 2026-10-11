import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { MARKETPLACE } from '../app/stages'
import { headerSession, SIGN_IN_PATH, signOutFailureMessage } from '../marketplace/access'
import { useMarketplaceSession } from '../marketplace/sessionContext'
import { ThemeToggle } from './ThemeToggle'
import styles from './CustomerHeader.module.css'

/**
 * The customer-facing Marketplace's header, used in place of the research
 * rail / stage top bar on /marketplace only: the product name, who is
 * signed in (with sign-in / sign-out), and the theme control — nothing
 * from the research chain. The Marketplace page itself carries the one
 * quiet "Research Workbench →" link.
 *
 * Only marketplace routes render this header, so only they start the
 * session check (/auth/me); research pages never do.
 */
export function CustomerHeader() {
  return (
    <header className={styles.header}>
      <Link to={MARKETPLACE.path} className={styles.brand}>
        Worker Marketplace
      </Link>
      <div className={styles.end}>
        <SessionStatus />
        <div className={styles.toggle}>
          <ThemeToggle />
        </div>
      </div>
    </header>
  )
}

function SessionStatus() {
  const session = useMarketplaceSession()
  const view = headerSession(session.state)
  const [signingOut, setSigningOut] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [announcement, setAnnouncement] = useState('')
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => () => controllerRef.current?.abort(), [])

  // A sign-out error belongs to that attempt: drop it once someone is
  // signed in again.
  const previousKind = useRef(view.kind)
  useEffect(() => {
    if (view.kind === 'signed-in' && previousKind.current !== 'signed-in') setError(null)
    previousKind.current = view.kind
  }, [view.kind])

  async function signOut() {
    if (signingOut) return
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setSigningOut(true)
    setError(null)
    setAnnouncement('')
    const result = await session.signOut(controller.signal)
    if (controller.signal.aborted) return
    setSigningOut(false)
    // Success only when the server confirmed it; otherwise the controller
    // has asked /auth/me, and the header shows whatever is true now.
    if (result.ok) setAnnouncement('You’re signed out.')
    else setError(signOutFailureMessage(result))
  }

  let body
  switch (view.kind) {
    case 'checking':
      body = <span className={styles.muted}>Checking sign-in…</span>
      break
    case 'unavailable':
      body = (
        <>
          <span className={styles.muted}>Sign-in status unavailable</span>
          <button type="button" className={styles.action} onClick={session.retry}>
            Retry
          </button>
        </>
      )
      break
    case 'signed-out':
      body = (
        <Link to={SIGN_IN_PATH} className={styles.action}>
          Sign in
        </Link>
      )
      break
    case 'signed-in':
      body = (
        <>
          <span className={styles.who}>
            <span className={styles.name} title={view.name}>
              {view.name}
            </span>
            <span className={styles.role}>{view.roleLabel}</span>
          </span>
          <button type="button" className={styles.action} onClick={signOut} disabled={signingOut} aria-busy={signingOut || undefined}>
            {signingOut ? 'Signing out…' : 'Sign out'}
          </button>
        </>
      )
      break
  }

  return (
    <div className={styles.session}>
      <div className={styles.sessionRow} role="group" aria-label="Your account" aria-busy={view.kind === 'checking' || undefined}>
        {body}
      </div>
      {error ? (
        <p className={styles.error} role="alert">
          {error}
        </p>
      ) : null}
      <p className="visually-hidden" role="status" aria-live="polite">
        {view.kind === 'checking' ? 'Checking whether you’re signed in.' : announcement}
      </p>
    </div>
  )
}
