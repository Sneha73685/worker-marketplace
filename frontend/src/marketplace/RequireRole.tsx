import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { AccountRole, SignedInAccount } from '../lib/types'
import { ErrorState, LoadingState } from '../ui/StateViews'
import { ROLE_HOME_LABEL, routeAccess, SIGN_IN_PATH, wrongRoleText } from './access'
import { useMarketplaceSession } from './sessionContext'
import styles from './Marketplace.module.css'

/**
 * Renders `children(account)` only for a signed-in account with `role` —
 * the page gets its identity from here, the session, and nowhere else.
 * Otherwise a
 * clear screen in place — checking, sign in, wrong role (with a link to
 * that account's own screen) or unavailable (with a retry). Never a
 * redirect, so there is no redirect loop.
 *
 * A browser-side convenience, NOT security: the marketplace's business
 * endpoints check the session themselves and act only for its own
 * customer or worker.
 */
export function RequireRole<R extends AccountRole>({
  role,
  title,
  children,
}: {
  role: R
  title: string
  children: (account: Extract<SignedInAccount, { role: R }>) => ReactNode
}) {
  const session = useMarketplaceSession()
  const access = routeAccess(session.state, role)
  // routeAccess allows only an account whose role is `role`.
  if (access.kind === 'allowed') return children(access.account as Extract<SignedInAccount, { role: R }>)

  let body: ReactNode
  switch (access.kind) {
    case 'checking':
      body = <LoadingState label="Checking your sign-in…" minHeight={160} />
      break
    case 'unavailable':
      body = (
        <>
          <ErrorState
            title="We couldn’t check your sign-in"
            message={access.message}
            onRetry={session.retry}
            minHeight={160}
          />
          <p className={styles.fieldHint}>You might still be signed in. Nothing has been signed out.</p>
        </>
      )
      break
    case 'sign-in':
      body = (
        <div className={styles.notice}>
          <p>
            Sign in with a {role} account to open the {ROLE_HOME_LABEL[role].toLowerCase()}.
          </p>
          <p className={styles.gateActions}>
            <Link to={SIGN_IN_PATH} className={styles.primaryLink}>
              Sign in or create an account
            </Link>
            {role === 'customer' ? (
              <Link to="/brief" className={styles.workbenchLink}>
                Research Workbench <span aria-hidden="true">→</span>
              </Link>
            ) : null}
          </p>
        </div>
      )
      break
    case 'wrong-role': {
      const text = wrongRoleText(access.account, access.required)
      body = (
        <div className={styles.notice} role="note">
          <p className={styles.gateTitle}>{text.title}</p>
          <p>{text.message}</p>
          <p className={styles.gateActions}>
            <Link to={text.linkTo} className={styles.primaryLink}>
              Go to the {text.linkLabel.toLowerCase()}
            </Link>
          </p>
        </div>
      )
      break
    }
  }

  return (
    <>
      <title>{`${title} — Worker Marketplace`}</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Development preview</span>
          </div>
          <h1 className={styles.title}>{title}</h1>
        </header>
        {body}
      </div>
    </>
  )
}
