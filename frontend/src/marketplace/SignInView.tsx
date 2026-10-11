import { useEffect, useId, useRef, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import type { AccountRole } from '../lib/types'
import { useReference } from '../stages/shared/useReference'
import { ErrorState, LoadingState } from '../ui/StateViews'
import { SegmentedControl } from '../ui/SegmentedControl'
import { ROLE_HOME, ROLE_HOME_LABEL, ROLE_LABEL, submitAuth } from './access'
import type { AuthMode, AuthRequest } from './access'
import {
  BIO_MAX_LENGTH,
  codePointLength,
  EMPTY_SIGN_IN,
  EMPTY_SIGN_UP,
  firstErrorField,
  PASSWORD_MAX_LENGTH,
  PASSWORD_MIN_LENGTH,
  SIGN_IN_FIELD_ORDER,
  SIGN_UP_FIELD_ORDER,
  validateSignIn,
  validateSignUp,
} from './authForm'
import type { SignInField, SignInForm, SignUpField, SignUpForm } from './authForm'
import { useMarketplaceSession } from './sessionContext'
import styles from './Marketplace.module.css'

const MODE_OPTIONS: Array<{ value: AuthMode; label: string }> = [
  { value: 'sign-in', label: 'Sign in' },
  { value: 'sign-up', label: 'Create account' },
]

const ROLE_OPTIONS: Array<{ value: AccountRole; label: string }> = [
  { value: 'customer', label: 'I need work done' },
  { value: 'worker', label: 'I offer a service' },
]

/**
 * /marketplace/sign-in — sign in, or create a customer or worker account,
 * through the shared marketplace session (useMarketplaceSession). On
 * success it goes to the account's own screen. Open to everyone: a
 * signed-in visitor sees who they are and a link onward instead of a form.
 *
 * Passwords live only in this component's state: never stored, logged or
 * put in a URL, and cleared after a successful submission, a rejected
 * password and a switch of mode. The session itself is the HttpOnly
 * cookie the backend sets; nothing here can read it.
 */
export function SignInView() {
  const session = useMarketplaceSession()
  const navigate = useNavigate()
  const { zones, categories } = useReference()
  const [mode, setMode] = useState<AuthMode>('sign-in')
  const [signInForm, setSignInForm] = useState<SignInForm>(EMPTY_SIGN_IN)
  const [signUpForm, setSignUpForm] = useState<SignUpForm>(EMPTY_SIGN_UP)
  const [signInErrors, setSignInErrors] = useState<Partial<Record<SignInField, string>>>({})
  const [signUpErrors, setSignUpErrors] = useState<Partial<Record<SignUpField, string>>>({})
  const [formError, setFormError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const controllerRef = useRef<AbortController | null>(null)
  const idBase = useId()
  const fieldId = (field: string) => `${idBase}-${field}`

  useEffect(() => () => controllerRef.current?.abort(), [])

  function switchMode(next: AuthMode) {
    if (submitting || next === mode) return
    setMode(next)
    setFormError(null)
    setSignInErrors({})
    setSignUpErrors({})
    // A password never carries over between the two forms.
    setSignInForm((f) => ({ ...f, password: '' }))
    setSignUpForm((f) => ({ ...f, password: '' }))
  }

  function focusField(field: string | null) {
    if (field) document.getElementById(fieldId(field))?.focus()
  }

  async function run(request: AuthRequest) {
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setSubmitting(true)
    setFormError(null)
    const outcome = await submitAuth(session, request, controller.signal)
    if ('aborted' in outcome) return
    setSubmitting(false)
    if (outcome.ok) {
      setSignInForm(EMPTY_SIGN_IN)
      setSignUpForm(EMPTY_SIGN_UP)
      navigate(outcome.destination, { replace: true })
      return
    }
    if (outcome.clearPassword) setSignInForm((f) => ({ ...f, password: '' }))
    setFormError(outcome.message)
  }

  function submitSignIn(event: FormEvent) {
    event.preventDefault()
    if (submitting) return
    const result = validateSignIn(signInForm)
    if (!result.ok) {
      setSignInErrors(result.errors)
      setFormError(null)
      focusField(firstErrorField(SIGN_IN_FIELD_ORDER, result.errors))
      return
    }
    setSignInErrors({})
    void run({ mode: 'sign-in', ...result.value })
  }

  function submitSignUp(event: FormEvent) {
    event.preventDefault()
    if (submitting) return
    const result = validateSignUp(signUpForm, { zoneIds: zones.map((z) => z.zoneId), categoryIds: categories.map((c) => c.categoryId) })
    if (!result.ok) {
      setSignUpErrors(result.errors)
      setFormError(null)
      focusField(firstErrorField(SIGN_UP_FIELD_ORDER, result.errors))
      return
    }
    setSignUpErrors({})
    void run({ mode: 'sign-up', input: result.value })
  }

  function updateSignIn(field: SignInField, value: string) {
    setSignInForm((f) => ({ ...f, [field]: value }))
    if (signInErrors[field]) setSignInErrors((e) => ({ ...e, [field]: undefined }))
  }

  function updateSignUp(field: SignUpField, value: string) {
    setSignUpForm((f) => ({ ...f, [field]: value }))
    if (signUpErrors[field]) setSignUpErrors((e) => ({ ...e, [field]: undefined }))
  }

  /** Props wiring a control to its label, error and hint. */
  function control(field: string, error: string | undefined, hint?: boolean) {
    const id = fieldId(field)
    const describedBy = [error ? `${id}-error` : null, hint ? `${id}-hint` : null].filter(Boolean).join(' ')
    return { id, 'aria-invalid': error ? true : undefined, 'aria-describedby': describedBy || undefined }
  }

  let content: ReactNode
  if (session.state.status === 'loading') {
    content = <LoadingState label="Checking your sign-in…" minHeight={160} />
  } else if (session.state.status === 'authenticated' && !submitting) {
    const { role, profile } = session.state.account
    content = (
      <div className={styles.notice} role="status">
        <p>
          You’re signed in as <strong>{profile.name}</strong> ({ROLE_LABEL[role].toLowerCase()} account).
        </p>
        <p className={styles.gateActions}>
          <Link to={ROLE_HOME[role]} className={styles.primaryLink}>
            Go to the {ROLE_HOME_LABEL[role].toLowerCase()}
          </Link>
        </p>
        <p className={styles.fieldHint}>To use a different account, sign out first (top right).</p>
      </div>
    )
  } else {
    const worker = signUpForm.role === 'worker'
    const bioLength = codePointLength(signUpForm.bio.trim())
    content = (
      <>
        {session.state.status === 'unavailable' ? (
          <ErrorState title="We couldn’t check whether you’re already signed in" message={session.state.message} onRetry={session.retry} minHeight={0} />
        ) : null}

        <div className={styles.authCard}>
          <SegmentedControl options={MODE_OPTIONS} value={mode} onChange={switchMode} label="Sign in or create an account" hideLabel />

          {mode === 'sign-in' ? (
            <form className={styles.authForm} onSubmit={submitSignIn} noValidate aria-label="Sign in">
              <Field id={fieldId('phone')} label="Phone number" error={signInErrors.phone}>
                <input
                  {...control('phone', signInErrors.phone)}
                  className={styles.input}
                  type="tel"
                  autoComplete="username"
                  inputMode="tel"
                  value={signInForm.phone}
                  onChange={(e) => updateSignIn('phone', e.target.value)}
                />
              </Field>
              <Field id={fieldId('password')} label="Password" error={signInErrors.password}>
                <input
                  {...control('password', signInErrors.password)}
                  className={styles.input}
                  type="password"
                  autoComplete="current-password"
                  value={signInForm.password}
                  onChange={(e) => updateSignIn('password', e.target.value)}
                />
              </Field>
              <FormFoot submitting={submitting} label="Sign in" pending="Signing in…" error={formError} />
              {import.meta.env.DEV ? (
                <p className={styles.fieldHint}>
                  Development: demo worker accounts exist only after <code>python -m marketplace.demo_seed --allow-demo-data</code>, which prints each new
                  account’s phone number and generated password once, in your terminal only. Sign in with those like any other account.
                </p>
              ) : null}
            </form>
          ) : (
            <form className={styles.authForm} onSubmit={submitSignUp} noValidate aria-label="Create an account">
              <SegmentedControl
                options={ROLE_OPTIONS}
                value={signUpForm.role}
                onChange={(role) => {
                  if (submitting) return
                  setSignUpForm((f) => ({ ...f, role }))
                  setSignUpErrors({})
                }}
                label="Account type"
              />
              <div className={styles.contactRow}>
                <Field id={fieldId('name')} label="Your name" error={signUpErrors.name}>
                  <input
                    {...control('name', signUpErrors.name)}
                    className={styles.input}
                    type="text"
                    autoComplete="name"
                    value={signUpForm.name}
                    onChange={(e) => updateSignUp('name', e.target.value)}
                  />
                </Field>
                <Field id={fieldId('phone')} label="Phone number" error={signUpErrors.phone}>
                  <input
                    {...control('phone', signUpErrors.phone)}
                    className={styles.input}
                    type="tel"
                    autoComplete="username"
                    inputMode="tel"
                    value={signUpForm.phone}
                    onChange={(e) => updateSignUp('phone', e.target.value)}
                  />
                </Field>
              </div>
              <Field
                id={fieldId('password')}
                label="Password"
                error={signUpErrors.password}
                hint={`${PASSWORD_MIN_LENGTH} to ${PASSWORD_MAX_LENGTH} characters. Spaces count.`}
              >
                <input
                  {...control('password', signUpErrors.password, true)}
                  className={styles.input}
                  type="password"
                  autoComplete="new-password"
                  value={signUpForm.password}
                  onChange={(e) => updateSignUp('password', e.target.value)}
                />
              </Field>
              <div className={styles.contactRow}>
                <Field id={fieldId('zoneId')} label="Area" error={signUpErrors.zoneId}>
                  <select
                    {...control('zoneId', signUpErrors.zoneId)}
                    className={styles.select}
                    value={signUpForm.zoneId}
                    onChange={(e) => updateSignUp('zoneId', e.target.value)}
                  >
                    <option value="">Choose an area</option>
                    {zones.map((z) => (
                      <option key={z.zoneId} value={z.zoneId}>
                        {z.name}
                      </option>
                    ))}
                  </select>
                </Field>
                {worker ? (
                  <Field id={fieldId('categoryId')} label="Service you offer" error={signUpErrors.categoryId}>
                    <select
                      {...control('categoryId', signUpErrors.categoryId)}
                      className={styles.select}
                      value={signUpForm.categoryId}
                      onChange={(e) => updateSignUp('categoryId', e.target.value)}
                    >
                      <option value="">Choose a service</option>
                      {categories.map((c) => (
                        <option key={c.categoryId} value={c.categoryId}>
                          {c.label}
                        </option>
                      ))}
                    </select>
                  </Field>
                ) : null}
              </div>
              {worker ? (
                <>
                  <div className={styles.detailRow}>
                    <Field id={fieldId('serviceRadiusKm')} label="Travel distance (km)" error={signUpErrors.serviceRadiusKm}>
                      <input
                        {...control('serviceRadiusKm', signUpErrors.serviceRadiusKm)}
                        className={styles.input}
                        type="text"
                        inputMode="decimal"
                        autoComplete="off"
                        value={signUpForm.serviceRadiusKm}
                        onChange={(e) => updateSignUp('serviceRadiusKm', e.target.value)}
                      />
                    </Field>
                    <Field id={fieldId('yearsExperience')} label="Years of experience" error={signUpErrors.yearsExperience}>
                      <input
                        {...control('yearsExperience', signUpErrors.yearsExperience)}
                        className={styles.input}
                        type="text"
                        inputMode="numeric"
                        autoComplete="off"
                        value={signUpForm.yearsExperience}
                        onChange={(e) => updateSignUp('yearsExperience', e.target.value)}
                      />
                    </Field>
                    <Field id={fieldId('price')} label="Price per visit (₹)" error={signUpErrors.price}>
                      <input
                        {...control('price', signUpErrors.price)}
                        className={styles.input}
                        type="text"
                        inputMode="numeric"
                        autoComplete="off"
                        value={signUpForm.price}
                        onChange={(e) => updateSignUp('price', e.target.value)}
                      />
                    </Field>
                  </div>
                  <Field
                    id={fieldId('bio')}
                    label="About your work"
                    optional
                    error={signUpErrors.bio}
                    hint={`${bioLength.toLocaleString('en-IN')} of ${BIO_MAX_LENGTH.toLocaleString('en-IN')} characters`}
                  >
                    <textarea
                      {...control('bio', signUpErrors.bio, true)}
                      className={styles.textarea}
                      rows={3}
                      value={signUpForm.bio}
                      onChange={(e) => updateSignUp('bio', e.target.value)}
                    />
                  </Field>
                </>
              ) : null}
              <FormFoot submitting={submitting} label="Create account" pending="Creating account…" error={formError} />
            </form>
          )}
        </div>
      </>
    )
  }

  return (
    <>
      <title>Sign in — Worker Marketplace</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Development preview</span>
          </div>
          <h1 className={styles.title}>Sign in</h1>
          <p className={styles.lede}>Customers sign in to request work. Workers sign in to see the requests sent to them.</p>
        </header>
        {content}
      </div>
    </>
  )
}

function Field({
  id,
  label,
  optional = false,
  error,
  hint,
  children,
}: {
  id: string
  label: string
  optional?: boolean
  error?: string
  hint?: string
  children: ReactNode
}) {
  return (
    <div className={styles.field}>
      <label htmlFor={id} className={styles.label}>
        {label} {optional ? <span className={styles.optional}>(optional)</span> : null}
      </label>
      {children}
      {error ? (
        <p className={styles.fieldError} id={`${id}-error`}>
          {error}
        </p>
      ) : null}
      {hint ? (
        <p className={styles.fieldHint} id={`${id}-hint`}>
          {hint}
        </p>
      ) : null}
    </div>
  )
}

function FormFoot({
  submitting,
  label,
  pending,
  error,
}: {
  submitting: boolean
  label: string
  pending: string
  error: string | null
}) {
  return (
    <div className={styles.formFoot}>
      <button type="submit" className={styles.submit} disabled={submitting} aria-busy={submitting || undefined}>
        {submitting ? pending : label}
      </button>
      {error ? (
        <p className={styles.formError} role="alert">
          {error}
        </p>
      ) : null}
    </div>
  )
}
