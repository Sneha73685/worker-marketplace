import { useEffect, useRef, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { WORKER_INBOX } from '../app/stages'
import { categoryLabel, zoneName } from '../lib/derive'
import { shortDate } from '../lib/format'
import type { WorkerAvailability, WorkerProfile } from '../lib/types'
import { ErrorState, LoadingState } from '../ui/StateViews'
import { useReference } from '../stages/shared/useReference'
import { BIO_MAX_LENGTH, codePointLength, firstErrorField } from './authForm'
import { useMarketplaceSession } from './sessionContext'
import { tagLabel } from './signals'
import {
  AVAILABILITY_SCOPE,
  AVAILABILITY_TEXT,
  availabilityChanges,
  bindWorkerProfile,
  editedFields,
  loadProfile,
  PROFILE_FIELD_ORDER,
  profileChanges,
  profileForm,
  rebaseForm,
  refreshSessionProfile,
  saveProfile,
} from './workerProfile'
import type { ProfileField, ProfileForm } from './workerProfile'
import type { WorkerAccount } from './workerInbox'
import styles from './Marketplace.module.css'

type LoadState =
  | { status: 'loading' }
  | { status: 'ready'; profile: WorkerProfile }
  | { status: 'error'; message: string }
  /** The session was lost: no profile is shown while it is re-checked. */
  | { status: 'session-lost' }

/** What the last save did. A saved profile and the header refresh that
 * follows are separate outcomes: 'checking' / 'refreshed' / 'not-refreshed'
 * describe only the header, never whether the save worked. */
type Notice =
  | { kind: 'saved'; header: 'checking' | 'refreshed' | 'not-refreshed' }
  | { kind: 'no-changes' }
  /** `recheck`: the outcome is unknown — offer to reload the profile. */
  | { kind: 'error'; message: string; recheck: boolean }
  | { kind: 'session-lost' }

/**
 * Your profile — the signed-in worker's own profile, with the fields they
 * may change and their availability (workerProfile.ts). Skills and
 * verification status are shown read-only.
 *
 * Every call carries the session's own worker profile ID (`account`, from
 * RequireRole), and the page is keyed by account, so nothing carries over
 * to another account. Saving sends only the changed fields, once — never
 * retried. After a save the shared session is re-checked so the header
 * shows the new profile; if that check fails, the save still stands and
 * the page says so.
 */
export function WorkerProfileView({ account }: { account: WorkerAccount }) {
  const { zones, categories } = useReference()
  const session = useMarketplaceSession()
  const [calls] = useState(() => bindWorkerProfile(account))
  const [load, setLoad] = useState<LoadState>({ status: 'loading' })
  const [form, setForm] = useState<ProfileForm | null>(null)
  const [fieldErrors, setFieldErrors] = useState<Partial<Record<ProfileField, string>>>({})
  const [notice, setNotice] = useState<Notice | null>(null)
  const [saving, setSaving] = useState(false)
  // An availability switch: its own save, with its own notice.
  const [switching, setSwitching] = useState(false)
  const [availabilityNotice, setAvailabilityNotice] = useState<Notice | null>(null)
  const [announcement, setAnnouncement] = useState('')
  // One backend operation at a time (load, details save or availability
  // switch); a save is never aborted by anything but leaving the page.
  const savingRef = useRef(false)
  const controllerRef = useRef<AbortController | null>(null)
  const headerCheckRef = useRef<AbortController | null>(null)

  useEffect(
    () => () => {
      controllerRef.current?.abort()
      headerCheckRef.current?.abort()
    },
    [],
  )

  useEffect(() => {
    void reload()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function fieldId(field: ProfileField): string {
    return `wp-${field}`
  }

  /** (Re)load the profile, replacing the form with what the backend has. */
  async function reload() {
    if (savingRef.current) return
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setLoad({ status: 'loading' })
    setFieldErrors({})
    const outcome = await loadProfile(calls, session, controller.signal)
    if (!outcome) return
    switch (outcome.kind) {
      case 'ready':
        setLoad({ status: 'ready', profile: outcome.profile })
        setForm(profileForm(outcome.profile))
        setAnnouncement('Your profile is loaded.')
        break
      case 'session-lost':
        setLoad({ status: 'session-lost' })
        setForm(null)
        setNotice(null)
        setAvailabilityNotice(null)
        setAnnouncement('Checking your sign-in…')
        break
      case 'failed':
        setLoad({ status: 'error', message: outcome.message })
        setForm(null)
        setAnnouncement('')
        break
    }
  }

  function update(field: ProfileField, value: string) {
    setForm((f) => (f ? { ...f, [field]: value } : f))
    setFieldErrors((e) => ({ ...e, [field]: undefined }))
    setNotice((n) => (n?.kind === 'no-changes' || n?.kind === 'error' ? null : n))
  }

  function discard() {
    if (savingRef.current || load.status !== 'ready') return
    setForm(profileForm(load.profile))
    setFieldErrors({})
    setNotice(null)
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (savingRef.current || load.status !== 'ready' || !form) return
    const checked = profileChanges(load.profile, form, { zoneIds: zones.map((z) => z.zoneId), categoryIds: categories.map((c) => c.categoryId) })
    if (!checked.ok) {
      setFieldErrors(checked.errors)
      setNotice(null)
      const first = firstErrorField(PROFILE_FIELD_ORDER, checked.errors)
      if (first) document.getElementById(fieldId(first))?.focus()
      return
    }
    if (Object.keys(checked.value).length === 0) {
      setFieldErrors({})
      setNotice({ kind: 'no-changes' })
      return
    }

    savingRef.current = true
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setSaving(true)
    setFieldErrors({})
    setNotice(null)
    setAnnouncement('Saving your profile…')
    const outcome = await saveProfile(calls, checked.value, session, controller.signal)
    if (!outcome) return
    savingRef.current = false
    setSaving(false)

    switch (outcome.kind) {
      case 'saved': {
        // The backend's own record of the profile, as saved.
        setLoad({ status: 'ready', profile: outcome.profile })
        setForm(profileForm(outcome.profile))
        setNotice({ kind: 'saved', header: 'checking' })
        setAnnouncement('Your profile was saved.')
        // Then refresh the session's copy — a separate outcome.
        await refreshHeader()
        break
      }
      case 'session-lost':
        setNotice({ kind: 'session-lost' })
        setAnnouncement('')
        break
      case 'failed': {
        const { failure } = outcome
        if (failure.kind === 'field') {
          setFieldErrors({ [failure.field]: failure.message })
          setNotice({ kind: 'error', message: 'Your changes weren’t saved. Check the highlighted field and try again.', recheck: false })
          document.getElementById(fieldId(failure.field))?.focus()
        } else {
          setNotice({ kind: 'error', message: failure.message, recheck: failure.kind === 'uncertain' })
        }
        setAnnouncement('')
        break
      }
    }
  }

  /** After a save: refresh the shared session profile (the header's name,
   * the inbox's availability) — a separate outcome from the save. One
   * check answers for every save still waiting on one, so a newer check
   * settles an older save's notice too. */
  async function refreshHeader() {
    headerCheckRef.current?.abort()
    const check = new AbortController()
    headerCheckRef.current = check
    const header = await refreshSessionProfile(session, calls.accountId, check.signal)
    if (!header) return
    const settle = (n: Notice | null): Notice | null => (n?.kind === 'saved' && n.header === 'checking' ? { kind: 'saved', header } : n)
    setNotice(settle)
    setAvailabilityNotice(settle)
  }

  /** Switch availability: a PATCH of exactly `{ availability }` — never
   * anything from the details form, whose unsaved edits are kept. Once,
   * never retried; the backend validates it. */
  async function switchAvailability(next: WorkerAvailability) {
    if (savingRef.current || load.status !== 'ready') return
    const before = load.profile
    const changes = availabilityChanges(before, next)
    if (!changes || Object.keys(changes).length === 0) return

    savingRef.current = true
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setSwitching(true)
    setAvailabilityNotice(null)
    setAnnouncement(`Marking you as ${AVAILABILITY_TEXT[next].label.toLowerCase()}…`)
    const outcome = await saveProfile(calls, changes, session, controller.signal)
    if (!outcome) return
    savingRef.current = false
    setSwitching(false)

    switch (outcome.kind) {
      case 'saved': {
        const after = outcome.profile
        setLoad({ status: 'ready', profile: after })
        setForm((f) => (f ? rebaseForm(before, after, f) : profileForm(after)))
        setAvailabilityNotice({ kind: 'saved', header: 'checking' })
        setAnnouncement(`Your availability was saved: ${AVAILABILITY_TEXT[after.availability].label.toLowerCase()}.`)
        await refreshHeader()
        break
      }
      case 'session-lost':
        setAvailabilityNotice({ kind: 'session-lost' })
        setAnnouncement('')
        break
      case 'failed':
        setAvailabilityNotice({ kind: 'error', message: outcome.failure.message, recheck: outcome.failure.kind === 'uncertain' })
        setAnnouncement('')
        break
    }
  }

  /** The id and ARIA wiring of one control (as SignInView does). */
  function control(field: ProfileField, hint = false) {
    const id = fieldId(field)
    const error = fieldErrors[field]
    const describedBy = [error ? `${id}-error` : null, hint ? `${id}-hint` : null].filter(Boolean).join(' ')
    return { id, 'aria-invalid': error ? true : undefined, 'aria-describedby': describedBy || undefined, disabled: busy }
  }

  const busy = saving || switching
  const ready = load.status === 'ready' && form !== null
  const edited = ready ? editedFields(load.profile, form) : []

  return (
    <>
      <title>Your profile — Worker Marketplace</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Development preview</span>
            <nav className={styles.heroLinks} aria-label="Other views">
              <Link to={WORKER_INBOX.path} className={styles.workbenchLink}>
                Your inbox <span aria-hidden="true">→</span>
              </Link>
            </nav>
          </div>
          <h1 className={styles.title}>Your profile</h1>
          <p className={styles.lede}>What customers see when the marketplace recommends you, and how to reach you.</p>
        </header>

        <p className="visually-hidden" role="status" aria-live="polite">
          {announcement}
        </p>

        {load.status === 'loading' ? <LoadingState label="Loading your profile…" minHeight={160} /> : null}
        {load.status === 'error' ? <ErrorState title="We couldn’t load your profile." message={load.message} onRetry={() => void reload()} minHeight={160} /> : null}
        {load.status === 'session-lost' ? (
          <ErrorState
            title="Your sign-in may have changed."
            message="Your profile isn’t shown while we check who’s signed in. If you’re still signed in, try again."
            onRetry={() => void reload()}
            minHeight={160}
          />
        ) : null}

        {ready ? (
          <>
            <AvailabilitySection
              availability={load.profile.availability}
              switching={switching}
              disabled={busy}
              notice={availabilityNotice}
              onSwitch={(next) => void switchAvailability(next)}
              onReload={() => void reload()}
            />

            <form className={styles.authForm} onSubmit={submit} noValidate aria-label="Edit your profile" aria-busy={saving || undefined}>
              <Field id={fieldId('name')} label="Name" error={fieldErrors.name}>
                <input
                  {...control('name')}
                  className={styles.input}
                  type="text"
                  autoComplete="name"
                  value={form.name}
                  onChange={(e) => update('name', e.target.value)}
                />
              </Field>
              <Field
                id={fieldId('phone')}
                label="Contact phone"
                error={fieldErrors.phone}
                hint="Your profile’s contact number. Changing it doesn’t change the phone number you sign in with."
              >
                <input
                  {...control('phone', true)}
                  className={styles.input}
                  type="tel"
                  autoComplete="tel"
                  value={form.phone}
                  onChange={(e) => update('phone', e.target.value)}
                />
              </Field>
              <div className={styles.contactRow}>
                <Field id={fieldId('zoneId')} label="Area" error={fieldErrors.zoneId}>
                  <select {...control('zoneId')} className={styles.select} value={form.zoneId} onChange={(e) => update('zoneId', e.target.value)}>
                    {zones.some((z) => z.zoneId === form.zoneId) ? null : <option value={form.zoneId}>{zoneName(zones, form.zoneId)}</option>}
                    {zones.map((z) => (
                      <option key={z.zoneId} value={z.zoneId}>
                        {z.name}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field id={fieldId('categoryId')} label="Service you offer" error={fieldErrors.categoryId}>
                  <select {...control('categoryId')} className={styles.select} value={form.categoryId} onChange={(e) => update('categoryId', e.target.value)}>
                    {categories.some((c) => c.categoryId === form.categoryId) ? null : (
                      <option value={form.categoryId}>{categoryLabel(categories, form.categoryId) ?? form.categoryId}</option>
                    )}
                    {categories.map((c) => (
                      <option key={c.categoryId} value={c.categoryId}>
                        {c.label}
                      </option>
                    ))}
                  </select>
                </Field>
              </div>
              <div className={styles.detailRow}>
                <Field id={fieldId('serviceRadiusKm')} label="Travel distance (km)" error={fieldErrors.serviceRadiusKm}>
                  <input
                    {...control('serviceRadiusKm')}
                    className={styles.input}
                    type="text"
                    inputMode="decimal"
                    autoComplete="off"
                    value={form.serviceRadiusKm}
                    onChange={(e) => update('serviceRadiusKm', e.target.value)}
                  />
                </Field>
                <Field id={fieldId('yearsExperience')} label="Years of experience" error={fieldErrors.yearsExperience}>
                  <input
                    {...control('yearsExperience')}
                    className={styles.input}
                    type="text"
                    inputMode="numeric"
                    autoComplete="off"
                    value={form.yearsExperience}
                    onChange={(e) => update('yearsExperience', e.target.value)}
                  />
                </Field>
                <Field id={fieldId('price')} label="Price per visit (₹)" error={fieldErrors.price}>
                  <input
                    {...control('price')}
                    className={styles.input}
                    type="text"
                    inputMode="numeric"
                    autoComplete="off"
                    value={form.price}
                    onChange={(e) => update('price', e.target.value)}
                  />
                </Field>
              </div>
              <Field
                id={fieldId('bio')}
                label="About your work"
                optional
                error={fieldErrors.bio}
                hint={`${codePointLength(form.bio.trim()).toLocaleString('en-IN')} of ${BIO_MAX_LENGTH.toLocaleString('en-IN')} characters`}
              >
                <textarea {...control('bio', true)} className={styles.textarea} rows={3} value={form.bio} onChange={(e) => update('bio', e.target.value)} />
              </Field>

              <div className={styles.formFoot}>
                <button type="submit" className={styles.submit} disabled={busy} aria-busy={saving || undefined}>
                  {saving ? 'Saving…' : 'Save changes'}
                </button>
                {edited.length > 0 && !busy ? (
                  <button type="button" className={styles.secondaryButton} onClick={discard}>
                    Discard changes
                  </button>
                ) : null}
                <SaveNotice notice={notice} subject="profile" onReload={() => void reload()} />
              </div>
            </form>

            <ReadOnlyDetails profile={load.profile} />
          </>
        ) : null}
      </div>
    </>
  )

}

/** What a save's notice says about the session copy that follows it. */
const AFTER_SAVE = {
  profile: {
    saved: 'Your profile was saved.',
    checking: ' Updating your name at the top of the page…',
    notRefreshed:
      ' The name at the top of the page may not show your changes yet — they’ll appear the next time your sign-in is checked, or when you reload the page.',
  },
  availability: {
    saved: 'Your availability was saved.',
    checking: ' Updating your inbox…',
    notRefreshed:
      ' Your inbox may still show your previous availability until your sign-in is next checked, or until you reload the page. Your profile above shows what was saved.',
  },
} as const

function SaveNotice({ notice, subject, onReload }: { notice: Notice | null; subject: keyof typeof AFTER_SAVE; onReload: () => void }) {
  if (!notice) return null
  const text = AFTER_SAVE[subject]
  switch (notice.kind) {
    case 'saved':
      return (
        <p className={styles.statusPanel} role="status">
          {text.saved}
          {notice.header === 'checking' ? text.checking : null}
          {notice.header === 'not-refreshed' ? text.notRefreshed : null}
        </p>
      )
    case 'no-changes':
      return (
        <p className={styles.fieldHint} role="status">
          There are no changes to save.
        </p>
      )
    case 'session-lost':
      return (
        <p className={styles.formError} role="alert">
          Your sign-in may have changed, so {subject === 'availability' ? 'your availability wasn’t changed' : 'your changes weren’t saved'}. We’re checking who’s signed in — if you’re still signed in, try again.
        </p>
      )
    case 'error':
      return (
        <div role="alert">
          <p className={styles.formError}>{notice.message}</p>
          {notice.recheck ? (
            <button type="button" className={styles.secondaryButton} onClick={onReload}>
              Reload your profile
            </button>
          ) : null}
        </div>
      )
  }
}

/** The worker's availability, what it affects, and the one switch. The
 * state is said in words (and shown by a badge), never by colour alone. */
function AvailabilitySection({
  availability,
  switching,
  disabled,
  notice,
  onSwitch,
  onReload,
}: {
  availability: WorkerAvailability
  switching: boolean
  disabled: boolean
  notice: Notice | null
  onSwitch: (next: WorkerAvailability) => void
  onReload: () => void
}) {
  const next: WorkerAvailability = availability === 'available' ? 'unavailable' : 'available'
  return (
    <section className={styles.results} aria-labelledby="wp-availability-heading" aria-busy={switching || undefined}>
      <div className={styles.resultsHead}>
        <h2 className={styles.resultsTitle} id="wp-availability-heading">
          Availability
        </h2>
      </div>
      <p className={styles.summaryMeta} id="wp-availability-now">
        <span className={styles.statusBadge} data-availability={availability}>
          {AVAILABILITY_TEXT[availability].label}
        </span>{' '}
        You’re {AVAILABILITY_TEXT[availability].label.toLowerCase()}. {AVAILABILITY_TEXT[availability].detail}
      </p>
      <p className={styles.fieldHint} id="wp-availability-scope">
        {AVAILABILITY_SCOPE}
      </p>
      <div className={styles.actions}>
        <button
          type="button"
          className={styles.secondaryButton}
          onClick={() => onSwitch(next)}
          disabled={disabled}
          aria-busy={switching || undefined}
          aria-describedby="wp-availability-now wp-availability-scope"
        >
          {switching ? 'Saving…' : AVAILABILITY_TEXT[next].switchTo}
        </button>
      </div>
      <SaveNotice notice={notice} subject="availability" onReload={onReload} />
    </section>
  )
}

/** What the worker can see but not change here. */
function ReadOnlyDetails({ profile }: { profile: WorkerProfile }) {
  return (
    <section className={styles.results} aria-labelledby="wp-readonly-heading">
      <div className={styles.resultsHead}>
        <h2 className={styles.resultsTitle} id="wp-readonly-heading">
          Set by the marketplace
        </h2>
        <p className={styles.resultsSub}>These can’t be changed on this page.</p>
      </div>
      <dl className={styles.detailList}>
        <div>
          <dt>Verification</dt>
          <dd>{profile.verificationStatus === 'verified' ? 'Verified' : 'Not verified yet'}</dd>
        </div>
        <div>
          <dt>Skills</dt>
          <dd>{profile.skills.length === 0 ? 'None listed' : profile.skills.map(tagLabel).join(', ')}</dd>
        </div>
        <div>
          <dt>On the marketplace since</dt>
          <dd>{shortDate(profile.createdAt)}</dd>
        </div>
      </dl>
    </section>
  )
}

function Field({ id, label, optional = false, error, hint, children }: { id: string; label: string; optional?: boolean; error?: string; hint?: string; children: ReactNode }) {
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
