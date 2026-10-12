import { getWorkerProfile, MarketplaceApiError, updateWorkerProfile } from '../lib/api'
import type { SignedInAccount, WorkerAvailability, WorkerProfile, WorkerProfileChanges } from '../lib/types'
import { sessionLost } from './access'
import { bioError, choiceError, nameError, parsePrice, parseServiceRadius, parseYearsExperience, phoneError } from './authForm'
import type { Validated } from './authForm'
import type { AccountCheck } from './session'

/**
 * The worker's own profile page (/marketplace/worker-profile): the backend
 * calls, bound to the signed-in worker, and the page's pure decisions.
 *
 * Every call carries the session's own worker profile ID — never one
 * typed, stored or taken from the URL — and the backend enforces it: any
 * other ID is 404 `worker_not_found`. Only WorkerProfileChanges fields are
 * ever sent (never skills, availability, verification status, id or
 * created_at), and only the ones the worker actually changed. The checks
 * here mirror marketplace/validation.py for usability; the backend
 * validates the whole profile again and is the authority.
 */

/** The calls the page makes (lib/api in the app, fakes in tests). */
export interface WorkerProfileApi {
  get(workerId: string, signal: AbortSignal): Promise<WorkerProfile>
  update(workerId: string, changes: WorkerProfileChanges, signal: AbortSignal): Promise<WorkerProfile>
}

export const WORKER_PROFILE_API: WorkerProfileApi = { get: getWorkerProfile, update: updateWorkerProfile }

export interface WorkerProfileCalls {
  /** The signed-in worker's own profile ID. */
  readonly workerId: string
  /** The signed-in account, whose session the header shows. */
  readonly accountId: string
  load(signal: AbortSignal): Promise<WorkerProfile>
  save(changes: WorkerProfileChanges, signal: AbortSignal): Promise<WorkerProfile>
}

/** The profile calls for `account`, which must be a worker. */
export function bindWorkerProfile(account: SignedInAccount, api: WorkerProfileApi = WORKER_PROFILE_API): WorkerProfileCalls {
  if (account.role !== 'worker') throw new Error('Only a signed-in worker has a worker profile.')
  const workerId = account.profile.id
  return {
    workerId,
    accountId: account.account.id,
    load: (signal) => api.get(workerId, signal),
    save: (changes, signal) => api.update(workerId, changes, signal),
  }
}

// ---------------------------------------------------------------------------
// The form
// ---------------------------------------------------------------------------

/** The editable fields as typed. Skills, availability and verification
 * status are deliberately absent: they are not edited on this page. */
export interface ProfileForm {
  name: string
  phone: string
  zoneId: string
  categoryId: string
  serviceRadiusKm: string
  yearsExperience: string
  price: string
  bio: string
}

export type ProfileField = keyof ProfileForm

/** The order fields appear in, so focus can go to the first error. */
export const PROFILE_FIELD_ORDER: readonly ProfileField[] = ['name', 'phone', 'zoneId', 'categoryId', 'serviceRadiusKm', 'yearsExperience', 'price', 'bio']

/** The form showing `profile` exactly as the backend has it. */
export function profileForm(profile: WorkerProfile): ProfileForm {
  return {
    name: profile.name,
    phone: profile.phone,
    zoneId: profile.zoneId,
    categoryId: profile.categoryId,
    serviceRadiusKm: String(profile.serviceRadiusKm),
    yearsExperience: String(profile.yearsExperience),
    price: String(profile.price),
    bio: profile.bio ?? '',
  }
}

/** The fields whose text differs from what the profile showed. */
export function editedFields(profile: WorkerProfile, form: ProfileForm): ProfileField[] {
  const shown = profileForm(profile)
  return PROFILE_FIELD_ORDER.filter((field) => form[field] !== shown[field])
}

/** The zone and category IDs the form may send: the reference data's own. */
export interface ProfileChoices {
  zoneIds: readonly string[]
  categoryIds: readonly string[]
}

/**
 * The changes to send, or the errors to show. Only fields whose text the
 * worker edited are checked and considered (an untouched field is never
 * sent, so a stored value the client's copy of the rules would read
 * differently can't block a save), and an edited field whose value comes
 * out equal to the stored one is not sent either. Values follow signup's
 * conventions (authForm.validateSignUp): the name and bio trimmed, the
 * phone as typed (the backend checks it in its canonical form and stores
 * it as given), numbers parsed; a bio cleared to blank is sent as null.
 * `{}` means there is nothing to save.
 */
export function profileChanges(profile: WorkerProfile, form: ProfileForm, choices: ProfileChoices): Validated<ProfileField, WorkerProfileChanges> {
  const errors: Partial<Record<ProfileField, string>> = {}
  const changes: WorkerProfileChanges = {}
  for (const field of editedFields(profile, form)) {
    switch (field) {
      case 'name': {
        const error = nameError(form.name)
        if (error) errors.name = error
        else if (form.name.trim() !== profile.name) changes.name = form.name.trim()
        break
      }
      case 'phone': {
        const error = phoneError(form.phone)
        if (error) errors.phone = error
        else changes.phone = form.phone
        break
      }
      case 'zoneId': {
        const error = choiceError(form.zoneId, choices.zoneIds, 'Choose your area.')
        if (error) errors.zoneId = error
        else changes.zoneId = form.zoneId
        break
      }
      case 'categoryId': {
        const error = choiceError(form.categoryId, choices.categoryIds, 'Choose the service you offer.')
        if (error) errors.categoryId = error
        else changes.categoryId = form.categoryId
        break
      }
      case 'serviceRadiusKm': {
        const radius = parseServiceRadius(form.serviceRadiusKm)
        if (typeof radius === 'string') errors.serviceRadiusKm = radius
        else if (radius !== profile.serviceRadiusKm) changes.serviceRadiusKm = radius
        break
      }
      case 'yearsExperience': {
        const years = parseYearsExperience(form.yearsExperience)
        if (typeof years === 'string') errors.yearsExperience = years
        else if (years !== profile.yearsExperience) changes.yearsExperience = years
        break
      }
      case 'price': {
        const price = parsePrice(form.price)
        if (typeof price === 'string') errors.price = price
        else if (price !== profile.price) changes.price = price
        break
      }
      case 'bio': {
        const error = bioError(form.bio)
        const bio = form.bio.trim() || null
        if (error) errors.bio = error
        else if (bio !== profile.bio) changes.bio = bio
        break
      }
    }
  }
  if (Object.keys(errors).length > 0) return { ok: false, errors }
  return { ok: true, value: changes }
}

/**
 * The form after the profile it was showing (`before`) was replaced by a
 * newer record (`after`) — e.g. after an availability save — keeping the
 * worker's unsaved edits: a field still showing `before`'s value takes
 * `after`'s; an edited one keeps its text. So an untouched field never
 * goes stale and is never sent back with an old value.
 */
export function rebaseForm(before: WorkerProfile, after: WorkerProfile, form: ProfileForm): ProfileForm {
  const shown = profileForm(before)
  const fresh = profileForm(after)
  const rebased = { ...form }
  for (const field of PROFILE_FIELD_ORDER) if (form[field] === shown[field]) rebased[field] = fresh[field]
  return rebased
}

// ---------------------------------------------------------------------------
// Availability
// ---------------------------------------------------------------------------

/** The only two availabilities (marketplace/validation.py AVAILABILITIES). */
export const AVAILABILITY_VALUES: readonly WorkerAvailability[] = ['available', 'unavailable']

export function isAvailability(value: unknown): value is WorkerAvailability {
  return AVAILABILITY_VALUES.includes(value as WorkerAvailability)
}

/** The PATCH for switching to `next`: exactly `{ availability }` — never
 * anything from the details form — `{}` if it is already `next`, or null
 * for anything but the two availabilities. */
export function availabilityChanges(profile: WorkerProfile, next: unknown): WorkerProfileChanges | null {
  if (!isAvailability(next)) return null
  return next === profile.availability ? {} : { availability: next }
}

/** What availability does, and does not, affect — shown beside the control
 * and in the inbox. (Unavailable workers never reach the candidate filter
 * and can't be requested; work already assigned, and stored
 * recommendation sets, are untouched.) */
export const AVAILABILITY_SCOPE =
  'Availability affects new recommendations and new requests only. It does not cancel existing assignments or change previously generated recommendations.'

export const AVAILABILITY_TEXT: Record<WorkerAvailability, { label: string; detail: string; switchTo: string }> = {
  available: {
    label: 'Available',
    detail: 'You can be recommended to customers for new requests, and customers can send you new requests.',
    switchTo: 'Mark me as available',
  },
  unavailable: {
    label: 'Unavailable',
    detail:
      'You won’t be recommended for new requests, and customers can’t send you new ones. Customers may still see you in recommendations made earlier, but can’t send you a request from them while you’re unavailable.',
    switchTo: 'Mark me as unavailable',
  },
}

/** The inbox's indicator: the availability the signed-in session holds,
 * or 'unknown' — never a guess — when it isn't one of the two. */
export function availabilityStatus(value: unknown): WorkerAvailability | 'unknown' {
  return isAvailability(value) ? value : 'unknown'
}

export const INBOX_AVAILABILITY_TEXT: Record<WorkerAvailability | 'unknown', string> = {
  available: 'You can be recommended for new requests and receive new requests.',
  unavailable:
    'You won’t be recommended for new requests or receive new ones. Requests already in your inbox and jobs you’ve accepted are unaffected: you can still accept, decline and complete them.',
  unknown: 'Your availability isn’t known right now. Check your profile to see it.',
}

// ---------------------------------------------------------------------------
// Loading and saving
// ---------------------------------------------------------------------------

export type LoadOutcome =
  | { kind: 'ready'; profile: WorkerProfile }
  /** The session was lost (sessionLost): it is being re-checked, and no
   * profile is shown meanwhile. */
  | { kind: 'session-lost' }
  | { kind: 'failed'; message: string }

/** Load the profile once. Null if aborted (the page went away, or a newer
 * load replaced this one): its answer must not be shown. */
export async function loadProfile(calls: WorkerProfileCalls, session: { verify(): boolean }, signal: AbortSignal): Promise<LoadOutcome | null> {
  let profile: WorkerProfile
  try {
    profile = await calls.load(signal)
  } catch (error) {
    if (signal.aborted) return null
    if (sessionLost(error, session)) return { kind: 'session-lost' }
    return { kind: 'failed', message: loadFailureMessage(error) }
  }
  if (signal.aborted) return null
  return { kind: 'ready', profile }
}

/** Fixed wording: never the server's own message, which can echo input. */
export function loadFailureMessage(error: unknown): string {
  if (error instanceof MarketplaceApiError && error.status !== null) {
    return error.status >= 500
      ? `The marketplace couldn’t load your profile right now (error ${error.status}). Please try again.`
      : `The marketplace couldn’t load your profile (error ${error.status}). Please try again.`
  }
  return 'We couldn’t load your profile. Check your connection and try again.'
}

/** Why a save did not (certainly) go through. 'field': the backend refused
 * one field's value; 'general': refused or failed as a whole; 'uncertain':
 * it may have been saved — reload to see. */
export type SaveFailure =
  | { kind: 'field'; field: ProfileField; message: string }
  | { kind: 'general'; message: string }
  | { kind: 'uncertain'; message: string }

export type SaveOutcome =
  | { kind: 'saved'; profile: WorkerProfile }
  /** Refused because the session was lost: nothing was saved, and the
   * session is being re-checked. */
  | { kind: 'session-lost' }
  | { kind: 'failed'; failure: SaveFailure }

/** Save `changes` once — never retried. Null if aborted. */
export async function saveProfile(
  calls: WorkerProfileCalls,
  changes: WorkerProfileChanges,
  session: { verify(): boolean },
  signal: AbortSignal,
): Promise<SaveOutcome | null> {
  let profile: WorkerProfile
  try {
    profile = await calls.save(changes, signal)
  } catch (error) {
    if (signal.aborted) return null
    if (sessionLost(error, session)) return { kind: 'session-lost' }
    return { kind: 'failed', failure: saveFailure(error) }
  }
  if (signal.aborted) return null
  return { kind: 'saved', profile }
}

/** The API field a backend `invalid_field` message is about: its messages
 * start with the field's name (marketplace/validation.py). */
const API_FIELDS: Record<string, ProfileField> = {
  name: 'name',
  phone: 'phone',
  zone_id: 'zoneId',
  category_id: 'categoryId',
  service_radius_km: 'serviceRadiusKm',
  years_experience: 'yearsExperience',
  price: 'price',
  bio: 'bio',
}

const RECHECK = 'Reload your profile to see what is saved before trying again.'

/** A failed save in fixed words — never the server's message, which can
 * echo the value. Only an answer that proves nothing was written is
 * reported as "not saved"; anything else says the outcome is unknown. */
export function saveFailure(error: unknown): SaveFailure {
  if (!(error instanceof MarketplaceApiError)) return { kind: 'uncertain', message: `Something went wrong while saving. ${RECHECK}` }
  const { status, code } = error
  if (status === null) return { kind: 'uncertain', message: `We couldn’t reach the marketplace, so we can’t tell whether your changes were saved. ${RECHECK}` }
  if (status >= 200 && status < 300) return { kind: 'uncertain', message: `Your changes may have been saved, but the marketplace’s answer couldn’t be read. ${RECHECK}` }
  if (status === 400 && code === 'invalid_field') {
    const field = API_FIELDS[error.message.split(' ', 1)[0]]
    if (field) return { kind: 'field', field, message: 'The marketplace didn’t accept this. Check it and try again.' }
    return { kind: 'general', message: 'The marketplace didn’t accept these details, so nothing was saved. Check each field and try again.' }
  }
  if (status >= 400 && status < 500) {
    if (status === 403) return { kind: 'general', message: 'The marketplace refused this request from this page, so nothing was saved. Reload the page and try again.' }
    return { kind: 'general', message: `The marketplace couldn’t apply these changes (error ${status}), so nothing was saved. Please try again.` }
  }
  return { kind: 'uncertain', message: `The marketplace couldn’t confirm your changes (error ${status}). ${RECHECK}` }
}

// ---------------------------------------------------------------------------
// The header, after a save
// ---------------------------------------------------------------------------

/** After a successful save, refresh the shared session profile (the
 * header's name) with the session's own 'verify' check. Its result is
 * separate from the save: 'refreshed' only if that check confirmed this
 * account (and so applied its new profile); 'not-refreshed' otherwise — the
 * save still stands. Null if aborted. Never throws, never retried. */
export async function refreshSessionProfile(
  session: { confirmAccount(accountId: string, signal?: AbortSignal): Promise<AccountCheck> },
  accountId: string,
  signal: AbortSignal,
): Promise<'refreshed' | 'not-refreshed' | null> {
  const check = await session.confirmAccount(accountId, signal).catch((): AccountCheck => 'unknown')
  if (signal.aborted) return null
  return check === 'confirmed' ? 'refreshed' : 'not-refreshed'
}
