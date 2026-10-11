import type { AccountRole, SignUpInput } from '../lib/types'

/**
 * Client-side checks for the sign-in and create-account forms, mirroring
 * marketplace/validation.py so most mistakes are caught before a request.
 * Usability only: the backend validates everything again and is the
 * authority. Pure — no React, no storage, nothing logged.
 *
 * Lengths are counted in Unicode code points, as Python's len() counts
 * them, so an emoji is one character here as it is on the server.
 */

// The backend's limits (marketplace/validation.py).
export const PASSWORD_MIN_LENGTH = 12
export const PASSWORD_MAX_LENGTH = 128
export const NAME_MAX_LENGTH = 100
export const BIO_MAX_LENGTH = 1000
export const SERVICE_RADIUS_KM_MAX = 50
export const YEARS_EXPERIENCE_MAX = 60
export const PRICE_MIN = 1
export const PRICE_MAX = 100_000

/** canonical_login_phone: surrounding whitespace, spaces and hyphens
 * removed, an optional leading "+", then 10–15 ASCII digits. */
const PHONE_PATTERN = /^\+?[0-9]{10,15}$/
const PHONE_SEPARATORS = /[ -]/g
/** An unpaired UTF-16 surrogate: JSON can carry it, the backend refuses it. */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/

export function codePointLength(value: string): number {
  return Array.from(value).length
}

/** The phone as the backend will store it, or null if it isn't valid. */
export function canonicalPhone(value: string): string | null {
  const canonical = value.trim().replace(PHONE_SEPARATORS, '')
  return PHONE_PATTERN.test(canonical) ? canonical : null
}

export function phoneError(value: string): string | null {
  if (!value.trim()) return 'Enter your phone number.'
  if (canonicalPhone(value) === null) return 'Enter a phone number of 10 to 15 digits (a leading + is fine; spaces and hyphens are ignored).'
  return null
}

/** For a new password. Never trimmed: spaces are part of a password. */
export function newPasswordError(value: string): string | null {
  if (!value) return 'Choose a password.'
  const length = codePointLength(value)
  if (length < PASSWORD_MIN_LENGTH) return `Use at least ${PASSWORD_MIN_LENGTH} characters.`
  if (length > PASSWORD_MAX_LENGTH) return `Use at most ${PASSWORD_MAX_LENGTH} characters.`
  if (LONE_SURROGATE.test(value)) return 'The password contains characters that can’t be saved.'
  return null
}

/** For signing in: only presence. Length rules belong to choosing a
 * password; a wrong guess should get the server's one generic answer. */
export function currentPasswordError(value: string): string | null {
  return value ? null : 'Enter your password.'
}

export function nameError(value: string): string | null {
  const name = value.trim()
  if (!name) return 'Enter your name.'
  if (codePointLength(name) > NAME_MAX_LENGTH) return `Use at most ${NAME_MAX_LENGTH} characters.`
  if (LONE_SURROGATE.test(name)) return 'The name contains characters that can’t be saved.'
  return null
}

/** A choice must be one the reference data offers: no IDs are invented. */
export function choiceError(value: string, allowed: readonly string[], message: string): string | null {
  return allowed.includes(value) ? null : message
}

const DECIMAL = /^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$/
const WHOLE = /^[0-9]+$/

/** Above 0 and at most 50 km; decimals allowed (the backend accepts any number). */
export function parseServiceRadius(value: string): number | string {
  const text = value.trim()
  if (!text) return 'Enter how far you travel, in km.'
  const radius = Number(text)
  if (!DECIMAL.test(text) || !Number.isFinite(radius) || radius <= 0 || radius > SERVICE_RADIUS_KM_MAX) {
    return `Enter a distance above 0 and at most ${SERVICE_RADIUS_KM_MAX} km.`
  }
  return radius
}

/** A whole number from `min` to `max`, or the message to show. */
function parseWhole(value: string, min: number, max: number, empty: string, invalid: string): number | string {
  const text = value.trim()
  if (!text) return empty
  const n = Number(text)
  if (!WHOLE.test(text) || !Number.isSafeInteger(n) || n < min || n > max) return invalid
  return n
}

export function parseYearsExperience(value: string): number | string {
  return parseWhole(value, 0, YEARS_EXPERIENCE_MAX, 'Enter your years of experience.', `Enter a whole number of years from 0 to ${YEARS_EXPERIENCE_MAX}.`)
}

export function parsePrice(value: string): number | string {
  return parseWhole(value, PRICE_MIN, PRICE_MAX, 'Enter your price per visit.', `Enter a whole number of rupees from ${PRICE_MIN} to ${PRICE_MAX.toLocaleString('en-IN')}.`)
}

/** Optional: blank is fine (and is not sent). */
export function bioError(value: string): string | null {
  const bio = value.trim()
  if (codePointLength(bio) > BIO_MAX_LENGTH) return `Use at most ${BIO_MAX_LENGTH.toLocaleString('en-IN')} characters.`
  if (LONE_SURROGATE.test(bio)) return 'The description contains characters that can’t be saved.'
  return null
}

// ---------------------------------------------------------------------------
// Whole forms
// ---------------------------------------------------------------------------

export interface SignInForm {
  phone: string
  password: string
}

export type SignInField = keyof SignInForm

export interface SignUpForm {
  role: AccountRole
  phone: string
  password: string
  name: string
  zoneId: string
  // Worker only (ignored for a customer):
  serviceRadiusKm: string
  categoryId: string
  yearsExperience: string
  price: string
  bio: string
}

export type SignUpField = Exclude<keyof SignUpForm, 'role'>

export const EMPTY_SIGN_IN: SignInForm = { phone: '', password: '' }

export const EMPTY_SIGN_UP: SignUpForm = {
  role: 'customer',
  phone: '',
  password: '',
  name: '',
  zoneId: '',
  serviceRadiusKm: '',
  categoryId: '',
  yearsExperience: '',
  price: '',
  bio: '',
}

/** The order fields appear in, so focus can go to the first error. */
export const SIGN_UP_FIELD_ORDER: readonly SignUpField[] = [
  'name',
  'phone',
  'password',
  'zoneId',
  'categoryId',
  'serviceRadiusKm',
  'yearsExperience',
  'price',
  'bio',
]

export const SIGN_IN_FIELD_ORDER: readonly SignInField[] = ['phone', 'password']

export type Validated<F extends string, T> = { ok: true; value: T } | { ok: false; errors: Partial<Record<F, string>> }

/** The phone is sent as typed (the backend normalizes it the same way);
 * the password exactly as typed. */
export function validateSignIn(form: SignInForm): Validated<SignInField, { phone: string; password: string }> {
  const errors: Partial<Record<SignInField, string>> = {}
  const phone = phoneError(form.phone)
  if (phone) errors.phone = phone
  const password = currentPasswordError(form.password)
  if (password) errors.password = password
  if (Object.keys(errors).length > 0) return { ok: false, errors }
  return { ok: true, value: { phone: form.phone, password: form.password } }
}

/** The zone and category IDs a signup may use: the reference data's own. */
export interface SignUpChoices {
  zoneIds: readonly string[]
  categoryIds: readonly string[]
}

/**
 * The exact SignUpInput for the backend, or the errors to show. Only the
 * role's own fields are sent: a customer's form never sends worker fields
 * that were typed before switching role. A blank bio is omitted (the
 * backend's default), as are skills and availability.
 */
export function validateSignUp(form: SignUpForm, choices: SignUpChoices): Validated<SignUpField, SignUpInput> {
  const errors: Partial<Record<SignUpField, string>> = {}
  const check = (field: SignUpField, error: string | null) => {
    if (error) errors[field] = error
  }
  check('name', nameError(form.name))
  check('phone', phoneError(form.phone))
  check('password', newPasswordError(form.password))
  check('zoneId', choiceError(form.zoneId, choices.zoneIds, 'Choose your area.'))

  const name = form.name.trim()
  if (form.role === 'customer') {
    if (Object.keys(errors).length > 0) return { ok: false, errors }
    return { ok: true, value: { role: 'customer', phone: form.phone, password: form.password, name, zoneId: form.zoneId } }
  }

  check('categoryId', choiceError(form.categoryId, choices.categoryIds, 'Choose the service you offer.'))
  const radius = parseServiceRadius(form.serviceRadiusKm)
  if (typeof radius === 'string') errors.serviceRadiusKm = radius
  const years = parseYearsExperience(form.yearsExperience)
  if (typeof years === 'string') errors.yearsExperience = years
  const price = parsePrice(form.price)
  if (typeof price === 'string') errors.price = price
  check('bio', bioError(form.bio))
  if (Object.keys(errors).length > 0 || typeof radius === 'string' || typeof years === 'string' || typeof price === 'string') {
    return { ok: false, errors }
  }
  const bio = form.bio.trim()
  return {
    ok: true,
    value: {
      role: 'worker',
      phone: form.phone,
      password: form.password,
      name,
      zoneId: form.zoneId,
      serviceRadiusKm: radius,
      categoryId: form.categoryId,
      yearsExperience: years,
      price,
      ...(bio ? { bio } : {}),
    },
  }
}

/** The first field (in display order) that has an error. */
export function firstErrorField<F extends string>(order: readonly F[], errors: Partial<Record<F, string>>): F | null {
  return order.find((field) => errors[field] !== undefined) ?? null
}
