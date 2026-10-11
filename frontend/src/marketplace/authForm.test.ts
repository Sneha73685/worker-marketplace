import { describe, expect, it } from 'vitest'
import {
  bioError,
  canonicalPhone,
  codePointLength,
  EMPTY_SIGN_UP,
  firstErrorField,
  nameError,
  newPasswordError,
  parsePrice,
  parseServiceRadius,
  parseYearsExperience,
  phoneError,
  SIGN_UP_FIELD_ORDER,
  validateSignIn,
  validateSignUp,
} from './authForm'
import type { SignUpForm } from './authForm'

const CHOICES = { zoneIds: ['jayanagar', 'koramangala'], categoryIds: ['plumbing', 'electrical'] }

const CUSTOMER_FORM: SignUpForm = { ...EMPTY_SIGN_UP, role: 'customer', phone: '98765 43210', password: 'a'.repeat(12), name: '  Asha  ', zoneId: 'jayanagar' }

const WORKER_FORM: SignUpForm = {
  ...CUSTOMER_FORM,
  role: 'worker',
  name: 'Ravi',
  categoryId: 'plumbing',
  serviceRadiusKm: '7.5',
  yearsExperience: '4',
  price: '450',
  bio: '',
}

describe('phone', () => {
  it('accepts 10 to 15 ASCII digits with an optional leading +, ignoring spaces and hyphens', () => {
    expect(canonicalPhone('9876543210')).toBe('9876543210')
    expect(canonicalPhone('+91 98765-43210')).toBe('+919876543210')
    expect(canonicalPhone('  987654321012345  ')).toBe('987654321012345')
    expect(phoneError('98765 43210')).toBeNull()
  })

  it('refuses too few or too many digits, a misplaced +, other separators and non-ASCII digits', () => {
    for (const bad of ['987654321', '9876543210123456', '98765+43210', '++9876543210', '(987) 654-3210', '987.654.3210', '٩٨٧٦٥٤٣٢١٠', '9876543210x']) {
      expect(canonicalPhone(bad), bad).toBeNull()
      expect(phoneError(bad), bad).not.toBeNull()
    }
    expect(phoneError('   ')).toBe('Enter your phone number.')
  })
})

describe('new password', () => {
  it('needs 12 to 128 characters, counted as code points and never trimmed', () => {
    expect(newPasswordError('a'.repeat(11))).toMatch(/at least 12/)
    expect(newPasswordError('a'.repeat(12))).toBeNull()
    expect(newPasswordError('a'.repeat(128))).toBeNull()
    expect(newPasswordError('a'.repeat(129))).toMatch(/at most 128/)
    // Spaces count: eleven letters plus a trailing space is twelve characters.
    expect(newPasswordError(`${'a'.repeat(11)} `)).toBeNull()
    expect(newPasswordError(' '.repeat(12))).toBeNull()
    // 12 emoji are 24 UTF-16 units but 12 characters, as the backend counts.
    expect(codePointLength('😀'.repeat(12))).toBe(12)
    expect(newPasswordError('😀'.repeat(11))).toMatch(/at least 12/)
    expect(newPasswordError('😀'.repeat(128))).toBeNull()
    expect(newPasswordError('😀'.repeat(129))).toMatch(/at most 128/)
    expect(newPasswordError('')).toBe('Choose a password.')
  })

  it('refuses an unpaired surrogate the backend could not store', () => {
    expect(newPasswordError(`${'a'.repeat(12)}\uD800`)).toMatch(/can’t be saved/)
  })
})

describe('name, numbers and bio', () => {
  it('names: non-blank, at most 100 characters after trimming', () => {
    expect(nameError('   ')).toBe('Enter your name.')
    expect(nameError('a'.repeat(100))).toBeNull()
    expect(nameError(`  ${'a'.repeat(100)}  `)).toBeNull()
    expect(nameError('a'.repeat(101))).toMatch(/at most 100/)
  })

  it('service radius: above 0, at most 50, decimals allowed', () => {
    expect(parseServiceRadius('0')).toEqual(expect.any(String))
    expect(parseServiceRadius('0.0')).toEqual(expect.any(String))
    expect(parseServiceRadius('0.1')).toBe(0.1)
    expect(parseServiceRadius('50')).toBe(50)
    expect(parseServiceRadius('.5')).toBe(0.5)
    expect(parseServiceRadius('5.')).toBe(5)
    expect(parseServiceRadius('50.0001')).toEqual(expect.any(String))
    for (const bad of ['', '-1', '1e1', 'Infinity', 'NaN', '5 km', '.', '0x10', '1.2.3']) expect(parseServiceRadius(bad), bad).toEqual(expect.any(String))
  })

  it('years of experience: a whole number from 0 to 60', () => {
    expect(parseYearsExperience('0')).toBe(0)
    expect(parseYearsExperience('60')).toBe(60)
    for (const bad of ['', '-1', '61', '2.5', '1e1', 'two']) expect(parseYearsExperience(bad), bad).toEqual(expect.any(String))
  })

  it('price: a whole number from 1 to 100,000', () => {
    expect(parsePrice('1')).toBe(1)
    expect(parsePrice('100000')).toBe(100_000)
    for (const bad of ['', '0', '100001', '99.5', '-5', '1,000', '99999999999999999999']) expect(parsePrice(bad), bad).toEqual(expect.any(String))
  })

  it('bio: optional, at most 1,000 characters', () => {
    expect(bioError('')).toBeNull()
    expect(bioError('a'.repeat(1000))).toBeNull()
    expect(bioError('a'.repeat(1001))).toMatch(/at most 1,000/)
  })
})

describe('validateSignIn', () => {
  it('sends the phone and password exactly as typed', () => {
    expect(validateSignIn({ phone: ' 98765-43210 ', password: '  spaced  ' })).toEqual({
      ok: true,
      value: { phone: ' 98765-43210 ', password: '  spaced  ' },
    })
  })

  it('needs a valid phone and any password: length rules are for new passwords only', () => {
    expect(validateSignIn({ phone: '123', password: '' })).toEqual({ ok: false, errors: { phone: expect.any(String), password: 'Enter your password.' } })
    expect(validateSignIn({ phone: '9876543210', password: 'short' }).ok).toBe(true)
  })
})

describe('validateSignUp', () => {
  it('builds a customer signup with only customer fields, the name trimmed and the password untouched', () => {
    const typedWorkerFields = { ...CUSTOMER_FORM, password: ` ${'p'.repeat(11)}`, categoryId: 'plumbing', price: '9', bio: 'left over' }
    expect(validateSignUp(typedWorkerFields, CHOICES)).toEqual({
      ok: true,
      value: { role: 'customer', phone: '98765 43210', password: ` ${'p'.repeat(11)}`, name: 'Asha', zoneId: 'jayanagar' },
    })
  })

  it('builds a worker signup with numbers parsed and a blank bio omitted', () => {
    const result = validateSignUp(WORKER_FORM, CHOICES)
    expect(result).toEqual({
      ok: true,
      value: {
        role: 'worker',
        phone: '98765 43210',
        password: 'a'.repeat(12),
        name: 'Ravi',
        zoneId: 'jayanagar',
        serviceRadiusKm: 7.5,
        categoryId: 'plumbing',
        yearsExperience: 4,
        price: 450,
      },
    })
    expect(result.ok && 'bio' in result.value).toBe(false)
    expect(validateSignUp({ ...WORKER_FORM, bio: '  Fixes leaks.  ' }, CHOICES)).toMatchObject({ ok: true, value: { bio: 'Fixes leaks.' } })
  })

  it('accepts only zone and category IDs from the reference data', () => {
    expect(validateSignUp({ ...CUSTOMER_FORM, zoneId: 'atlantis' }, CHOICES)).toEqual({ ok: false, errors: { zoneId: 'Choose your area.' } })
    expect(validateSignUp({ ...CUSTOMER_FORM, zoneId: '' }, CHOICES)).toEqual({ ok: false, errors: { zoneId: 'Choose your area.' } })
    expect(validateSignUp({ ...WORKER_FORM, categoryId: 'astrology' }, CHOICES)).toEqual({ ok: false, errors: { categoryId: 'Choose the service you offer.' } })
    expect(validateSignUp(WORKER_FORM, { zoneIds: [], categoryIds: [] }).ok).toBe(false)
  })

  it('reports every invalid worker field, and the first one in display order', () => {
    const result = validateSignUp({ ...EMPTY_SIGN_UP, role: 'worker', bio: 'x'.repeat(1001) }, CHOICES)
    expect(result.ok).toBe(false)
    if (result.ok) return
    expect(Object.keys(result.errors).sort()).toEqual(
      ['bio', 'categoryId', 'name', 'password', 'phone', 'price', 'serviceRadiusKm', 'yearsExperience', 'zoneId'].sort(),
    )
    expect(firstErrorField(SIGN_UP_FIELD_ORDER, result.errors)).toBe('name')
    expect(firstErrorField(SIGN_UP_FIELD_ORDER, { price: 'x', zoneId: 'y' })).toBe('zoneId')
    expect(firstErrorField(SIGN_UP_FIELD_ORDER, {})).toBeNull()
  })

  it('ignores invalid worker-only fields for a customer', () => {
    expect(validateSignUp({ ...CUSTOMER_FORM, price: '0', serviceRadiusKm: '99', categoryId: 'nope' }, CHOICES).ok).toBe(true)
  })
})
