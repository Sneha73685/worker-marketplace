import { describe, expect, it } from 'vitest'
import { initialForm, NOT_SURE, validate } from './requestForm'
import marketplaceSource from './MarketplaceView.tsx?raw'

describe('the customer request form', () => {
  it('defaults the area to the signed-in customer’s own zone', () => {
    expect(initialForm('koramangala', ['jayanagar', 'koramangala']).zoneId).toBe('koramangala')
    // A zone the reference data no longer has is not invented.
    expect(initialForm('atlantis', ['jayanagar', 'koramangala']).zoneId).toBe('')
  })

  it('has no customer fields: the request is made for the signed-in customer', () => {
    const form = { ...initialForm('jayanagar', ['jayanagar']), description: '  Fix the fan  ', category: NOT_SURE, budget: '500' }
    expect(Object.keys(form).sort()).toEqual(['budget', 'category', 'description', 'urgency', 'zoneId'])
    expect(validate(form)).toEqual({
      errors: {},
      input: { description: 'Fix the fan', zoneId: 'jayanagar', categoryId: null, budget: 500, urgency: null },
    })
  })

  it('still checks the request fields', () => {
    const result = validate({ ...initialForm('', []), budget: 'lots' })
    expect(result.input).toBeNull()
    expect(Object.keys(result.errors).sort()).toEqual(['budget', 'description', 'zoneId'])
  })

  it('the page never creates or recreates a customer', () => {
    expect(marketplaceSource).not.toMatch(/createCustomer|customerRef|autoComplete="tel"/)
  })
})
