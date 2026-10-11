import type { ServiceRequestUrgency } from '../lib/types'
import type { PendingRequestPayload } from './requestRecovery'

/**
 * The customer Marketplace's request form, as pure functions. The customer
 * is not a form field: requests are made for the signed-in customer.
 */

/** UI-only choice for "I don't know which service": sent as category_id null. */
export const NOT_SURE = 'not_sure'
/** marketplace/validation.py: DESCRIPTION_MAX_LENGTH. */
export const DESCRIPTION_MAX = 1000

export interface FormState {
  description: string
  /** '' (any), a taxonomy category id, or NOT_SURE. */
  category: string
  zoneId: string
  budget: string
  urgency: '' | ServiceRequestUrgency
}

export type FieldName = 'description' | 'zoneId' | 'budget'
export type FieldErrors = Partial<Record<FieldName, string>>
export const FIELD_ORDER: FieldName[] = ['description', 'zoneId', 'budget']

/** An empty form whose area is the customer's own (their profile's zone),
 * if the reference data still has it. */
export function initialForm(profileZoneId: string, zoneIds: readonly string[]): FormState {
  return { description: '', category: '', zoneId: zoneIds.includes(profileZoneId) ? profileZoneId : '', budget: '', urgency: '' }
}

/** The request fields as sent: trimmed and converted. The customer is not
 * part of the form — it is the signed-in customer. */
export type ValidRequest = PendingRequestPayload

export function validate(form: FormState): { errors: FieldErrors; input: ValidRequest | null } {
  const errors: FieldErrors = {}
  const description = form.description.trim()
  const budget = form.budget.trim()
  if (!description) errors.description = 'Describe what you need done.'
  else if (description.length > DESCRIPTION_MAX) errors.description = `Keep the description to ${DESCRIPTION_MAX} characters or fewer.`
  if (!form.zoneId) errors.zoneId = 'Choose the area where the work is.'
  if (budget && !/^\d+$/.test(budget)) errors.budget = 'Enter the budget in whole rupees, or leave it blank.'
  if (Object.keys(errors).length > 0) return { errors, input: null }
  return {
    errors,
    input: {
      description,
      categoryId: form.category === '' || form.category === NOT_SURE ? null : form.category,
      zoneId: form.zoneId,
      budget: budget ? Number(budget) : null,
      urgency: form.urgency || null,
    },
  }
}
