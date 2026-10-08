import type { LiveTask } from '../lib/types'

/**
 * The customer's service request, as typed into the Marketplace form.
 * `category` is a taxonomy category id, OTHER (the world's own
 * uncategorised requests), or '' (any).
 */
export interface ServiceRequest {
  description: string
  category: string
  zoneId: string
  budget: string
}

export const OTHER_CATEGORY = 'other'

export const EMPTY_REQUEST: ServiceRequest = { description: '', category: '', zoneId: '', budget: '' }

export interface RequestMatch {
  task: LiveTask
  sameCategory: boolean
  sameZone: boolean
}

const STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'need', 'needs', 'want', 'have', 'has', 'been', 'going', 'some', 'someone',
  'please', 'would', 'like', 'into', 'from', 'are', 'was', 'our', 'your', 'can', 'get', 'got', 'while', 'more', 'than', 'quick',
])

function tokens(text: string): Set<string> {
  return new Set(text.toLowerCase().split(/[^a-z]+/).filter((w) => w.length >= 3 && !STOPWORDS.has(w)))
}

function overlap(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0
  let shared = 0
  for (const w of a) if (b.has(w)) shared++
  return shared / (a.size + b.size - shared)
}

function inCategory(t: LiveTask, category: string): boolean {
  if (!category) return true
  return category === OTHER_CATEGORY ? t.declaredCategory === null : t.declaredCategory === category
}

/**
 * The demo backend ranks only the simulated city's own requests, so a typed
 * request is matched to the closest one: same category first, then same
 * area, then shared wording, then budget — preferring requests that have
 * eligible workers. Deterministic (ties break on task id). The page always
 * tells the customer which request was matched; nothing is re-ranked here.
 */
export function matchRequest(request: ServiceRequest, tasks: LiveTask[]): RequestMatch | null {
  const words = tokens(request.description)
  const budget = Number(request.budget)
  const hasBudget = request.budget.trim() !== '' && Number.isFinite(budget) && budget > 0

  let pool = tasks.filter((t) => inCategory(t, request.category))
  if (pool.length === 0) pool = tasks
  const staffed = pool.filter((t) => t.candidatePoolSize > 0)
  if (staffed.length > 0) pool = staffed
  if (pool.length === 0) return null

  const score = (t: LiveTask) =>
    (request.zoneId && t.zoneId === request.zoneId ? 3 : 0) +
    4 * overlap(words, tokens(t.freeText)) +
    (hasBudget && t.budget !== null ? Math.max(0, 1 - Math.abs(budget - t.budget) / Math.max(budget, t.budget)) : 0)

  const best = [...pool].sort((a, b) => score(b) - score(a) || a.taskId.localeCompare(b.taskId))[0]
  return {
    task: best,
    sameCategory: request.category ? inCategory(best, request.category) : true,
    sameZone: request.zoneId ? best.zoneId === request.zoneId : true,
  }
}

/** The form, pre-filled from an existing request (a deep link or an example). */
export function requestFromTask(t: LiveTask): ServiceRequest {
  return {
    description: t.freeText,
    category: t.declaredCategory ?? OTHER_CATEGORY,
    zoneId: t.zoneId,
    budget: t.budget === null ? '' : String(Math.round(t.budget)),
  }
}
