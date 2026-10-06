import { cachedLive, liveLoad } from './resource'
import type { Resource } from './resource'
import type { CategoryId, LiveTask, LiveWorker, LiveWorld, TaskSplit, Urgency } from '../types'

/**
 * Live readers for demo/app.py's read-only routes that Ranking did not
 * already use: GET /health, /api/world, /api/workers, /api/tasks. Each maps
 * the backend's snake_case JSON field-for-field into the UI types — no
 * derived value, no default substituted for a missing field.
 */

const URGENCY_BY_LEVEL: Record<number, Urgency> = { 1: 'low', 2: 'standard', 3: 'urgent' }

export function urgencyFromLevel(level: number): Urgency {
  return URGENCY_BY_LEVEL[level] ?? 'standard'
}

export function loadHealth(signal: AbortSignal): Promise<Resource<{ status: string; service: string }>> {
  return liveLoad<{ status: string; service: string }, { status: string; service: string }>('/health', signal, (raw) => ({ data: raw }))
}

interface RawWorld {
  world_id: string
  world_seed: number
  n_workers: number
  n_customers: number
  n_tasks: number
  window_days: number
  detour_factor: number
  exposure_top_n: number
  baseline_policy_epsilon: number
  capacity_enabled: boolean
  model_type: string
  feature_set: string
  feature_names: string[]
}

export function loadLiveWorld(signal: AbortSignal): Resource<LiveWorld> | Promise<Resource<LiveWorld>> {
  return cachedLive('world', signal, (s) => liveLoad<RawWorld, LiveWorld>('/api/world', s, (raw) => ({
    data: {
      worldId: raw.world_id,
      worldSeed: raw.world_seed,
      nWorkers: raw.n_workers,
      nCustomers: raw.n_customers,
      nTasks: raw.n_tasks,
      windowDays: raw.window_days,
      detourFactor: raw.detour_factor,
      exposureTopN: raw.exposure_top_n,
      baselinePolicyEpsilon: raw.baseline_policy_epsilon,
      capacityEnabled: raw.capacity_enabled,
      modelType: raw.model_type,
      featureSet: raw.feature_set,
      featureNames: raw.feature_names,
    },
    meta: { worldId: raw.world_id, seed: raw.world_seed },
  })))
}

interface RawWorker {
  worker_id: string
  zone_id: string
  service_radius_km: number
  declared_category: string | null
  declared_subskill_tags: string[] | null
  years_experience: number
  declared_price: number | null
  verification_flag: boolean
  bio_text: string
  joined_at: string
}

export function mapLiveWorker(w: Omit<RawWorker, 'worker_id'> & { worker_id?: string }, workerId?: string): LiveWorker {
  return {
    workerId: w.worker_id ?? workerId ?? '',
    zoneId: w.zone_id,
    serviceRadiusKm: w.service_radius_km,
    declaredCategory: w.declared_category as CategoryId | null,
    declaredSubskillTags: w.declared_subskill_tags ?? [],
    yearsExperience: w.years_experience,
    declaredPrice: w.declared_price,
    verificationFlag: w.verification_flag,
    bioText: w.bio_text,
    joinedAt: w.joined_at,
  }
}

export type { RawWorker }

export function loadLiveWorkers(signal: AbortSignal): Resource<LiveWorker[]> | Promise<Resource<LiveWorker[]>> {
  return cachedLive('workers', signal, (s) => liveLoad<{ world_id: string; count: number; workers: RawWorker[] }, LiveWorker[]>('/api/workers', s, (raw) => ({
    data: raw.workers.map((w) => mapLiveWorker(w)),
    meta: { worldId: raw.world_id },
  })))
}

interface RawTask {
  task_id: string
  customer_id: string
  zone_id: string
  declared_category: string | null
  free_text: string
  urgency: number
  budget: number | null
  posted_at: string
  candidate_pool_size: number
  split_name: string | null
}

/** A task row as nested inside /api/ranking and /api/exposure responses,
 * which carry the pool size and split at the top level instead. */
type RawNestedTask = Omit<RawTask, 'candidate_pool_size' | 'split_name'> & { candidate_pool_size?: number; split_name?: string | null }

export function mapLiveTask(t: RawNestedTask, poolSize?: number, split?: string | null): LiveTask {
  return {
    taskId: t.task_id,
    customerId: t.customer_id,
    zoneId: t.zone_id,
    declaredCategory: t.declared_category as CategoryId | null,
    freeText: t.free_text,
    urgency: urgencyFromLevel(t.urgency),
    urgencyLevel: t.urgency,
    budget: t.budget,
    postedAt: t.posted_at,
    candidatePoolSize: t.candidate_pool_size ?? poolSize ?? 0,
    split: ((t.split_name ?? split) as TaskSplit | null | undefined) ?? null,
  }
}

export type { RawTask, RawNestedTask }

/** GET /api/tasks — every task in the live demo world, posted_at order,
 * each with its real W(q) size (simulator.candidate_filter, observable-only). */
export function loadLiveTasks(signal: AbortSignal): Resource<LiveTask[]> | Promise<Resource<LiveTask[]>> {
  return cachedLive('tasks', signal, (s) => liveLoad<{ world_id: string; count: number; tasks: RawTask[] }, LiveTask[]>('/api/tasks', s, (raw) => ({
    data: raw.tasks.map((t) => mapLiveTask(t)),
    meta: { worldId: raw.world_id },
  })))
}
