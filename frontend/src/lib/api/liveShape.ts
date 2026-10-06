import type { RewardKind } from '../types'

/**
 * Response-shape readers shared by the live Evaluation and Inference loaders
 * (GET /api/evaluation, GET /api/inference). They validate and rename; they
 * never compute. A malformed response throws, which `liveLoad` turns into a
 * failed Resource — fixture data is never substituted.
 */

export type Raw = Record<string, unknown>

export interface ShapeReader {
  fail: (path: string, expected: string) => never
  obj: (raw: unknown, path: string) => Raw
  arr: (raw: unknown, path: string) => unknown[]
  str: (raw: Raw, key: string, path: string) => string
  bool: (raw: Raw, key: string, path: string) => boolean
  /** A number the backend always defines (counts, sizes, settings). */
  int: (raw: Raw, key: string, path: string) => number
  /** A float the backend may leave undefined (NaN, served as null) → NaN. */
  num: (raw: Raw, key: string, path: string) => number
  /** A field that is genuinely absent (null), kept as null. */
  opt: (raw: Raw, key: string, path: string) => number | null
}

export function shapeReader(route: string): ShapeReader {
  const fail = (path: string, expected: string): never => {
    throw new Error(`${route} returned an unexpected shape: ${path} is not ${expected}.`)
  }
  return {
    fail,
    obj: (raw, path) => {
      if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) fail(path, 'an object')
      return raw as Raw
    },
    arr: (raw, path) => {
      if (!Array.isArray(raw)) fail(path, 'an array')
      return raw as unknown[]
    },
    str: (raw, key, path) => {
      if (typeof raw[key] !== 'string') fail(`${path}.${key}`, 'a string')
      return raw[key] as string
    },
    bool: (raw, key, path) => {
      if (typeof raw[key] !== 'boolean') fail(`${path}.${key}`, 'a boolean')
      return raw[key] as boolean
    },
    int: (raw, key, path) => {
      if (typeof raw[key] !== 'number') fail(`${path}.${key}`, 'a number')
      return raw[key] as number
    },
    num: (raw, key, path) => {
      const v = raw[key]
      if (v === null) return Number.NaN
      if (typeof v !== 'number') fail(`${path}.${key}`, 'a number or null')
      return v as number
    },
    opt: (raw, key, path) => {
      const v = raw[key]
      if (v === null) return null
      if (typeof v !== 'number') fail(`${path}.${key}`, 'a number or null')
      return v as number
    },
  }
}

/** The scope fields both live routes share (demo/app.py's `_live_scope_json`
 * plus reward_kind and dr), with the invariants every live response must
 * hold: test split, the requested reward, model_top1_at_rank1, DR off. */
export function mapLiveScope(r: Raw, requested: RewardKind, read: ShapeReader) {
  const { fail, obj, arr, str, int } = read
  if (r.split !== 'test') fail('split', '"test"')
  if (r.reward_kind !== requested) fail('reward_kind', `"${requested}"`)
  const population = obj(r.population, 'population')
  const logging = obj(r.logging_policy, 'logging_policy')
  const target = obj(r.target_policy, 'target_policy')
  if (target.definition !== 'model_top1_at_rank1') fail('target_policy.definition', '"model_top1_at_rank1"')
  const dr = obj(r.dr, 'dr')
  if (dr.available !== false) fail('dr.available', 'false (live DR is not computed)')

  return {
    worldId: str(r, 'world_id', 'response'),
    worldSeed: int(r, 'world_seed', 'response'),
    split: 'test' as const,
    population: {
      splitTaskCount: int(population, 'split_task_count', 'population'),
      evaluatedTaskCount: int(population, 'evaluated_task_count', 'population'),
      emptyPoolTaskIds: arr(population.empty_pool_task_ids, 'population.empty_pool_task_ids').map((id, i) => {
        if (typeof id !== 'string') fail(`population.empty_pool_task_ids[${i}]`, 'a string')
        return id as string
      }),
    },
    loggingPolicy: {
      policyId: str(logging, 'logging_policy_id', 'logging_policy'),
      epsilon: int(logging, 'epsilon', 'logging_policy'),
      topN: int(logging, 'top_n', 'logging_policy'),
    },
    targetPolicy: {
      definition: 'model_top1_at_rank1' as const,
      modelRank: int(target, 'model_rank', 'target_policy'),
      targetRank: int(target, 'target_rank', 'target_policy'),
    },
    rewardKind: requested,
    dr: { available: false as const, reason: str(dr, 'reason', 'dr') },
  }
}
