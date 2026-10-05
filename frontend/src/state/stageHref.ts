import type { StageInfo } from '../lib/types'
import { taskKey } from './taskKey'
import type { CarriedTask, StageVisit } from './StageContext'

function accepts(stage: StageInfo, task: CarriedTask, params: URLSearchParams): boolean {
  const rule = stage.carries?.[task.source]
  if (!rule) return false
  if (rule === 'always') return true
  const view = params.get('view')
  return rule === 'live-view' ? view === null || view === 'live' : view === 'fixture'
}

/**
 * Where a navigation link to `stage` should go: the stage's own last query
 * string, so returning restores its display / estimator / order / filters.
 * If the carried task changed since the stage was last seen AND the stage
 * accepts that task's source (in its remembered view), only `task` is
 * replaced and `worker` is cleared; every other param is kept. A stage
 * never seen gets its bare path — it then applies its own defaults (which
 * already read the carried context).
 */
export function stageHref(stage: StageInfo, visit: StageVisit | undefined, carried: CarriedTask | null): string {
  if (!visit) return stage.path
  const params = new URLSearchParams(visit.search)
  if (carried && taskKey(carried) !== visit.carriedKey && accepts(stage, carried, params) && params.get('task') !== carried.taskId) {
    params.set('task', carried.taskId)
    params.delete('worker')
  }
  const qs = params.toString()
  return qs ? `${stage.path}?${qs}` : stage.path
}
