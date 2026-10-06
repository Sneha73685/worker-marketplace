import type { StageInfo } from '../lib/types'
import { taskKey } from './taskKey'
import type { CarriedTask, StageVisit } from './StageContext'

function accepts(stage: StageInfo, task: CarriedTask, params: URLSearchParams): boolean {
  const rule = stage.carries?.[task.source]
  if (!rule || rule === 'follow') return false
  if (rule === 'always') return true
  const view = params.get(stage.carries?.viewParam ?? 'view')
  return rule === 'live-view' ? view === null || view === 'live' : view === 'fixture'
}

/**
 * 'follow': the carried task decides the stage's live/fixture param. Same
 * source as remembered → keep every remembered param, replace `task`, clear
 * `worker`. Different source → only `{viewParam}` and `task` (the other
 * tab's remembered params — view, model, worker — belong to that tab, as a
 * tab click also clears them).
 */
function follow(stage: StageInfo, carried: CarriedTask, params: URLSearchParams): URLSearchParams {
  const viewParam = stage.carries?.viewParam ?? 'view'
  const remembered = params.get(viewParam) === 'fixture' ? 'fixture' : 'live'
  if (remembered !== carried.source) return new URLSearchParams({ [viewParam]: carried.source, task: carried.taskId })
  if (params.get('task') !== carried.taskId) {
    params.set('task', carried.taskId)
    params.delete('worker')
  }
  return params
}

/**
 * Where a navigation link to `stage` should go: the stage's own last query
 * string, so returning restores its display / estimator / order / filters.
 * If the carried task changed since the stage was last seen AND the stage
 * accepts that task's source (in its remembered view), only `task` is
 * replaced and `worker` is cleared; every other param is kept. A 'follow'
 * stage instead switches to the carried task's source (see `follow`). A
 * stage never seen gets its bare path — it then applies its own defaults
 * (which already read the carried context).
 */
export function stageHref(stage: StageInfo, visit: StageVisit | undefined, carried: CarriedTask | null): string {
  if (!visit) return stage.path
  let params = new URLSearchParams(visit.search)
  if (carried && taskKey(carried) !== visit.carriedKey) {
    if (stage.carries?.[carried.source] === 'follow') params = follow(stage, carried, params)
    else if (accepts(stage, carried, params) && params.get('task') !== carried.taskId) {
      params.set('task', carried.taskId)
      params.delete('worker')
    }
  }
  const qs = params.toString()
  return qs ? `${stage.path}?${qs}` : stage.path
}
