import { useEffect, useMemo } from 'react'
import { loadFixtureRankingTaskList } from '../../lib/api'
import { nearestFixtureTask } from '../../lib/derive'
import type { RankingTaskSummary } from '../../lib/types'
import { useStageContext } from '../../state/StageContext'
import type { CarriedTask } from '../../state/StageContext'

export interface FixtureTaskState {
  tasks: RankingTaskSummary[]
  task: RankingTaskSummary | null
  /** Set when the requested/carried task is not in this stage's fixture. */
  mismatch: { carried: CarriedTask; nearest: { taskId: string; reason: string } | null } | null
}

/**
 * Task context for the B0/B1 fixture tabs of Exposure and Behavior.
 * URL first; otherwise the carried task if it is one of the six fixture
 * tasks, else the first fixture task (the live tab owns live tasks, so
 * choosing the fixture tab opens a fixture task rather than a mismatch).
 * A URL task that is not one of the six is reported as a mismatch with the
 * nearest valid fixture choice — never silently swapped.
 */
export function useFixtureTask(urlTask: string | null, setTask: (taskId: string, replace: boolean) => void): FixtureTaskState {
  const carried = useStageContext()
  const tasks = useMemo(() => loadFixtureRankingTaskList().data ?? [], [])
  const task = tasks.find((t) => t.taskId === urlTask) ?? null

  useEffect(() => {
    if (urlTask) return
    const carriedFixture = carried.task?.source === 'fixture' ? tasks.find((t) => t.taskId === carried.task!.taskId) : undefined
    const next = carriedFixture ?? tasks[0]
    if (next) setTask(next.taskId, true)
  }, [urlTask, carried.task, tasks, setTask])

  useEffect(() => {
    if (task) carried.carryTask({ taskId: task.taskId, source: 'fixture', declaredCategory: task.declaredCategory, zoneId: task.zoneId })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [task?.taskId])

  let mismatch: FixtureTaskState['mismatch'] = null
  if (urlTask && !task) {
    const known: CarriedTask =
      carried.task?.taskId === urlTask ? carried.task : { taskId: urlTask, source: 'live', declaredCategory: null, zoneId: '' }
    const nearest = nearestFixtureTask(tasks, known)
    mismatch = { carried: known, nearest: nearest ? { taskId: nearest.task.taskId, reason: nearest.reason } : null }
  }
  return { tasks, task, mismatch }
}
