import { useEffect } from 'react'
import { loadLiveTasks } from '../../lib/api'
import { useResource } from '../../lib/hooks/useResource'
import type { ResourceState } from '../../lib/hooks/useResource'
import type { LiveTask } from '../../lib/types'
import { useStageContext } from '../../state/StageContext'

/**
 * Task context for a live tab downstream of Ranking (Exposure, Behavior):
 * URL first; otherwise the carried LIVE task (with its carried worker), so
 * the reviewer stays on the same task and worker; otherwise the first task
 * with a non-empty pool. The selected task is carried forward as live.
 * Never substitutes a fixture task.
 */
export function useLiveTask(
  urlTask: string | null,
  setTask: (next: { task: string; worker: string | null }) => void,
): { tasks: ResourceState<LiveTask[]>; task: LiveTask | null } {
  const carried = useStageContext()
  const tasks = useResource(loadLiveTasks, [])
  const task = tasks.data?.find((t) => t.taskId === urlTask) ?? null

  useEffect(() => {
    if (urlTask || !tasks.data) return
    if (carried.task?.source === 'live' && tasks.data.some((t) => t.taskId === carried.task!.taskId)) {
      setTask({ task: carried.task.taskId, worker: carried.workerId })
      return
    }
    const first = tasks.data.find((t) => t.candidatePoolSize > 0)
    if (first) setTask({ task: first.taskId, worker: null })
  }, [urlTask, tasks.data, carried.task, carried.workerId, setTask])

  useEffect(() => {
    if (task) carried.carryTask({ taskId: task.taskId, source: 'live', declaredCategory: task.declaredCategory, zoneId: task.zoneId })
    // carried.carryTask is stable
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [task?.taskId])

  return { tasks, task }
}
