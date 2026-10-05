import type { CarriedTask } from './StageContext'

/** Identity of a carried task across sources ("live:task_000076"). */
export function taskKey(task: CarriedTask | null): string | null {
  return task ? `${task.source}:${task.taskId}` : null
}
