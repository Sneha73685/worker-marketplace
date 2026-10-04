import { useEffect, useRef, useState } from 'react'
import type { Category, RankingTaskSummary, Zone } from '../../lib/types'
import styles from './TaskSelector.module.css'

interface TaskSelectorProps {
  tasks: RankingTaskSummary[]
  selectedTaskId: string
  onSelectTask: (taskId: string) => void
  categories: Category[]
  zones: Zone[]
}

function summarize(task: RankingTaskSummary, categories: Category[], zones: Zone[]): string {
  const category = task.declaredCategory ? categories.find((c) => c.categoryId === task.declaredCategory)?.label : null
  const zone = zones.find((z) => z.zoneId === task.zoneId)?.name ?? task.zoneId
  return `${category ?? 'no declared category'} · ${zone} · ${task.urgency}`
}

/**
 * A compact disclosure, not a native <select> and not a search box —
 * six tasks is few enough that a filterable listbox would be solving a
 * problem this screen doesn't have yet. Opens a short list of full task
 * summaries; the trigger itself always shows the current selection.
 */
export function TaskSelector({ tasks, selectedTaskId, onSelectTask, categories, zones }: TaskSelectorProps) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)
  const selected = tasks.find((t) => t.taskId === selectedTaskId) ?? tasks[0]

  useEffect(() => {
    if (!open) return
    function onPointerDown(event: PointerEvent) {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) setOpen(false)
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  return (
    <div className={styles.wrap} ref={rootRef}>
      <button
        type="button"
        className={styles.trigger}
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => setOpen((o) => !o)}
      >
        <span className={styles.triggerLabel}>Task</span>
        <span className={`${styles.triggerId} mono`}>{selected.taskId}</span>
        <span className={styles.triggerMeta}>{summarize(selected, categories, zones)}</span>
        <svg className={styles.chevron} data-open={open} viewBox="0 0 10 6" width="10" height="6" aria-hidden="true">
          <path d="M1 1l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.4" />
        </svg>
      </button>

      {open ? (
        <ul role="listbox" aria-label="Select task to investigate" className={styles.list}>
          {tasks.map((task) => {
            const isSelected = task.taskId === selectedTaskId
            return (
              <li key={task.taskId} role="option" aria-selected={isSelected}>
                <button
                  type="button"
                  className={styles.option}
                  data-selected={isSelected}
                  onClick={() => {
                    onSelectTask(task.taskId)
                    setOpen(false)
                  }}
                >
                  <span className={`${styles.optionId} mono`}>{task.taskId}</span>
                  <span className={styles.optionMeta}>{summarize(task, categories, zones)}</span>
                  <span className={`${styles.optionCount} mono tabular-nums`}>{task.candidateCount} candidates</span>
                </button>
              </li>
            )
          })}
        </ul>
      ) : null}
    </div>
  )
}
