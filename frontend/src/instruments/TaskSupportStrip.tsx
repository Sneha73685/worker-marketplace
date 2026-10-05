import { SUPPORT_LABEL } from './helpers'
import type { SupportState } from './helpers'
import styles from './TaskSupportStrip.module.css'

function Glyph({ state, size }: { state: SupportState; size: number }) {
  return (
    <svg viewBox="0 0 10 10" width={size} height={size} aria-hidden="true" className={styles.glyph} data-state={state}>
      {state === 'supported' ? <rect x="0.75" y="0.75" width="8.5" height="8.5" /> : null}
      {state === 'reward_undefined' ? <rect x="0.75" y="0.75" width="8.5" height="8.5" fill="none" strokeWidth="0.8" strokeDasharray="1.6 1.1" /> : null}
      {state === 'unsupported' ? (
        <>
          <rect x="0.75" y="0.75" width="8.5" height="8.5" fill="none" strokeWidth="0.8" />
          <line x1="0.75" y1="9.25" x2="9.25" y2="0.75" strokeWidth="0.8" />
        </>
      ) : null}
      {state === 'no_target' ? <rect x="0.75" y="0.75" width="8.5" height="8.5" fill="none" strokeWidth="0.6" /> : null}
    </svg>
  )
}

const ORDER: SupportState[] = ['supported', 'reward_undefined', 'unsupported', 'no_target']

/**
 * "How much evidence do we actually have?" — one cell per task, shaped by
 * its support state, BEFORE any estimate is read. Shape carries the state
 * (solid / dashed / slashed / hollow); counts are printed.
 */
export function TaskSupportStrip({ states, selectedTaskId, onSelect }: { states: { taskId: string; state: SupportState }[]; selectedTaskId: string | null; onSelect: (taskId: string) => void }) {
  const sorted = [...states].sort((a, b) => ORDER.indexOf(a.state) - ORDER.indexOf(b.state))
  return (
    <div className={styles.wrap}>
      <ul className={styles.cells} aria-label="Support state per task">
        {sorted.map((s) => (
          <li key={s.taskId}>
            <button
              type="button"
              className={styles.cell}
              data-state={s.state}
              aria-pressed={s.taskId === selectedTaskId}
              onClick={() => onSelect(s.taskId)}
              title={`${s.taskId}: ${SUPPORT_LABEL[s.state]}`}
            >
              <Glyph state={s.state} size={24} />
              <span className="visually-hidden">
                {s.taskId}: {SUPPORT_LABEL[s.state]}
              </span>
            </button>
          </li>
        ))}
      </ul>
      <ul className={styles.legend}>
        {ORDER.map((state) => (
          <li key={state}>
            <Glyph state={state} size={12} />
            {SUPPORT_LABEL[state]} <span className={styles.count}>{states.filter((s) => s.state === state).length}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
