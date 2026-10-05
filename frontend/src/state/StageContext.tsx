import { createContext, useCallback, useContext, useMemo, useReducer } from 'react'
import type { ReactNode } from 'react'
import { taskKey } from './taskKey'

/**
 * Carried context only — the task (and worker, where it applies) a
 * reviewer selected on one stage, plus each stage's last query string so
 * returning to a stage restores it. Never high-frequency or loaded data:
 * stages own their resources and URL params.
 */
export interface CarriedTask {
  taskId: string
  source: 'live' | 'fixture'
  /** Kept so a fixture stage can explain a mismatch and propose the nearest fixture task. */
  declaredCategory: string | null
  zoneId: string
}

export interface StageVisit {
  /** The stage's own query string at last sight, e.g. "?view=live&task=…". */
  search: string
  /** taskKey() of the carried task at that moment — lets a link tell whether the carried task changed since. */
  carriedKey: string | null
}

interface State {
  task: CarriedTask | null
  workerId: string | null
  lastSeen: Record<string, StageVisit>
}

type Action =
  | { type: 'carryTask'; task: CarriedTask | null }
  | { type: 'carryWorker'; workerId: string | null }
  | { type: 'recordVisit'; stageId: string; visit: StageVisit }


// A pure reducer: a new task clears the carried worker in the same update
// (previously a setState inside another setState's updater, which
// StrictMode runs twice).
function reducer(state: State, action: Action): State {
  switch (action.type) {
    case 'carryTask':
      if (taskKey(state.task) === taskKey(action.task)) return state
      return { ...state, task: action.task, workerId: null }
    case 'carryWorker':
      return state.workerId === action.workerId ? state : { ...state, workerId: action.workerId }
    case 'recordVisit': {
      const prev = state.lastSeen[action.stageId]
      if (prev && prev.search === action.visit.search && prev.carriedKey === action.visit.carriedKey) return state
      return { ...state, lastSeen: { ...state.lastSeen, [action.stageId]: action.visit } }
    }
  }
}

interface StageContextValue {
  task: CarriedTask | null
  workerId: string | null
  lastSeen: Record<string, StageVisit>
  carryTask: (task: CarriedTask | null) => void
  carryWorker: (workerId: string | null) => void
  recordVisit: (stageId: string, visit: StageVisit) => void
}

const Ctx = createContext<StageContextValue | null>(null)

export function StageContextProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reducer, { task: null, workerId: null, lastSeen: {} })
  const carryTask = useCallback((task: CarriedTask | null) => dispatch({ type: 'carryTask', task }), [])
  const carryWorker = useCallback((workerId: string | null) => dispatch({ type: 'carryWorker', workerId }), [])
  const recordVisit = useCallback((stageId: string, visit: StageVisit) => dispatch({ type: 'recordVisit', stageId, visit }), [])
  const value = useMemo(() => ({ ...state, carryTask, carryWorker, recordVisit }), [state, carryTask, carryWorker, recordVisit])
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

// eslint-disable-next-line react-refresh/only-export-components
export function useStageContext(): StageContextValue {
  const ctx = useContext(Ctx)
  if (!ctx) throw new Error('useStageContext must be used within StageContextProvider')
  return ctx
}
