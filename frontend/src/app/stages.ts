import type { StageInfo } from '../lib/types'

/**
 * The single source of truth for the canonical research chain —
 * World → Candidates → Ranking → Exposure → Behavior → Evaluation →
 * Inference → Experiments — plus the Brief that indexes it. Rail, stepper,
 * Brief's chain index and the router all read this list, so they can never
 * drift apart (replaces app/navigation.ts and RESEARCH_FLOW_STAGES).
 *
 * `source` states what backs the stage TODAY: 'live' = demo/app.py routes
 * (Ranking, Exposure, Behavior, Evaluation and Inference also keep an
 * explicit B0/B1 fixture tab);
 * 'fixture' = authored fixtures behind lib/api (the backend serves no
 * experiment data).
 */
export const BRIEF: StageInfo = {
  id: 'brief',
  index: '00',
  label: 'Brief',
  path: '/brief',
  question: 'How does ranking based only on observable information reshape worker exposure when customer behavior is stochastic?',
  instrument: 'The research chain as an index, with the primary recommender and the live world identity.',
  source: 'mixed',
  backendRef: 'README.md, GET /api/world',
  legacyPaths: ['/overview'],
}

export const STAGES: StageInfo[] = [
  {
    id: 'world',
    index: '01',
    label: 'World',
    path: '/world',
    question: 'What does the live synthetic marketplace actually contain?',
    instrument: 'World identity and the full observable worker population.',
    source: 'live',
    backendRef: 'GET /api/world, GET /api/workers',
    legacyPaths: [],
  },
  {
    id: 'candidates',
    index: '02',
    label: 'Candidates',
    path: '/candidates',
    question: 'Which workers are eligible for each task, using observable data only?',
    instrument: 'Distribution of W(q) sizes across tasks, then one task’s eligible pool and its feature matrix.',
    source: 'live',
    backendRef: 'simulator/candidate_filter.py via GET /api/tasks, GET /api/ranking/<task_id>',
    legacyPaths: [],
    carries: { live: 'always' },
  },
  {
    id: 'ranking',
    index: '03',
    label: 'Ranking',
    path: '/ranking',
    question: 'How does the primary recommender order a task’s pool, compared with the nearest-first baseline?',
    instrument: 'M10HistoryLGBMRanker and B0 ladders with the top-N boundary, plus a rank-shift view of the whole pool.',
    source: 'live',
    backendRef: 'models/m10_history_lgbm_ranker.py, models/b0_nearest.py via GET /api/ranking/<task_id>',
    legacyPaths: ['/ranking-lab'],
    carries: { live: 'live-view', fixture: 'fixture-view' },
  },
  {
    id: 'exposure',
    index: '04',
    label: 'Exposure',
    path: '/exposure',
    question: 'How did actual marketplace exposure diverge from what the model would have shown?',
    instrument: 'M10’s (or B0’s) would-show ranking beside the actual logged baseline_v1 exposure, the shown × exposed partition, and logged propensities.',
    source: 'live',
    backendRef: 'experiments/run_multi.py (logged baseline_v1 exposure) via GET /api/exposure/<task_id>; B0/B1 fixture tab',
    legacyPaths: ['/exposure-observatory'],
    carries: { live: 'follow', fixture: 'follow', viewParam: 'source' },
  },
  {
    id: 'behavior',
    index: '05',
    label: 'Behavior',
    path: '/behavior',
    question: 'What happened after the marketplace exposed a worker?',
    instrument: 'The observed funnel with step drop-off, and one exposed worker’s journey.',
    source: 'live',
    backendRef: 'interactions.parquet (observed outcomes) via GET /api/exposure/<task_id>; B0/B1 fixture tab',
    legacyPaths: ['/behavior-lab'],
    carries: { live: 'follow', fixture: 'follow', viewParam: 'source' },
  },
  {
    id: 'evaluation',
    index: '06',
    label: 'Evaluation',
    path: '/evaluation',
    question: 'Given behavior logged under the exposure policy, what can we estimate about a different target policy’s value?',
    instrument: 'Support for M10 and B0 first, then IPS and SNIPS on one shared estimate scale (DR is not computed live).',
    source: 'live',
    backendRef: 'evaluation/policy_evaluation.py (IPS/SNIPS, test split) via GET /api/evaluation; B0/B1 fixture tab',
    legacyPaths: ['/policy-evaluation'],
    carries: { live: 'follow', fixture: 'follow', viewParam: 'source' },
  },
  {
    id: 'inference',
    index: '07',
    label: 'Inference',
    path: '/inference',
    question: 'When two ranking policies appear to differ in estimated value, how stable is that difference?',
    instrument: 'Support behind M10 and B0, then the paired task-level bootstrap Δ = M10 − B0 with its interval (live: no histogram; fixture: bootstrap distribution).',
    source: 'live',
    backendRef: 'evaluation/significance.py (compare_ips/compare_snips, test split) via GET /api/inference; B0/B1 fixture tab',
    legacyPaths: ['/statistical-inference'],
    carries: { live: 'follow', fixture: 'follow', viewParam: 'source' },
  },
  {
    id: 'experiments',
    index: '08',
    label: 'Experiments',
    path: '/experiments',
    question: 'Do results hold across repeated runs, and can each run be reproduced exactly?',
    instrument: 'Seed-first run log beside the seed → metric trace, with a reproducibility sheet per run.',
    source: 'fixture',
    backendRef: 'experiments/run_single.py, simulator/config_loader.py',
    legacyPaths: ['/experiment-lab'],
  },
]

export const ALL_STAGES: StageInfo[] = [BRIEF, ...STAGES]

/**
 * The customer-facing Marketplace view — a presentation surface over the
 * same live ranking, deliberately NOT a stage of the research chain (no
 * index, no research question, not in ALL_STAGES), so the rail, stepper
 * and Brief chain index keep describing the chain alone.
 */
export const MARKETPLACE = { id: 'marketplace', label: 'Marketplace', path: '/marketplace' } as const

/** The signed-in customer's request history — under /marketplace for the
 * customer-facing shell, like the Marketplace itself. */
export const CUSTOMER_REQUESTS = { id: 'customer-requests', label: 'Your requests', path: '/marketplace/requests' } as const

/** The development Worker Inbox — under /marketplace so it gets the
 * customer-facing shell (no research navigation), not a research stage. */
export const WORKER_INBOX = { id: 'worker-inbox', label: 'Worker inbox', path: '/marketplace/worker-inbox' } as const

/** The signed-in worker's own profile — under /marketplace, like the inbox. */
export const WORKER_PROFILE = { id: 'worker-profile', label: 'Your profile', path: '/marketplace/worker-profile' } as const

export function stageById(id: string): StageInfo {
  const stage = ALL_STAGES.find((s) => s.id === id)
  if (!stage) throw new Error(`Unknown stage ${id}`)
  return stage
}

export function neighbours(id: string): { prev: StageInfo | null; next: StageInfo | null } {
  const i = ALL_STAGES.findIndex((s) => s.id === id)
  return { prev: i > 0 ? ALL_STAGES[i - 1] : null, next: i >= 0 && i < ALL_STAGES.length - 1 ? ALL_STAGES[i + 1] : null }
}
