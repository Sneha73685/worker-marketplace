/**
 * STATIC, README-DERIVED research record (approved Phase B decision:
 * option (b)). Every sentence below restates the project README's
 * "Recommender", "Experiments" and "Project status" sections — no figure,
 * metric or conclusion is added. Nothing here reads any runs/<milestone>/report.json file;
 * the report files are named only as where the evidence lives.
 */

export interface ResearchRecordEntry {
  id: string
  milestones: string
  title: string
  kind: 'investigation' | 'synthesis' | 'diagnostic'
  status: 'closed' | 'complete'
  summary: string
  /** What the README says the work did NOT establish or do. */
  limits: string
  artifacts: string
}

export const RESEARCH_RECORD: ResearchRecordEntry[] = [
  {
    id: 'capacity',
    milestones: 'M17–M22',
    title: 'Worker-capacity investigation',
    kind: 'investigation',
    status: 'closed',
    summary:
      'Asked whether a worker-capacity signal, and a capacity feature derived from it, meaningfully changes ranking behavior. The capacity mechanism was validated, and the capacity feature was demonstrably used in the tested regime.',
    limits:
      'The evaluation did not establish a statistically distinguishable improvement in oracle ranking. The investigation was therefore closed rather than extended.',
    artifacts: 'runs/m17_capacity_clean, m19–m22',
  },
  {
    id: 'synthesis',
    milestones: 'M23',
    title: 'Capacity investigation synthesis',
    kind: 'synthesis',
    status: 'complete',
    summary: 'Assembles the final research record from the M17–M22 artifacts.',
    limits: 'A synthesis milestone, not a new result.',
    artifacts: 'runs/m23_capacity_investigation',
  },
  {
    id: 'exposure-bias',
    milestones: 'M24',
    title: 'Exposure-bias characterization',
    kind: 'diagnostic',
    status: 'complete',
    summary:
      'A model-free description of the canonical baseline_v1 logging policy: candidate-pool geometry, exposure coverage, exact-rank propensity, propensity/exposure concentration, position-dependent funnel outcomes, and an oracle-only hidden-suitability diagnostic (ground truth used for diagnosis only, never fed to a model).',
    limits: 'Fits no model and computes no IPS/SNIPS/DR estimate. It describes the logging policy’s own behavior; it is not a causal experiment comparing policies.',
    artifacts: 'runs/m24_exposure_bias_characterization',
  },
]

/** README "Project status", restated. */
export const PROJECT_STATUS_STATEMENTS: string[] = [
  'Simulator, feature pipeline, model layer and evaluation stack (oracle, funnel, exposure, IPS/SNIPS/DR, paired bootstrap significance) are implemented and tested, with import-boundary enforcement backing the leakage guarantees.',
  'M10HistoryLGBMRanker is the selected demo recommender, reached through B0 → B1 → booking-reward models → M10_HISTORY → LightGBM and evaluated through the M17–M24 chain. This is not a claim that it is universally optimal.',
  'The worker-capacity investigation (M17–M23) and exposure-bias characterization (M24) are complete and closed.',
  'Sweeps, ablations beyond what M8–M24 already ran, and multi-seed aggregation beyond run_multi.py remain future work.',
]

export const RESEARCH_RECORD_SOURCE = 'README.md (static restatement)'
