/**
 * Domain types for the research console.
 *
 * These mirror the OBSERVABLE tables defined in canonical-architecture.md
 * §5 (Worker, Customer, Task, Interaction, taxonomy, zones). They exclude
 * every hidden-state field (true_specialization_vector, true_competence,
 * true_reliability, S, etc.) on purpose — the frontend has no access to
 * data/ground_truth/ and must never present a value as if it were an
 * observable model input when it isn't. This file is not a new schema;
 * it's a typed, UI-facing subset of the schema that already exists.
 */

export type CategoryId =
  | 'plumbing'
  | 'electrical'
  | 'carpentry'
  | 'appliance_repair'
  | 'cleaning'
  | 'painting'

export type DensityTier = 'high' | 'medium' | 'low'

export interface Zone {
  zoneId: string
  name: string
  densityTier: DensityTier
}

export interface Category {
  categoryId: CategoryId
  label: string
}

export interface Worker {
  workerId: string
  zoneId: string
  declaredCategory: CategoryId
  declaredSubskillTags: string[]
  yearsExperience: number
  declaredPrice: number
  verificationFlag: boolean
  joinedAt: string
}

export interface Customer {
  customerId: string
  zoneId: string
  joinedAt: string
}

export type Urgency = 'low' | 'standard' | 'urgent'

export interface Task {
  taskId: string
  customerId: string
  zoneId: string
  declaredCategory: CategoryId | null
  urgency: Urgency
  budget: number | null
  postedAt: string
  /** Size of the candidate pool W(q) computed for this task at generation time. */
  candidatePoolSize: number
}

export type FunnelDepth = 0 | 1 | 2 | 3 | 4

export type BookingOutcome = 'completed' | 'not_completed' | null

/**
 * Lifecycle of a repository artifact (model, script, pipeline stage), as
 * the README describes it:
 *   implemented — real code, exercised by the project's tests/runs
 *   superseded  — a deferred stub kept as a placeholder for a research-ladder
 *                 step the project's actual progression replaced
 *   stub        — a deferred stub for work the README lists as future work
 */
export type Lifecycle = 'implemented' | 'superseded' | 'stub'

export interface ModelInfo {
  modelId: string
  name: string
  shortLabel: string
  /** Omitted where the repository doesn't fix one number (a model family). */
  featureCount?: number
  featureSummary: string
  lifecycle: Lifecycle
  /** 'primary' = the selected demo recommender; 'baseline' = scored alongside it. */
  role?: 'primary' | 'baseline'
  sourceRef: string
}

/** Which data path backs a stage or a panel. */
export type StageSource = 'live' | 'fixture' | 'mixed'

/**
 * One stage of the canonical research chain
 * (World → Candidates → Ranking → Exposure → Behavior → Evaluation →
 * Inference → Experiments), plus the Brief that indexes it.
 */
export interface StageInfo {
  id: string
  index: string
  label: string
  path: string
  /** The one research question this stage answers. */
  question: string
  /** One line: the stage's primary instrument. */
  instrument: string
  source: StageSource
  /** Real backend module(s) behind the stage — grounding, not marketing. */
  backendRef: string
  /** Pre-redesign URLs that must keep working. */
  legacyPaths: string[]
  /**
   * Which carried tasks may override this stage's remembered `task` param
   * when the reviewer returns to it. 'always' = any time; 'live-view' /
   * 'fixture-view' = only while the stage's remembered live/fixture param
   * matches (Ranking: a fixture task never pushes Ranking into fixture
   * mode). 'follow' = the carried task decides the live/fixture param
   * (Exposure, Behavior: a live task carried along the live chain reopens
   * the Live tab even if Fixture was remembered, and vice versa).
   * `viewParam` names that param (default `view`; Exposure and Behavior use
   * `source`, since their `view` is Per task / Pooled).
   * Omitted = the stage does not take the carried task.
   */
  carries?: { live?: 'always' | 'live-view' | 'follow'; fixture?: 'always' | 'fixture-view' | 'follow'; viewParam?: string }
}

/**
 * The observable feature vector a ranking model actually sees, shaped
 * exactly like canonical-architecture.md §15's feature contracts table —
 * already transformed the way features/point_in_time.py would emit it
 * (yearsExperience is log1p'd, not raw years). B0 reads only
 * distanceRatio; B1 reads all seven. Never extended with hidden state:
 * true_competence, true_reliability, S and friends live only in
 * data/ground_truth/, which the frontend has no access to.
 *
 * `categoryMatch` is `null`, not a number, when the task's declared
 * category is missing — the same genuine NaN §15 describes, folded to 0
 * only inside B1's own scoring (models/b1_weighted.py), never upstream.
 */
export interface ObservableFeatures {
  distanceRatio: number
  categoryMatch: number | null
  lexicalOverlap: number
  yearsExperience: number
  priceFit: number
  verificationFlag: 0 | 1
  smoothedReputation: number
  /** M10_HISTORY's two additions over B1's 7 (models/m10_history_lgbm_ranker.py)
   * — present only on a LIVE candidate (`RankingCandidate.primary` is
   * non-null); undefined for the six B0/B1 fixture tasks, which never had
   * these features computed at all. Never fabricated for a fixture task. */
  completionRate?: number
  contactBookingConversion?: number
}

export type RankingModelId = 'b0' | 'b1'

/** A model whose ranking an Exposure/Behavior view is read through: the
 * fixture's B0/B1, or the live demo world's primary M10 (whose B0 is the
 * live baseline). Exposure itself never depends on this choice. */
export type ExposureModelId = RankingModelId | 'm10'

/** One model's output for one candidate: its score and the rank that score produced. */
export interface ModelRankResult {
  score: number
  rank: number
}

export interface RankingCandidate {
  workerId: string
  zoneId: string
  declaredCategory: CategoryId | null
  features: ObservableFeatures
  b0: ModelRankResult
  /** The B1 linear-weighted baseline (models/b1_weighted.py). Only ever
   * populated for the six authored fixture tasks — `null` for a live task,
   * which was never scored by B1 at all (never a fabricated value). */
  b1: ModelRankResult | null
  /** The project's primary demo recommender (models/m10_history_lgbm_ranker.py,
   * completion-audit Phase 4) for a LIVE task, fetched from
   * `GET /api/ranking/{task_id}`. `null` for the six fixture tasks, which
   * were authored before this model existed and are never silently
   * relabeled as its output. */
  primary: ModelRankResult | null
  primaryModelId: 'm10_history_lgbm' | null
  /** Live only: demo/app.py's `shown` — inside M10's top-N shown ranking
   * (evaluation.harness.rank_candidates). `null` for fixture candidates. */
  shown: boolean | null
  /** Live only: the worker's observable row as returned with the ranking. */
  worker: LiveWorker | null
}

/** A task plus its full candidate pool, each candidate already scored and
 * ranked by both models — the shape a real ranking endpoint would return. */
export interface RankingTask {
  taskId: string
  zoneId: string
  declaredCategory: CategoryId | null
  urgency: Urgency
  budget: number | null
  candidates: RankingCandidate[]
  /** 'fixture' for the six authored fixtures; 'live' for a task fetched
   * from the real demo backend (demo/app.py). */
  source: 'fixture' | 'live'
  /** Live only: the exposure top-N the backend ranked with (`top_n`). */
  topN: number | null
  /** Live only: the observable task row (free text, customer, posted_at). */
  liveTask: LiveTask | null
  worldId: string | null
  featureSet: string | null
}

/** Lightweight listing for the task selector — no candidates, no scores. */
export interface RankingTaskSummary {
  taskId: string
  zoneId: string
  declaredCategory: CategoryId | null
  urgency: Urgency
  budget: number | null
  candidateCount: number
  source: 'fixture' | 'live'
}

/**
 * One (task, worker) pair's cross-stage exposure view — camelCase mirror
 * of evaluation/harness.py's `CandidateEvaluationRow`, field for field.
 * `exposureRank`/`propensity` are `null` exactly when `exposed` is
 * `false` — never fabricated, never defaulted to a sentinel number, same
 * discipline that dataclass's own docstring states. `modelShown` is a
 * direct, honest derivation (`modelRank <= topN`), not a stored fact.
 */
export interface ExposureCandidate {
  workerId: string
  modelScore: number
  modelRank: number
  modelShown: boolean
  exposed: boolean
  exposureRank: number | null
  propensity: number | null
}

/** Which logging/exposure policy generated this task's exposure records —
 * never called "target policy" (that term is reserved for Policy
 * Evaluation's counterfactual sense, a different concept entirely). */
export interface ExposurePolicyConfig {
  policyId: string
  epsilon: number
  topN: number
}

/** One task's full candidate pool under one selected ranking model,
 * joined against that task's actual logged exposure — the shape a real
 * exposure-evaluation endpoint would return (evaluation/harness.py's
 * `TaskEvaluationRecord`, plus the policy config every row was produced
 * under). `candidates` is ordered by `modelRank` ascending. */
export interface ExposureTask {
  taskId: string
  zoneId: string
  declaredCategory: CategoryId | null
  urgency: Urgency
  budget: number | null
  modelId: ExposureModelId
  policy: ExposurePolicyConfig
  candidates: ExposureCandidate[]
}

/** The four-way partition every exposure diagnostic in this project is
 * built from (evaluation/exposure_metrics.py). Methodological categories,
 * not value judgments — deliberately not named "good/bad/success/error". */
export type ExposureState =
  | 'model_shown_and_exposed'
  | 'model_shown_not_exposed'
  | 'exposed_outside_model_shown'
  | 'neither'

/** camelCase mirror of evaluation/exposure_metrics.py's `ExposureCounts` —
 * same nine fields, same names, pooled or per-task. */
export interface ExposureCounts {
  candidateCount: number
  modelShownCount: number
  exposedCount: number
  unexposedCount: number
  notModelShownCount: number
  modelShownAndExposedCount: number
  modelShownButUnexposedCount: number
  exposedButNotModelShownCount: number
  /** Sum of |modelRank − exposureRank| over exposed candidates only —
   * evaluation/exposure_metrics.py's own convention (absolute, exposed-only). */
  rankDisplacementSum: number
}

/** camelCase mirror of `ExposureRates` — every rate derived from `ExposureCounts`. */
export interface ExposureRates {
  exposureRate: number
  modelShownExposureRate: number
  nonModelShownExposureRate: number
  exposedModelShownFraction: number
  meanRankDisplacement: number
}

/** camelCase mirror of `PropensityQuantiles` — p50 is the median (no separate field). */
export interface PropensityQuantiles {
  p01: number
  p05: number
  p25: number
  p50: number
  p75: number
  p95: number
  p99: number
}

/** Pooled exposure diagnostics across every fixture task under one model —
 * the "POOLED" view's data, distinct from any single task's own counts. */
export interface PooledExposureMetrics {
  taskCount: number
  counts: ExposureCounts
  rates: ExposureRates
  propensityQuantiles: PropensityQuantiles
  meanCandidatesPerTask: number
}

/**
 * One exposed candidate's actual observed interaction record — the same
 * `funnel_depth`/`booking_outcome`/`rating` fields canonical-architecture.md
 * §5 defines for `interactions.parquet`, read verbatim. `funnelDepth` is
 * monotonic (evaluation/funnel_metrics.py: "a candidate reaching depth d
 * is counted at every stage <= d") — 0=impression, 1=viewed, 2=contacted,
 * 3=booked, 4=completed. There is deliberately no separate "examined"
 * depth: examination is a real cascade step inside
 * simulator/behavior_model.py, but it is never separately recorded in the
 * observable schema, so this type does not invent one. `rating` is
 * non-null only when `bookingOutcome === 'completed'`, and even then can
 * legitimately be null (a completed booking with no logged rating —
 * `completedCount` and `completedRatingCount` are tracked as distinct
 * counts for exactly this reason). */
export interface ObservedInteraction {
  funnelDepth: FunnelDepth
  bookingOutcome: BookingOutcome
  rating: number | null
}

/**
 * One exposed candidate's cross-stage behavior view: model/exposure
 * context (unchanged from ExposureCandidate — every field here is
 * model-independent except modelRank/modelShown) plus its observed
 * interaction. `interaction` is `null` exactly when the candidate was
 * exposed but has no logged interaction row at all — a distinct, valid
 * state from `funnelDepth: 0` (an impression WAS logged, it just never
 * progressed), per evaluation/harness.py's `CandidateEvaluationRow`
 * docstring ("exposed but no observed interaction row was supplied ...
 * a distinct, valid state from unexposed, not an error").
 */
export interface BehaviorCandidate {
  workerId: string
  modelRank: number
  modelShown: boolean
  exposureRank: number
  propensity: number
  interaction: ObservedInteraction | null
}

export interface BehaviorTask {
  taskId: string
  zoneId: string
  declaredCategory: CategoryId | null
  urgency: Urgency
  budget: number | null
  modelId: ExposureModelId
  policy: ExposurePolicyConfig
  /** The exposed population only — Behavior Lab's population is
   * downstream of Exposure Observatory's, never a second exposure. */
  candidates: BehaviorCandidate[]
}

/** camelCase mirror of evaluation/funnel_metrics.py's `FunnelCounts`,
 * scoped to the exposed population (Behavior Lab never re-litigates
 * candidate_count/model_shown_count — that's Exposure Observatory's). */
export interface FunnelCounts {
  exposedCount: number
  viewedCount: number
  contactedCount: number
  bookedCount: number
  completedCount: number
  completedRatingCount: number
  ratingSum: number
}

/** camelCase mirror of `FunnelRates` — exact backend rate definitions,
 * never an invented alternative (e.g. view rate is over EXPOSED, not
 * over the full candidate pool). */
export interface FunnelRates {
  viewRateOverExposed: number
  contactRateAmongViewed: number
  contactRateOverExposed: number
  bookingRateAmongContacted: number
  bookingRateOverExposed: number
  completionRateAmongBooked: number
  completionRateOverExposed: number
  meanRating: number
}

/** 1–5 → count of completed interactions rated at that value. */
export type RatingDistribution = Record<1 | 2 | 3 | 4 | 5, number>

export interface PooledBehaviorMetrics {
  taskCount: number
  counts: FunnelCounts
  rates: FunnelRates
  ratingDistribution: RatingDistribution
}

/**
 * evaluation/ips.py's `RewardKind`. Only BOOKING and COMPLETION are
 * always defined for a present interaction; RATING is defined only for a
 * rated, completed booking (see `extractReward`, lib/api/policyEvaluation.ts).
 * DR (models/reward_booking.py) is fit for BOOKING only — the UI must
 * mark DR unavailable for the other two, never fabricate an estimate.
 */
export type RewardKind = 'booking' | 'completion' | 'rating'

/** A single-candidate, single-rank action: "the target policy wants this
 * worker shown at this logging rank." Derived ONLY from modelRank — never
 * from exposure rank, observed interaction, or hidden state
 * (evaluation/ips.py's `model_rank_at_target_rank`). */
export interface TargetAction {
  workerId: string
  targetRank: number
}

/** camelCase mirror of `TaskIPSEstimate` — one task's contribution to
 * IPS/SNIPS. `supported` means the logging policy's OBSERVED action
 * matched the target action exactly (exposed AND exposureRank ===
 * targetRank) — not merely "was exposed somewhere." `reward`/`propensity`/
 * `weight`/`weightedReward` are all `null` unless `supported` AND the
 * reward is defined; `includedInDenominator` is true for that case or a
 * genuine 0-contribution (supported, but the target action itself wasn't
 * the one exposed — see `supported`). */
export interface TaskIPSEstimate {
  taskId: string
  policyId: string | null
  targetAction: TargetAction | null
  supported: boolean
  reward: number | null
  propensity: number | null
  weight: number | null
  weightedReward: number | null
  includedInDenominator: boolean
}

/** camelCase mirror of `IPSEstimate` — ordinary, population-normalized
 * inverse propensity scoring. `estimate = numerator / denominator`, NaN
 * when `denominator === 0`. `denominator = evaluatedCount -
 * rewardUndefinedCount` — an unsupported task counts toward it (0
 * contribution) but a reward-undefined SUPPORTED task is excluded
 * entirely, never coerced to 0. */
export interface IPSEstimate {
  rewardKind: RewardKind
  estimate: number
  numerator: number
  denominator: number
  evaluatedCount: number
  supportedCount: number
  unsupportedCount: number
  rewardUndefinedCount: number
  totalWeight: number
  maximumWeight: number
  effectiveSampleSize: number
  taskEstimates: TaskIPSEstimate[]
}

/** camelCase mirror of `SNIPSEstimate` — self-normalized IPS. Deliberately
 * has no `denominator` field: `totalWeight` (Σ I/π over supported,
 * reward-defined tasks) IS the SNIPS denominator, kept under its own name
 * so it is never confused with `IPSEstimate.denominator` (a plain count)
 * even though both are built from the identical `taskEstimates`. */
export interface SNIPSEstimate {
  rewardKind: RewardKind
  estimate: number
  numerator: number
  totalWeight: number
  evaluatedCount: number
  supportedCount: number
  unsupportedCount: number
  rewardUndefinedCount: number
  maximumWeight: number
  effectiveSampleSize: number
  taskEstimates: TaskIPSEstimate[]
}

/** camelCase mirror of `TaskDREstimate`. `modelReward` (r̂) is ALWAYS
 * populated whenever `targetAction` is not null — DR computes it for
 * every evaluated task, supported or not, which is exactly what makes
 * its unsupported-task fallback meaningful (IPS/SNIPS structurally
 * cannot do this — they only ever look at a supported task's own logged
 * data). `contribution` is `modelReward` alone (unsupported, or
 * supported-but-reward-undefined) or `modelReward + correction`
 * (supported, reward observed). */
export interface TaskDREstimate {
  taskId: string
  policyId: string | null
  targetAction: TargetAction | null
  modelReward: number | null
  supported: boolean
  propensity: number | null
  observedReward: number | null
  rewardUndefined: boolean
  correction: number | null
  contribution: number | null
}

/** camelCase mirror of `DREstimate` — task-level doubly robust. Unlike
 * IPS, `denominator = evaluatedCount` always (every task with an
 * identifiable target action counts, since r̂ is always available as a
 * fallback contribution regardless of reward observability). BOOKING
 * only — this repo's reward model (models/reward_booking.py) is fit for
 * booking, nothing else; the UI marks DR unavailable for other rewards. */
export interface DREstimate {
  estimate: number
  numerator: number
  denominator: number
  evaluatedCount: number
  supportedCount: number
  unsupportedCount: number
  rewardUndefinedCount: number
  rewardModelPredictionMean: number
  maximumWeight: number
  effectiveSampleSize: number
  taskEstimates: TaskDREstimate[]
}

/** camelCase mirror of `PolicyEvaluationResult`'s identity fields — the
 * complete comparative result under one (target policy, reward kind)
 * pair. `dr` is `null` exactly when the reward kind isn't BOOKING (no
 * reward model is fit for it), never a fabricated estimate. */
export interface PolicyEvaluationResult {
  targetPolicyName: string
  rewardKind: RewardKind
  loggingPolicyIds: string[]
  taskCount: number
  ips: IPSEstimate
  snips: SNIPSEstimate
  dr: DREstimate | null
}

/** Which estimator a paired policy comparison is over — mirrors
 * `evaluation.significance`'s three entry points (`compare_ips`,
 * `compare_snips`, `compare_dr`); never a fourth invented lane. */
export type ComparisonEstimator = 'ips' | 'snips' | 'dr'

/** camelCase mirror of `evaluation.significance.SignificanceEstimate` —
 * uncertainty quantification for ONE paired, task-level comparison.
 * `estimate`/`standardError`/`confidenceIntervalLow`/`confidenceIntervalHigh`
 * are `NaN` exactly when the estimand cannot be computed (SNIPS with a
 * zero weight sum on every replicate) — never a misleading `0`. `nTasks`
 * is the ALIGNED, non-excluded paired-observation count — may be smaller
 * than either policy's own raw `evaluatedCount`. `nanReplicateCount` is
 * always `0` for IPS/DR (mean-based); only SNIPS's per-replicate ratio
 * can individually be undefined. No p-value field exists here on
 * purpose — `evaluation/significance.py` deliberately computes none. */
export interface SignificanceEstimate {
  metricName: string
  estimate: number
  standardError: number
  confidenceLevel: number
  confidenceIntervalLow: number
  confidenceIntervalHigh: number
  nTasks: number
  method: string
  nBootstrap: number
  seed: number
  excludedTaskCount: number
  nanReplicateCount: number
}

/** camelCase mirror of `evaluation.significance.PolicyComparisonResult` —
 * one comparison between two ALREADY-COMPUTED policy evaluations, never a
 * second `PolicyEvaluationResult`. `policyAName`/`policyBName` name the
 * TARGET policies being compared (never the logging policy).
 * `replicates` is the full bootstrap replicate distribution the backend
 * algorithm actually produced for this comparison — `null` entries are
 * SNIPS's individually-undefined (NaN) replicates, matching
 * `significance.nanReplicateCount`; never coerced to `0` and never
 * dropped silently. Not part of the real Python dataclass (which has no
 * reason to carry the full array) — added here specifically so the
 * bootstrap distribution visual can render faithful, non-fabricated
 * replicate geometry instead of a smoothed/invented shape. */
export interface PolicyComparisonResult {
  policyAName: string
  policyBName: string
  metric: ComparisonEstimator
  estimate: number
  significance: SignificanceEstimate
  replicates: (number | null)[]
}

/** One task's paired IPS/DR contribution comparison — the row shape
 * `TaskComparisonTable` renders for those two estimators.
 * `aContribution`/`bContribution`/`difference` are `null` exactly when
 * `included` is `false` (one side's contribution was undefined) — never
 * a fabricated `0`, and never visually indistinguishable from a genuine
 * zero-contribution task. */
export interface TaskComparisonRow {
  taskId: string
  aContribution: number | null
  bContribution: number | null
  difference: number | null
  included: boolean
  aSupported: boolean
  bSupported: boolean
  aRewardUndefined: boolean
  bRewardUndefined: boolean
}

/** SNIPS's task-level row shape — a `(numerator, weight)` pair per policy
 * per task (never a scalar per-task "ratio"; module docstring section 4
 * of `evaluation/significance.py` is explicit that per-task SNIPS ratios
 * are not a valid intermediate quantity). */
export interface SnipsTaskComparisonRow {
  taskId: string
  aNumerator: number | null
  aWeight: number | null
  bNumerator: number | null
  bWeight: number | null
  included: boolean
  aSupported: boolean
  bSupported: boolean
}

/** camelCase mirror of `simulator.config_loader`'s experiment-config
 * vocabulary — `ALLOWED_SPLIT_STRATEGIES`. Never a third invented value. */
export type SplitStrategy = 'temporal' | 'random_debug'

/** One of the seven canonical OFAT sensitivity parameters
 * (`simulator.config_loader.SENSITIVITY_PARAMETERS`) at the level a world
 * config actually declares for it — `level`/`allowedLevels` mirror that
 * config's own required `{level, allowed_levels}` shape verbatim. */
export interface SensitivityParameterSetting {
  parameter: string
  level: string
  allowedLevels: string[]
}

/** camelCase mirror of the ONE world config an experiment config
 * references (`simulator.config_loader.validate_world_config` — every
 * field here is a field that function actually requires). `worldSeed` is
 * this config FILE's own baked-in default — never what varies run to run;
 * see `ExperimentConfiguration.seeds` for the dimension that actually
 * does (mirrors `tests/test_run_single.py`'s own
 * `test_resolve_experiment_config_feeds_directly_into_run_single`, where
 * `resolved["seeds"][k]`, not `resolved["world_config"]["world_seed"]`,
 * is what gets passed to `run_single` as `world_seed=`). */
export interface ExperimentWorldConfig {
  worldConfigName: string
  worldSeed: number
  nWorkers: number
  nCustomers: number
  nTasks: number
  windowDays: number
  detourFactor: number
  exposureTopN: number
  baselinePolicyEpsilon: number
  sensitivityParameters: SensitivityParameterSetting[]
}

/** camelCase mirror of one entry in an experiment config's `model_configs`
 * list, already resolved (`simulator.config_loader.
 * validate_model_config`). `modelType` is restricted to `RankingModelId`
 * ('b0' | 'b1') because those are the only two `experiments.run_single.
 * build_ranker` (`_SUPPORTED_MODEL_TYPES`) actually knows how to
 * construct this milestone — `config_loader.ALLOWED_MODEL_TYPES` itself
 * is broader (m2_a/m2_b/m3/m4), but listing an unorchestratable model
 * type here would be a UI control for a capability that doesn't exist
 * yet. */
export interface ExperimentModelConfigRef {
  modelConfigName: string
  modelType: RankingModelId
  modelSeed: number
  featureSet: string
}

/** camelCase mirror of `simulator.config_loader.resolve_experiment_config`'s
 * actual return shape — `experiment_config_name`, `world_config_name`,
 * `world_config`, `model_configs`, `seeds` (sorted), `split_strategy`.
 * `seeds` are WORLD seeds an experiment repeats its full model comparison
 * over — "one world config × several model configs × the seed list"
 * (canonical-architecture.md's own phrasing for what `experiments.
 * config_expand` will do once implemented; `resolve_experiment_config`
 * itself is real and callable today, `config_expand`/`run_sweep`/
 * `run_ablation` are not — see lib/mock-data/experimentLab.ts). */
export interface ExperimentConfiguration {
  experimentConfigName: string
  worldConfig: ExperimentWorldConfig
  modelConfigs: ExperimentModelConfigRef[]
  seeds: number[]
  splitStrategy: SplitStrategy
}

/** `'completed'` is the only value this milestone models — the
 * orchestration layer that would give "failed" a real meaning (a
 * persisted run harness with retry/error semantics) does not exist yet;
 * inventing a failure state here would be exactly the kind of richness
 * the backend doesn't actually support. */
export type ExperimentRunStatus = 'completed'

/** One `experiments.run_single.run_single(world_seed=..., model_config=...)`
 * invocation — the one experiment-orchestration primitive that is
 * genuinely implemented and callable today. `meanTestCandidatePoolSize`/
 * `*CandidateCount` are comparable ACROSS `modelType` for the same
 * `worldSeed` (`simulator.candidate_filter.compute_candidate_pool` never
 * takes a model as input — see lib/mock-data/experimentLab.ts for why
 * this invariant is enforced in the fixture, not just asserted in prose).
 * `meanTestScore` is on `modelType`'s OWN raw score scale (`B0Nearest.
 * score` = `-distance_ratio`; `B1Weighted.score` = a differently-scaled
 * weighted sum) — never meaningfully comparable across `modelType`, and
 * the UI must never present it as if it were. */
export interface ExperimentRun {
  runId: string
  worldSeed: number
  worldId: string
  modelConfigName: string
  modelType: RankingModelId
  modelSeed: number
  featureSet: string
  status: ExperimentRunStatus
  trainCandidateCount: number
  valCandidateCount: number
  testCandidateCount: number
  meanTestCandidatePoolSize: number
  meanTestScore: number
}

/** The complete Experiment Lab fixture — one resolved configuration plus
 * every run it expands to, plus the (world-seed-invariant) task-level
 * split sizes `simulator.world_builder.compute_split_assignment`'s
 * documented 60/20/20 task split produces for `worldConfig.nTasks`. */
export interface ExperimentLabResult {
  configuration: ExperimentConfiguration
  runs: ExperimentRun[]
  trainTaskCount: number
  valTaskCount: number
  testTaskCount: number
}

/** GET /api/world — the live demo world's identity (demo/app.py). */
export interface LiveWorld {
  worldId: string
  worldSeed: number
  nWorkers: number
  nCustomers: number
  nTasks: number
  windowDays: number
  detourFactor: number
  exposureTopN: number
  baselinePolicyEpsilon: number
  capacityEnabled: boolean
  modelType: string
  featureSet: string
  featureNames: string[]
}

/** GET /api/workers — one observable worker row (demo/app.py WORKER_FIELDS). */
export interface LiveWorker {
  workerId: string
  zoneId: string
  serviceRadiusKm: number
  declaredCategory: CategoryId | null
  declaredSubskillTags: string[]
  yearsExperience: number
  declaredPrice: number | null
  verificationFlag: boolean
  bioText: string
  joinedAt: string
}

/** GET /api/tasks — one observable task row plus its W(q) size (demo/app.py TASK_FIELDS). */
export interface LiveTask {
  taskId: string
  customerId: string
  zoneId: string
  declaredCategory: CategoryId | null
  freeText: string
  urgency: Urgency
  urgencyLevel: number
  budget: number | null
  postedAt: string
  candidatePoolSize: number
  /** The world's own split_assignment (train / val / test). M10 was fit on
   * the train split's logged outcomes, so a train task is in-sample. */
  split: TaskSplit | null
}

export type TaskSplit = 'train' | 'val' | 'test'

/**
 * One W(q) candidate from GET /api/exposure/<task_id>: both models' ranks
 * (what each WOULD show — its top-N, a counterfactual), the ACTUAL logged
 * baseline_v1 exposure, and the observed interaction. `exposureRank`,
 * `propensity` and `interaction` are null exactly when not exposed.
 */
export interface LiveExposureCandidate {
  workerId: string
  m10: ModelRankResult & { shown: boolean }
  b0: ModelRankResult & { shown: boolean }
  exposed: boolean
  exposureRank: number | null
  propensity: number | null
  interaction: ObservedInteraction | null
}

/** GET /api/exposure/<task_id> — one live task's logged exposure record. */
export interface LiveExposureRecord {
  taskId: string
  worldId: string
  split: TaskSplit | null
  policy: ExposurePolicyConfig
  candidatePoolSize: number
  /** |W(q)| > top-N: the model's top-N list excludes part of the pool. */
  topNBinds: boolean
  task: LiveTask
  /** Ordered by M10 rank. */
  candidates: LiveExposureCandidate[]
}

// ---------------------------------------------------------------------------
// Live Evaluation — GET /api/evaluation (demo/app.py). Every number is the
// Python evaluator's own value (evaluation.policy_evaluation.evaluate_policy),
// mapped field-for-field; the UI never recomputes one. A NaN from the
// evaluator arrives as null and is mapped back to NaN, never 0.
// ---------------------------------------------------------------------------

export type LiveEvaluationModelId = 'm10' | 'b0'

/** One test task's TaskIPSEstimate under one target policy, plus where
 * baseline_v1 actually logged the model's top-1 pick
 * (CandidateEvaluationRow.exposure_rank; null = not exposed). */
export interface LiveEvaluationTask extends TaskIPSEstimate {
  targetExposureRank: number | null
}

/** The pooled ExposureMetrics the evaluator computes alongside IPS/SNIPS:
 * model-shown × exposed overlap and the logged propensity distribution of
 * every exposed candidate (not just target actions). */
export interface LiveExposureOverlap {
  candidateCount: number
  modelShownCount: number
  exposedCount: number
  modelShownAndExposedCount: number
  exposedButNotModelShownCount: number
  modelShownButUnexposedCount: number
  propensityMin: number
  propensityMax: number
  propensityMean: number
  propensityEffectiveSampleSize: number
}

export interface LiveEvaluationPolicy {
  modelId: LiveEvaluationModelId
  modelType: string
  ips: IPSEstimate
  snips: SNIPSEstimate
  exposureOverlap: LiveExposureOverlap
  tasks: LiveEvaluationTask[]
}

/** evaluation.funnel_metrics' pooled observed funnel — CANDIDATE-level
 * (per exposed candidate), a different unit from IPS/SNIPS. */
export interface LiveObservedFunnel {
  taskCount: number
  exposedCount: number
  bookedCount: number
  completedCount: number
  completedRatingCount: number
  bookingRateOverExposed: number
  completionRateOverExposed: number
  meanRating: number
}

export interface LiveEvaluation {
  worldId: string
  worldSeed: number
  split: 'test'
  population: { splitTaskCount: number; evaluatedTaskCount: number; emptyPoolTaskIds: string[] }
  loggingPolicy: { policyId: string; epsilon: number; topN: number }
  targetPolicy: { definition: 'model_top1_at_rank1'; modelRank: number; targetRank: number }
  rewardKind: RewardKind
  policies: Record<LiveEvaluationModelId, LiveEvaluationPolicy>
  observedFunnel: LiveObservedFunnel
  dr: { available: false; reason: string }
}

// ---------------------------------------------------------------------------
// Live Inference — GET /api/inference (demo/app.py). The paired comparison
// M10 − B0 computed by evaluation.significance.compare_ips / compare_snips,
// mapped field-for-field into the existing comparison types. No bootstrap
// replicates exist on this path (SignificanceEstimate does not carry them).
// ---------------------------------------------------------------------------

/** One target policy's own logged support, copied from its IPSEstimate. */
export interface LiveInferenceSupport {
  evaluatedCount: number
  supportedCount: number
  unsupportedCount: number
  rewardUndefinedCount: number
  effectiveSampleSize: number
  maximumWeight: number
}

export interface LiveInference {
  worldId: string
  worldSeed: number
  split: 'test'
  population: { splitTaskCount: number; evaluatedTaskCount: number; emptyPoolTaskIds: string[] }
  loggingPolicy: { policyId: string; epsilon: number; topN: number }
  targetPolicy: { definition: 'model_top1_at_rank1'; modelRank: number; targetRank: number }
  rewardKind: RewardKind
  /** Always M10 − B0: policy A is M10, policy B is B0. */
  comparison: { policyA: 'm10'; policyB: 'b0' }
  support: Record<LiveEvaluationModelId, LiveInferenceSupport>
  ips: { significance: SignificanceEstimate; tasks: TaskComparisonRow[] }
  snips: { significance: SignificanceEstimate; tasks: SnipsTaskComparisonRow[] }
  dr: { available: false; reason: string }
  replicatesAvailable: false
}
