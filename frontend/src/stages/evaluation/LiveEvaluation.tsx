import { useCallback, useEffect, useRef } from 'react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { StageFrame } from '../../shell/StageFrame'
import type { StageProvenance } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { SegmentedControl } from '../../ui/SegmentedControl'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { Readout, ReadoutRow } from '../../ui/Readout'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { StateTag } from '../../ui/StateTag'
import { Disclosure } from '../../ui/Disclosure'
import { ErrorState, LoadingState } from '../../ui/StateViews'
import { Term } from '../../ui/Term'
import { EstimateScale } from '../../instruments/EstimateScale'
import { TaskSupportStrip } from '../../instruments/TaskSupportStrip'
import { SUPPORT_LABEL, SUPPORT_TAG } from '../../instruments/helpers'
import type { SupportState } from '../../instruments/helpers'
import { useResource } from '../../lib/hooks/useResource'
import { LIVE_EVALUATION_MODEL_OPTIONS, loadLiveEvaluation, loadLiveTasks, REWARD_KIND_LABEL } from '../../lib/api'
import { fixed, pct, splitLabel } from '../../lib/format'
import { liveProvenance } from '../../lib/derive/provenance'
import type { LiveEvaluation as LiveEvaluationData, LiveEvaluationModelId, LiveEvaluationPolicy, LiveEvaluationTask, RewardKind } from '../../lib/types'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { useStageContext } from '../../state/StageContext'
import { SourcePanels } from '../shared/SourceTabs'
import mismatchStyles from '../shared/CarriedMismatch.module.css'
import styles from './Evaluation.module.css'

const PARAMS = {
  model: enumParam(['m10', 'b0'] as const, 'm10'),
  reward: enumParam(['booking', 'completion', 'rating'] as const, 'booking'),
  task: stringParam,
}

const REWARD_OPTIONS: { value: RewardKind; label: string }[] = [
  { value: 'booking', label: 'Booking' },
  { value: 'completion', label: 'Completion' },
  { value: 'rating', label: 'Rating' },
]

const ESTIMAND_OUTCOME: Record<RewardKind, string> = {
  booking: 'whether that worker would be booked',
  completion: 'whether that worker would be booked and complete the job',
  rating: 'the rating that worker would receive (defined only for a rated, completed booking)',
}

const MODEL_IDS: LiveEvaluationModelId[] = ['m10', 'b0']
const SHORT_NAME: Record<LiveEvaluationModelId, string> = { m10: 'M10', b0: 'B0' }

/** What a "positive" supported outcome is called under each reward kind. */
const POSITIVE_LABEL: Record<RewardKind, { noun: string; plural: string; detail: string }> = {
  booking: { noun: 'booking', plural: 'Bookings', detail: 'supported tasks with a positive outcome (booked)' },
  completion: { noun: 'completion', plural: 'Completions', detail: 'supported tasks with a positive outcome (completed)' },
  rating: { noun: 'rated completion', plural: 'Rated completions', detail: 'supported tasks with a defined, observed rating' },
}

function supportState(t: LiveEvaluationTask): SupportState {
  if (!t.targetAction) return 'no_target'
  if (!t.supported) return 'unsupported'
  if (t.reward === null) return 'reward_undefined'
  return 'supported'
}

function supportReason(t: LiveEvaluationTask, policyId: string): string {
  switch (supportState(t)) {
    case 'no_target':
      return 'No target action could be identified for this task, so it is not evaluated.'
    case 'unsupported':
      return t.targetExposureRank === null
        ? `${policyId} did not expose the target worker at all. IPS counts the task as a 0 contribution; SNIPS adds nothing.`
        : `${policyId} logged the target worker at rank ${t.targetExposureRank}, not rank 1. The estimand needs exactly logged rank 1, so this task is unsupported: IPS counts it as a 0 contribution; SNIPS adds nothing.`
    case 'reward_undefined':
      return 'The target worker was logged at rank 1, but no reward is defined for it under this reward kind. Excluded from the IPS denominator and the SNIPS weight sum — never counted as 0.'
    default:
      return `${policyId} logged the target worker at rank 1, so the observed outcome is evidence for this target action, weighted by 1/π.`
  }
}

/** Display tallies over fields the backend returned — no estimator math. */
function supportFacts(policy: LiveEvaluationPolicy) {
  const supported = policy.tasks.filter((t) => t.supported)
  const propensities = supported.map((t) => t.propensity).filter((p): p is number => p !== null).sort((a, b) => a - b)
  const defined = supported.filter((t) => t.reward !== null)
  const positives = policy.ips.rewardKind === 'rating' ? defined.length : defined.filter((t) => t.reward === 1).length
  const loggedRank = new Map<string, number>()
  for (const t of policy.tasks) {
    const key = t.targetExposureRank === null ? 'not exposed' : `r${t.targetExposureRank}`
    loggedRank.set(key, (loggedRank.get(key) ?? 0) + 1)
  }
  const rankEntries = [...loggedRank.entries()].sort(([a], [b]) => (a === 'not exposed' ? 1 : b === 'not exposed' ? -1 : Number(a.slice(1)) - Number(b.slice(1))))
  const rank2Unsupported = policy.tasks.filter((t) => !t.supported && t.targetExposureRank === 2).length
  return { propensities, positives, rankEntries, rank2Unsupported }
}

function rankDistribution(entries: [string, number][]): string {
  return entries.map(([k, n]) => `${k} ${n}`).join(' · ')
}

function estimateValue(v: number): number | null {
  return Number.isFinite(v) ? v : null
}

/** "1 of 6 …" style factual note when the supported tasks hold no positive outcome. */
function zeroEvidenceNote(policy: LiveEvaluationPolicy, positives: number, reward: RewardKind, name: string): string | null {
  const n = policy.ips.supportedCount
  if (reward === 'rating') {
    if (n > 0 && policy.ips.rewardUndefinedCount === n) {
      return `None of ${name}’s ${n} supported tasks ended in a rated completion, so rating is undefined for all of them: they leave the IPS denominator, and SNIPS has no weight to normalize by. SNIPS is therefore undefined — not 0.`
    }
    return null
  }
  if (n === 0) return `${name} has no supported task: no test task logged its top pick at rank 1, so IPS is 0 and SNIPS is undefined from this logged data.`
  if (positives === 0) {
    const noun = POSITIVE_LABEL[reward].noun
    return `IPS is 0 because none of the ${n} supported tasks produced a ${noun}. This does not establish that ${name}’s true ${noun} value is zero — the logged data simply hold no positive outcome for its exact rank-1 action.`
  }
  return null
}

interface Props {
  tabs: ReactNode
  tabsId: string
}

/**
 * 06 Evaluation — Live tab. M10 and B0 evaluated by the Python evaluator
 * (evaluation.policy_evaluation.evaluate_policy via GET /api/evaluation) as
 * deterministic rank-1 target policies over the live world's test split.
 * Support for BOTH policies is shown before any estimate. DR is not
 * computed live. Never falls back to fixture data.
 */
export function LiveEvaluation({ tabs, tabsId }: Props) {
  const [params, setParams] = useStageParams(PARAMS)
  const carried = useStageContext()
  const res = useResource((signal) => loadLiveEvaluation(params.reward, signal), [params.reward])
  const tasks = useResource(loadLiveTasks, [])
  const data: LiveEvaluationData | undefined = res.status === 'ready' ? res.data : undefined

  // Adopt the carried live task once, on arrival — never re-selected after
  // the reviewer clears the selection, and never swapped for a test task.
  const adopted = useRef(false)
  useEffect(() => {
    if (adopted.current) return
    adopted.current = true
    if (!params.task && carried.task?.source === 'live') setParams({ task: carried.task.taskId }, { replace: true })
    // mount-only adoption
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const policy = data?.policies[params.model]
  const selected = policy?.tasks.find((t) => t.taskId === params.task) ?? null

  // Carry a selected evaluable test task forward as live.
  useEffect(() => {
    if (!selected || !tasks.data) return
    const t = tasks.data.find((x) => x.taskId === selected.taskId)
    if (t) carried.carryTask({ taskId: t.taskId, source: 'live', declaredCategory: t.declaredCategory, zoneId: t.zoneId })
    // carried.carryTask is stable
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.taskId, tasks.data])

  const selectTask = useCallback((task: string | null) => setParams({ task }, { replace: true }), [setParams])
  const modelLabel = LIVE_EVALUATION_MODEL_OPTIONS.find((m) => m.value === params.model)?.label ?? params.model
  const rewardLabel = REWARD_KIND_LABEL[params.reward]
  const positive = POSITIVE_LABEL[params.reward]

  const provenance: StageProvenance[] = [
    {
      kind: liveProvenance(res.status),
      source: 'demo/app.py',
      fields: [
        ...(data ? [{ key: 'World', value: data.worldId.slice(0, 8), title: data.worldId }] : []),
        { key: 'Split', value: 'test' },
        { key: 'Estimator', value: 'evaluation/policy_evaluation.py' },
      ],
    },
  ]

  const context = (
    <>
      {tabs}
      <SegmentedControl label="Target policy" options={LIVE_EVALUATION_MODEL_OPTIONS} value={params.model} onChange={(model: LiveEvaluationModelId) => setParams({ model })} />
      <SegmentedControl label="Reward" options={REWARD_OPTIONS} value={params.reward} onChange={(reward) => setParams({ reward })} />
      {data ? (
        <ContextGroup>
          <ContextFact label="Logging policy" value={data.loggingPolicy.policyId} />
          <ContextFact label={<Term term="ε" />} value={data.loggingPolicy.epsilon.toFixed(2)} />
          <ContextFact label={<Term term="top-N" />} value={data.loggingPolicy.topN} />
          <ContextFact label="Test tasks" value={`${data.population.evaluatedTaskCount} of ${data.population.splitTaskCount} evaluable`} />
        </ContextGroup>
      ) : null}
    </>
  )

  if (!data || !policy) {
    return (
      <StageFrame stageId="evaluation" provenance={provenance} context={context}>
        <SourcePanels idBase={tabsId} value="live">
          <Panel emphasis="primary" title="Live rank-1 policy evaluation">
            {res.status === 'error' ? (
              <ErrorState title="The live evaluation could not be loaded." message={res.error} onRetry={res.retry} />
            ) : (
              <LoadingState label={`Evaluating M10 and B0 on the test split (${rewardLabel.toLowerCase()} reward)…`} />
            )}
          </Panel>
        </SourcePanels>
      </StageFrame>
    )
  }

  const { population, loggingPolicy } = data
  const facts = { m10: supportFacts(data.policies.m10), b0: supportFacts(data.policies.b0) }
  const own = facts[params.model]
  const name = SHORT_NAME[params.model]
  const ips = policy.ips
  const snips = policy.snips
  const states = policy.tasks.map((t) => ({ taskId: t.taskId, state: supportState(t) }))
  const supportRate = ips.evaluatedCount ? ips.supportedCount / ips.evaluatedCount : NaN
  const b0ByTask = new Map(data.policies.b0.tasks.map((t) => [t.taskId, t.targetAction?.workerId ?? null]))
  const agreement = data.policies.m10.tasks.filter((t) => t.targetAction && b0ByTask.get(t.taskId) === t.targetAction.workerId).length
  const note = zeroEvidenceNote(policy, own.positives, params.reward, name)
  const b0Props = facts.b0.propensities
  const m10 = data.policies.m10

  // A task named in the URL (typically carried from another stage) that is
  // not in Evaluation's population is stated, never silently replaced.
  const mismatchId = params.task && !policy.tasks.some((t) => t.taskId === params.task) ? params.task : null
  const mismatchTask = mismatchId ? tasks.data?.find((t) => t.taskId === mismatchId) : undefined
  const mismatchIsEmptyPool = mismatchId !== null && population.emptyPoolTaskIds.includes(mismatchId)

  const observed =
    params.reward === 'booking'
      ? { label: 'Observed booking rate per exposed candidate', value: data.observedFunnel.bookingRateOverExposed }
      : params.reward === 'completion'
        ? { label: 'Observed completion rate per exposed candidate', value: data.observedFunnel.completionRateOverExposed }
        : { label: 'Observed mean rating per rated completion', value: data.observedFunnel.meanRating }

  const supportRows = MODEL_IDS.map((id) => ({ id, policy: data.policies[id], facts: facts[id] }))
  const supportColumns: Column<(typeof supportRows)[number]>[] = [
    { key: 'policy', header: 'Target policy', entity: true, render: (r) => SHORT_NAME[r.id] },
    { key: 'support', header: 'Supported / evaluated', align: 'num', render: (r) => `${r.policy.ips.supportedCount} / ${r.policy.ips.evaluatedCount}`, sortValue: (r) => r.policy.ips.supportedCount },
    { key: 'ess', header: 'ESS', align: 'num', render: (r) => fixed(r.policy.ips.effectiveSampleSize, 2), sortValue: (r) => r.policy.ips.effectiveSampleSize },
    { key: 'maxw', header: 'Max weight', align: 'num', render: (r) => fixed(r.policy.ips.maximumWeight, 2), sortValue: (r) => r.policy.ips.maximumWeight },
    { key: 'pos', header: `${positive.plural} among supported`, align: 'num', render: (r) => (r.policy.ips.supportedCount ? `${r.facts.positives} of ${r.policy.ips.supportedCount}` : '—') },
  ]

  const keyRows = [
    { key: 'ips', name: 'IPS', notation: 'Σ I·r/π ÷ N', m10: m10.ips.estimate, b0: data.policies.b0.ips.estimate, normalization: 'population-normalized' },
    { key: 'snips', name: 'SNIPS', notation: 'Σ I·r/π ÷ Σ I/π', m10: m10.snips.estimate, b0: data.policies.b0.snips.estimate, normalization: 'self-normalized' },
    { key: 'dr', name: 'DR', notation: 'r̂ + I/π (r − r̂)', m10: null, b0: null, normalization: 'not computed live — see the reason below' },
  ]

  const taskColumns: Column<LiveEvaluationTask>[] = [
    { key: 'task', header: 'Task', entity: true, render: (t) => t.taskId },
    { key: 'target', header: 'Target worker', mono: true, render: (t) => t.targetAction?.workerId ?? '—' },
    { key: 'logged', header: 'Logged rank', align: 'num', render: (t) => (t.targetExposureRank === null ? 'not exposed' : String(t.targetExposureRank)), sortValue: (t) => t.targetExposureRank },
    { key: 'prop', header: 'π', align: 'num', render: (t) => fixed(t.propensity, 4), sortValue: (t) => t.propensity },
    { key: 'weight', header: 'Weight 1/π', align: 'num', render: (t) => fixed(t.weight, 2), sortValue: (t) => t.weight },
    { key: 'reward', header: 'Reward', align: 'num', render: (t) => (t.reward === null ? '—' : Number.isInteger(t.reward) ? String(t.reward) : t.reward.toFixed(1)), sortValue: (t) => t.reward },
    { key: 'state', header: 'Support', render: (t) => <StateTag state={SUPPORT_TAG[supportState(t)]} label={SUPPORT_LABEL[supportState(t)]} />, sortValue: (t) => supportState(t) },
  ]

  return (
    <StageFrame stageId="evaluation" provenance={provenance} context={context}>
      <SourcePanels idBase={tabsId} value="live">
        <Workbench
          instrument={
            <Panel
              emphasis="primary"
              title={`${modelLabel} as a rank-1 target policy · ${rewardLabel.toLowerCase()} reward`}
              description="The target policy is the one whose value we estimate; baseline_v1 generated the logged data. Read the support first — every estimate can use only the supported tasks."
            >
              <div className={styles.stack}>
                <section aria-labelledby="estimand-h" className={styles.section}>
                  <h3 id="estimand-h" className={styles.h3}>
                    1 · Estimand and population
                  </h3>
                  <p className={styles.note}>
                    <strong>model_top1_at_rank1:</strong> place the model’s top-ranked worker at logged rank 1 and estimate {ESTIMAND_OUTCOME[params.reward]}. A deterministic, single-action, rank-1 policy value — not a top-N, slate or ranking-quality metric, and not a stochastic policy.
                  </p>
                  <p className={styles.note}>
                    One world (seed {data.worldSeed}), its test split: {population.splitTaskCount} tasks, {population.evaluatedTaskCount} evaluable
                    {population.emptyPoolTaskIds.length ? (
                      <>
                        {' '}— {population.emptyPoolTaskIds.length === 1 ? 'one task' : `${population.emptyPoolTaskIds.length} tasks`} (<span className="num">{population.emptyPoolTaskIds.join(', ')}</span>) excluded for an empty <Term term="W(q)" />
                      </>
                    ) : null}
                    . Logged under {loggingPolicy.policyId}, <Term term="ε" /> = {loggingPolicy.epsilon}, <Term term="top-N" /> = {loggingPolicy.topN}. Demonstration-level, not evidence of general superiority.
                  </p>
                </section>

                <section aria-labelledby="support-h" className={styles.section}>
                  <h3 id="support-h" className={styles.h3}>
                    2 · Support — both target policies
                  </h3>
                  {mismatchId ? (
                    <div className={mismatchStyles.box} role="status">
                      <p className={mismatchStyles.title}>
                        Task <span className="num">{mismatchId}</span>
                        {mismatchTask ? ` (${splitLabel(mismatchTask.split)} split)` : ''} is not in Evaluation’s population.
                      </p>
                      <p className={mismatchStyles.body}>
                        {mismatchIsEmptyPool
                          ? `It is a test task, but its W(q) is empty, so no model has a top pick for it and it is not evaluated. `
                          : `Evaluation uses the ${population.splitTaskCount} test tasks. `}
                        The carried task is kept as it is, never swapped for a test task; select a cell in the strip below to inspect one.
                        {mismatchTask?.split === 'train' ? ' (M10 was fit on the train split’s logged outcomes, so a train task would be in-sample.)' : ''}
                      </p>
                    </div>
                  ) : null}
                  <TaskSupportStrip states={states} selectedTaskId={selected?.taskId ?? null} onSelect={(task) => selectTask(task)} />
                  <ReadoutRow label={`${name} support diagnostics`}>
                    <Readout label="Supported / evaluated" value={`${ips.supportedCount} / ${ips.evaluatedCount}`} detail={`support rate ${pct(supportRate)}`} />
                    <Readout label="Effective sample size" value={fixed(ips.effectiveSampleSize, 2)} detail={<><Term term="ESS" /> of the supported weights</>} />
                    <Readout label="Max weight" value={fixed(ips.maximumWeight, 2)} detail="1 / lowest supported π" tone="uncertainty" />
                    <Readout label={`${positive.plural} among supported`} value={ips.supportedCount ? `${own.positives} of ${ips.supportedCount}` : '—'} detail={positive.detail} />
                  </ReadoutRow>
                  {note ? (
                    <p className={styles.note} role="note">
                      {note}
                    </p>
                  ) : null}
                  <DataTable
                    idBase="live-support-compare"
                    caption={`Support for both target policies on the same ${population.evaluatedTaskCount} logged test tasks. Their top picks agree on ${agreement} of ${population.evaluatedTaskCount} tasks.`}
                    columns={supportColumns}
                    rows={supportRows}
                    getRowId={(r) => r.id}
                    selectedId={params.model}
                    onSelect={(id) => (id === 'm10' || id === 'b0' ? setParams({ model: id }) : undefined)}
                  />
                  <KeyValueList
                    label="Supported propensities and where each model’s top pick was logged"
                    items={supportRows.flatMap((r) => [
                      { key: `${SHORT_NAME[r.id]} · supported π`, value: r.facts.propensities.length ? r.facts.propensities.map((p) => p.toFixed(4)).join(', ') : '—', mono: true, stack: true },
                      { key: `${SHORT_NAME[r.id]} · logged rank of top-1`, value: rankDistribution(r.facts.rankEntries), mono: true, stack: true, hint: 'r1 = supported; any other rank, or not exposed, is unsupported' },
                    ])}
                  />
                  <p className={styles.note}>
                    <strong>Why the support differs.</strong> {loggingPolicy.policyId} is an <Term term="ε" />-mixture: with probability 1 − ε it shows its observable heuristic ranking (category match, then distance); with probability ε, a uniformly random order. B0 ranks nearest-first, so its top pick is usually the heuristic’s rank 1 and is logged there with π = (1 − ε) + ε/|W(q)|
                    {b0Props.length ? (
                      <>
                        {' '}(B0’s supported π here: <span className="num">{b0Props[0].toFixed(3)}–{b0Props[b0Props.length - 1].toFixed(3)}</span>)
                      </>
                    ) : null}
                    . A top pick that is not the heuristic’s rank 1 reaches logged rank 1 only through the random branch, with π = ε/|W(q)| — M10’s largest weight here is <span className="num">{fixed(m10.ips.maximumWeight, 2)}</span>. M10’s top pick was logged at rank 2 in <span className="num">{facts.m10.rank2Unsupported}</span> of {m10.ips.evaluatedCount} tasks; those near-misses stay unsupported, because the estimand requires exactly logged rank 1. The logging policy is close to B0, so B0 gets far more support; M10’s estimate is weakly identified from this logged data. Low support is a property of the data, not a verdict on either policy.
                  </p>
                </section>

                <section aria-labelledby="estimates-h" className={styles.section}>
                  <h3 id="estimates-h" className={styles.h3}>
                    3 · Estimates on one scale · {name}
                  </h3>
                  <EstimateScale
                    estimates={[
                      { key: 'ips', label: 'IPS', value: estimateValue(ips.estimate), unavailableReason: 'undefined — no reward-definable evaluated task' },
                      { key: 'snips', label: 'SNIPS', value: estimateValue(snips.estimate), unavailableReason: 'undefined — no supported task with a defined reward (zero weight sum)' },
                      { key: 'dr', label: 'DR', value: null, unavailableReason: 'not computed live — rank-blind, unclipped outcome model (see below)' },
                    ]}
                    observed={Number.isFinite(observed.value) ? { label: `${observed.label} (candidate-level)`, value: observed.value } : null}
                    naturalRange={params.reward === 'rating' ? [1, 5] : [0, 1]}
                  />
                  <DataTable
                    idBase="live-estimator-key"
                    caption="Estimator key — the evaluator’s exact values for both target policies. Different support stands behind each column: this is not a comparison, a ranking of policies, or a significance test."
                    columns={[
                      { key: 'name', header: 'Estimator', entity: true, render: (r: (typeof keyRows)[number]) => <Term term={r.name as 'IPS' | 'SNIPS' | 'DR'} /> },
                      { key: 'notation', header: 'Notation', mono: true, render: (r: (typeof keyRows)[number]) => r.notation },
                      { key: 'm10', header: 'M10', align: 'num', render: (r: (typeof keyRows)[number]) => (r.m10 === null ? '—' : Number.isFinite(r.m10) ? fixed(r.m10) : 'undefined') },
                      { key: 'b0', header: 'B0', align: 'num', render: (r: (typeof keyRows)[number]) => (r.b0 === null ? '—' : Number.isFinite(r.b0) ? fixed(r.b0) : 'undefined') },
                      { key: 'norm', header: 'Normalization', render: (r: (typeof keyRows)[number]) => r.normalization },
                    ]}
                    rows={keyRows}
                    getRowId={(r) => r.key}
                    rowState={(r) => (r.m10 === null ? 'undefined' : 'default')}
                  />
                  <p className={styles.note}>
                    The observed reference is candidate-level — per exposed candidate across all logged ranks — a different unit from IPS/SNIPS, which value one rank-1 action per task.
                  </p>
                  <p className={styles.note}>
                    <strong>DR is unavailable.</strong> {data.dr.reason}
                  </p>
                </section>
              </div>
            </Panel>
          }
          inspector={
            <Inspector
              label="Task evidence"
              open={selected !== null}
              onClose={() => selectTask(null)}
              selectionKey={selected?.taskId}
              title={selected?.taskId}
              subtitle={selected ? SUPPORT_LABEL[supportState(selected)] : undefined}
              announcement={selected ? `Inspecting ${selected.taskId}: ${SUPPORT_LABEL[supportState(selected)]}` : undefined}
              empty={<p>Select a task cell or a row in the support matrix to see what evidence it contributes.</p>}
            >
              {selected ? (
                <>
                  <StateTag state={SUPPORT_TAG[supportState(selected)]} label={SUPPORT_LABEL[supportState(selected)]} />
                  <p className={styles.note}>{supportReason(selected, loggingPolicy.policyId)}</p>
                  <InspectorSection title="IPS / SNIPS terms">
                    <KeyValueList
                      items={[
                        { key: 'Target action', value: selected.targetAction ? `${selected.targetAction.workerId} @ rank ${selected.targetAction.targetRank}` : '—', mono: true },
                        { key: 'Logged rank of target', value: selected.targetExposureRank === null ? 'not exposed' : String(selected.targetExposureRank), mono: true },
                        { key: 'Logged propensity π', value: fixed(selected.propensity, 4), mono: true, muted: selected.propensity === null },
                        { key: 'Weight 1/π', value: fixed(selected.weight, 3), mono: true, muted: selected.weight === null },
                        { key: `Reward (${rewardLabel.toLowerCase()})`, value: selected.reward === null ? '—' : String(selected.reward), mono: true, muted: selected.reward === null },
                        { key: 'Weighted reward r/π', value: fixed(selected.weightedReward), mono: true, muted: selected.weightedReward === null },
                        { key: 'In IPS denominator', value: selected.includedInDenominator ? 'yes' : 'no' },
                      ]}
                    />
                  </InspectorSection>
                  <p className={styles.note}>
                    <Link to={`/exposure?source=live&task=${encodeURIComponent(selected.taskId)}`}>Same task’s logged exposure</Link>
                  </p>
                </>
              ) : null}
            </Inspector>
          }
        >
          <Span cols={12}>
            <Panel title="Task support matrix" description={`Every evaluable test task under ${name}: where baseline_v1 logged its top pick, and what that contributes. A dash is literally absent, never a hidden zero.`}>
              <DataTable
                idBase="live-support-matrix"
                caption={`Per-task IPS terms for ${modelLabel}, ${rewardLabel.toLowerCase()} reward.`}
                captionHidden
                columns={taskColumns}
                rows={policy.tasks}
                getRowId={(t) => t.taskId}
                selectedId={selected?.taskId ?? null}
                onSelect={selectTask}
                rowState={(t) => (supportState(t) === 'supported' ? 'default' : supportState(t) === 'reward_undefined' ? 'undefined' : 'excluded')}
              />
            </Panel>
          </Span>
          <Span cols={12}>
            <Disclosure summary="Method & limitations">
              <ul>
                <li>Every number is computed by the Python evaluator (evaluation/policy_evaluation.py’s evaluate_policy, with evaluation/ips.py’s IPS and SNIPS) in demo/app.py; this screen only displays it. Inference remains fixture-only.</li>
                <li>One world, one seed ({data.worldSeed}), n = {population.evaluatedTaskCount} evaluable test tasks: a demonstration of the method, not evidence that either policy is generally better.</li>
                <li>The estimand is deterministic rank-1 policy value (model_top1_at_rank1). It is not a ranking-quality metric and not a top-N or slate value; a pick logged at rank 2 is unsupported, not partial credit.</li>
                <li>IPS and SNIPS can only use supported tasks — those where baseline_v1 happened to log the model’s pick at rank 1. Zero supported positive outcomes does not establish zero true value.</li>
                <li>The observed funnel rates are candidate-level (per exposed candidate, any logged rank), a different unit from IPS/SNIPS.</li>
                <li>DR is not computed live: the existing outcome model is rank-blind and its residual correction is unclipped, so it is not valid for this rank-1 estimand.</li>
                <li>Only the test split is evaluated. M10 was fit on the train split’s logged outcomes; evaluating train tasks would be in-sample.</li>
                <li>M10’s history features (smoothed_reputation, completion_rate, contact_booking_conversion) are computed from interactions logged under baseline_v1, so the logging policy’s past exposure feeds the model’s inputs — a feedback loop this evaluation does not correct.</li>
                <li>No oracle (true suitability) value is used or shown; evaluation reads logged data only.</li>
              </ul>
            </Disclosure>
          </Span>
        </Workbench>
      </SourcePanels>
    </StageFrame>
  )
}
