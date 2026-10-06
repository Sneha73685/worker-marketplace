import { useCallback, useEffect, useRef } from 'react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { StageFrame } from '../../shell/StageFrame'
import type { StageProvenance } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { SegmentedControl } from '../../ui/SegmentedControl'
import { Tabs, TabPanel } from '../../ui/Tabs'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { StateTag } from '../../ui/StateTag'
import { Disclosure } from '../../ui/Disclosure'
import { ErrorState, LoadingState } from '../../ui/StateViews'
import { Term } from '../../ui/Term'
import { useResource } from '../../lib/hooks/useResource'
import { loadLiveInference, loadLiveTasks, REWARD_KIND_LABEL } from '../../lib/api'
import { fixed, signed, splitLabel } from '../../lib/format'
import { liveProvenance } from '../../lib/derive/provenance'
import type { ComparisonEstimator, LiveInference as LiveInferenceData, RewardKind, SignificanceEstimate, SnipsTaskComparisonRow, TaskComparisonRow } from '../../lib/types'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { useStageContext } from '../../state/StageContext'
import { SourcePanels } from '../shared/SourceTabs'
import mismatchStyles from '../shared/CarriedMismatch.module.css'
import evalStyles from '../evaluation/Evaluation.module.css'
import styles from './Inference.module.css'

const PARAMS = {
  estimator: enumParam(['ips', 'snips', 'dr'] as const, 'ips'),
  reward: enumParam(['booking', 'completion', 'rating'] as const, 'booking'),
  task: stringParam,
}

const REWARD_OPTIONS: { value: RewardKind; label: string }[] = [
  { value: 'booking', label: 'Booking' },
  { value: 'completion', label: 'Completion' },
  { value: 'rating', label: 'Rating' },
]

const LABEL: Record<ComparisonEstimator, string> = { ips: 'IPS', snips: 'SNIPS', dr: 'DR' }
const ESTIMATOR_TABS_ID = 'live-inference-estimator'
const A = 'M10'
const B = 'B0'

/** What a supported, reward-defined outcome is called under each reward. */
const OUTCOME: Record<RewardKind, { plural: string; noun: string; detail: string }> = {
  booking: { plural: 'Bookings', noun: 'booking', detail: 'supported tasks that were booked' },
  completion: { plural: 'Completions', noun: 'completion', detail: 'supported tasks that were completed' },
  rating: { plural: 'Rated completions', noun: 'rated completion', detail: 'supported tasks with a defined, observed rating' },
}

/** Display tally over backend rows (no estimator math): supported tasks
 * whose IPS contribution is positive (booking/completion) or defined
 * (rating) for one side of the pair. */
function supportedOutcomes(rows: TaskComparisonRow[], side: 'a' | 'b', reward: RewardKind): number {
  return rows.filter((r) => {
    const supported = side === 'a' ? r.aSupported : r.bSupported
    const undefinedReward = side === 'a' ? r.aRewardUndefined : r.bRewardUndefined
    const contribution = side === 'a' ? r.aContribution : r.bContribution
    if (!supported || undefinedReward) return false
    return reward === 'rating' ? true : contribution !== null && contribution > 0
  }).length
}

function interval(sig: SignificanceEstimate, digits = 3): string {
  return Number.isFinite(sig.confidenceIntervalLow) ? `[${sig.confidenceIntervalLow.toFixed(digits)}, ${sig.confidenceIntervalHigh.toFixed(digits)}]` : 'undefined'
}

function exclusionReason(r: TaskComparisonRow): string {
  const sides: string[] = []
  if (r.aRewardUndefined) sides.push(`${A} (policy A)`)
  if (r.bRewardUndefined) sides.push(`${B} (policy B)`)
  return sides.length ? `Undefined contribution for ${sides.join(' and ')} — reward undefined for a supported target, so no paired difference exists.` : 'Undefined contribution on at least one side.'
}

/**
 * 07 Inference — Live tab. The paired, task-level bootstrap comparison
 * M10 − B0 computed by evaluation.significance.compare_ips / compare_snips
 * (GET /api/inference) over the live world's test split. No histogram:
 * SignificanceEstimate does not expose bootstrap replicates. DR is not
 * compared. Support and the decomposition of the difference come before any
 * interval. Never falls back to fixture data.
 */
export function LiveInference({ tabs, tabsId }: { tabs: ReactNode; tabsId: string }) {
  const [params, setParams] = useStageParams(PARAMS)
  const carried = useStageContext()
  const res = useResource((signal) => loadLiveInference(params.reward, signal), [params.reward])
  const tasks = useResource(loadLiveTasks, [])
  const data: LiveInferenceData | undefined = res.status === 'ready' ? res.data : undefined

  // Adopt the carried live task once, on arrival — never re-selected after
  // the reviewer clears it, and never swapped for a test task.
  const adopted = useRef(false)
  useEffect(() => {
    if (adopted.current) return
    adopted.current = true
    if (!params.task && carried.task?.source === 'live') setParams({ task: carried.task.taskId }, { replace: true })
    // mount-only adoption
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const ipsRow = data?.ips.tasks.find((t) => t.taskId === params.task) ?? null
  const snipsRow = data?.snips.tasks.find((t) => t.taskId === params.task) ?? null

  // Carry a selected test task forward as live.
  useEffect(() => {
    if (!ipsRow || !tasks.data) return
    const t = tasks.data.find((x) => x.taskId === ipsRow.taskId)
    if (t) carried.carryTask({ taskId: t.taskId, source: 'live', declaredCategory: t.declaredCategory, zoneId: t.zoneId })
    // carried.carryTask is stable
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ipsRow?.taskId, tasks.data])

  const selectTask = useCallback((task: string | null) => setParams({ task }, { replace: true }), [setParams])
  const rewardLabel = REWARD_KIND_LABEL[params.reward]
  const outcome = OUTCOME[params.reward]

  const provenance: StageProvenance[] = [
    {
      kind: liveProvenance(res.status),
      source: 'demo/app.py',
      fields: [
        ...(data ? [{ key: 'World', value: data.worldId.slice(0, 8), title: data.worldId }] : []),
        { key: 'Split', value: 'test' },
        { key: 'Comparison', value: 'evaluation/significance.py' },
      ],
    },
  ]

  const context = (
    <>
      {tabs}
      <div className={styles.comparison} role="group" aria-label="Policy comparison">
        <span className={styles.policy}>
          <span className={styles.policyRole}>Policy A</span>
          <span className={styles.policyName}>{A}</span>
        </span>
        <span className={styles.delta} aria-hidden="true">
          −
        </span>
        <span className={styles.policy}>
          <span className={styles.policyRole}>Policy B</span>
          <span className={styles.policyName}>{B}</span>
        </span>
      </div>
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

  if (!data) {
    return (
      <StageFrame stageId="inference" provenance={provenance} context={context}>
        <SourcePanels idBase={tabsId} value="live">
          <Panel emphasis="primary" title={`Paired comparison ${A} − ${B}`}>
            {res.status === 'error' ? (
              <ErrorState title="The live inference could not be loaded." message={res.error} onRetry={res.retry} />
            ) : (
              <LoadingState label={`Comparing ${A} and ${B} on the test split (${rewardLabel.toLowerCase()} reward)…`} />
            )}
          </Panel>
        </SourcePanels>
      </StageFrame>
    )
  }

  const { population, loggingPolicy, support } = data
  const ipsRows = data.ips.tasks
  const n = population.evaluatedTaskCount
  const aOutcomes = supportedOutcomes(ipsRows, 'a', params.reward)
  const bOutcomes = supportedOutcomes(ipsRows, 'b', params.reward)
  const allZeroA = ipsRows.length > 0 && ipsRows.every((r) => r.aContribution === 0)
  const ipsSig = data.ips.significance
  const intervalExcludesZero = Number.isFinite(ipsSig.confidenceIntervalLow) && (ipsSig.confidenceIntervalHigh < 0 || ipsSig.confidenceIntervalLow > 0)

  const mismatchId = params.task && !ipsRows.some((t) => t.taskId === params.task) ? params.task : null
  const mismatchTask = mismatchId ? tasks.data?.find((t) => t.taskId === mismatchId) : undefined
  const mismatchIsEmptyPool = mismatchId !== null && population.emptyPoolTaskIds.includes(mismatchId)

  const supportRows = (['m10', 'b0'] as const).map((id) => ({ id, s: support[id], outcomes: id === 'm10' ? aOutcomes : bOutcomes }))
  const supportColumns: Column<(typeof supportRows)[number]>[] = [
    { key: 'policy', header: 'Target policy', entity: true, render: (r) => (r.id === 'm10' ? `${A} (policy A)` : `${B} (policy B)`) },
    { key: 'support', header: 'Supported / evaluated', align: 'num', render: (r) => `${r.s.supportedCount} / ${r.s.evaluatedCount}` },
    { key: 'ess', header: 'ESS', align: 'num', render: (r) => fixed(r.s.effectiveSampleSize, 2) },
    { key: 'maxw', header: 'Max weight', align: 'num', render: (r) => fixed(r.s.maximumWeight, 2) },
    { key: 'out', header: `${outcome.plural} among supported`, align: 'num', render: (r) => (r.s.supportedCount ? `${r.outcomes} of ${r.s.supportedCount}` : '—') },
  ]

  const estimatorTabs = (['ips', 'snips', 'dr'] as const).map((e) => {
    if (e === 'dr') return { value: e, label: LABEL[e], detail: <span>unavailable live</span> }
    const s = data[e].significance
    return {
      value: e,
      label: LABEL[e],
      detail: (
        <span className="num">
          Δ {Number.isFinite(s.estimate) ? signed(s.estimate, 2) : 'undefined'}
          {Number.isFinite(s.confidenceIntervalLow) ? ` [${s.confidenceIntervalLow.toFixed(2)}, ${s.confidenceIntervalHigh.toFixed(2)}]` : ' · interval undefined'}
        </span>
      ),
    }
  })

  const ipsColumns: Column<TaskComparisonRow>[] = [
    { key: 'task', header: 'Task', entity: true, render: (r) => r.taskId },
    { key: 'a', header: `${A} contribution`, align: 'num', render: (r) => fixed(r.aContribution), sortValue: (r) => r.aContribution },
    { key: 'b', header: `${B} contribution`, align: 'num', render: (r) => fixed(r.bContribution), sortValue: (r) => r.bContribution },
    { key: 'd', header: `Difference ${A} − ${B}`, align: 'num', render: (r) => (r.difference === null ? '—' : signed(r.difference)), sortValue: (r) => r.difference },
    { key: 'sup', header: 'Supported A / B', render: (r) => `${r.aSupported ? 'yes' : 'no'} / ${r.bSupported ? 'yes' : 'no'}` },
    {
      key: 'state',
      header: 'Pairing',
      render: (r) => (
        <>
          <StateTag state={r.included ? 'included' : 'excluded'} label={r.included ? 'Included' : 'Excluded'} />
          {!r.included ? <span className={styles.reason}>{exclusionReason(r)}</span> : null}
        </>
      ),
    },
  ]
  const snipsColumns: Column<SnipsTaskComparisonRow>[] = [
    { key: 'task', header: 'Task', entity: true, render: (r) => r.taskId },
    { key: 'an', header: `${A} numerator`, align: 'num', render: (r) => fixed(r.aNumerator) },
    { key: 'aw', header: `${A} weight`, align: 'num', render: (r) => fixed(r.aWeight) },
    { key: 'bn', header: `${B} numerator`, align: 'num', render: (r) => fixed(r.bNumerator) },
    { key: 'bw', header: `${B} weight`, align: 'num', render: (r) => fixed(r.bWeight) },
    { key: 'state', header: 'Pairing', render: (r) => <StateTag state={r.included ? 'included' : 'excluded'} label={r.included ? 'Included' : 'Excluded'} /> },
  ]
  const isSnips = params.estimator === 'snips'

  return (
    <StageFrame stageId="inference" provenance={provenance} context={context}>
      <SourcePanels idBase={tabsId} value="live">
        <Workbench
          instrument={
            <Panel
              emphasis="primary"
              title={
                <>
                  <Term term="Δ" /> = {A} − {B}, paired task bootstrap · {rewardLabel.toLowerCase()} reward
                </>
              }
              description="Two target policies scored on the same logged test tasks; the logging policy did not change. Read the support and the decomposition before the interval."
            >
              <div className={styles.stack}>
                <section aria-labelledby="inf-scope-h" className={evalStyles.section}>
                  <h3 id="inf-scope-h" className={evalStyles.h3}>
                    1 · Scope and estimand
                  </h3>
                  <p className={evalStyles.note}>
                    <strong>model_top1_at_rank1</strong> for both policies: place the model’s single top-ranked worker at logged rank 1 and estimate that one worker’s {rewardLabel.toLowerCase()} outcome. A deterministic, single-worker, rank-1 policy value — not a ranking-quality, top-N or slate comparison.
                  </p>
                  <p className={evalStyles.note}>
                    One world (seed {data.worldSeed}), its test split only: {population.splitTaskCount} tasks, {n} evaluable
                    {population.emptyPoolTaskIds.length ? (
                      <>
                        {' '}(<span className="num">{population.emptyPoolTaskIds.join(', ')}</span> has an empty <Term term="W(q)" />)
                      </>
                    ) : null}
                    , logged under {loggingPolicy.policyId} (<Term term="ε" /> = {loggingPolicy.epsilon}, <Term term="top-N" /> = {loggingPolicy.topN}). A demonstration of the method on {n} tasks — not evidence about either policy in general.
                  </p>
                </section>

                <section aria-labelledby="inf-support-h" className={evalStyles.section}>
                  <h3 id="inf-support-h" className={evalStyles.h3}>
                    2 · Support behind each side of the pair
                  </h3>
                  {mismatchId ? (
                    <div className={mismatchStyles.box} role="status">
                      <p className={mismatchStyles.title}>
                        Task <span className="num">{mismatchId}</span>
                        {mismatchTask ? ` (${splitLabel(mismatchTask.split)} split)` : ''} is not in Inference’s population.
                      </p>
                      <p className={mismatchStyles.body}>
                        {mismatchIsEmptyPool ? 'It is a test task, but its W(q) is empty, so neither model has a top pick for it. ' : `Inference uses the ${population.splitTaskCount} test tasks, the same population as Evaluation. `}
                        The carried task is kept as it is, never swapped for a test task; select a row in the task-pairing table to inspect one.
                      </p>
                    </div>
                  ) : null}
                  <DataTable idBase="live-inf-support" caption={`Each policy’s own logged support on the same ${n} test tasks, before pairing.`} columns={supportColumns} rows={supportRows} getRowId={(r) => r.id} />
                  {allZeroA ? (
                    <p className={evalStyles.note} role="note">
                      <strong>Every {A} IPS contribution is exactly 0.</strong> {support.m10.unsupportedCount} of {support.m10.evaluatedCount} {A} tasks are unsupported (baseline_v1 did not log {A}’s pick at rank 1), and none of its {support.m10.supportedCount} supported tasks produced a {outcome.noun}. Each paired difference is therefore exactly minus {B}’s contribution on that task, and the bootstrap interval describes the uncertainty in {B}’s estimate — it carries no information about {A}’s value beyond the absence of a supported positive outcome.
                      {intervalExcludesZero && params.estimator !== 'dr' ? ` The IPS interval excludes 0 because ${B} has ${bOutcomes} supported ${bOutcomes === 1 ? outcome.noun : outcome.plural.toLowerCase()}, so the interval’s width and position come from ${B}’s terms alone; ${A}’s side contributes no variation to it.` : ''}
                    </p>
                  ) : null}
                  <p className={evalStyles.note}>
                    <strong>Why the support differs.</strong> baseline_v1 shows its observable heuristic ranking (category match, then distance) with probability 1 − ε, and a uniformly random order otherwise. B0 ranks nearest-first, close to that heuristic, so its pick is usually logged at rank 1 with a high propensity. {A}’s pick often is not the heuristic’s rank 1 — it was frequently logged at rank 2 — and it reaches exact rank 1 only through the random branch, with π = ε/|W(q)|. {A}’s estimate is therefore weakly identified from this logged data (<Term term="ESS" /> {fixed(support.m10.effectiveSampleSize, 2)}). Low support is a property of the data, not a verdict on either policy.{' '}
                    <Link to={`/evaluation?source=live&reward=${params.reward}`}>Per-task support in Evaluation</Link>.
                  </p>
                </section>

                <section aria-labelledby="inf-est-h" className={evalStyles.section}>
                  <h3 id="inf-est-h" className={evalStyles.h3}>
                    3 · Paired comparison {A} − {B}
                  </h3>
                  <Tabs idBase={ESTIMATOR_TABS_ID} label="Estimator" variant="cards" tabs={estimatorTabs} value={params.estimator} onChange={(estimator) => setParams({ estimator }, { replace: true })} />
                  {(['ips', 'snips', 'dr'] as const).map((e) => (
                    <TabPanel key={e} idBase={ESTIMATOR_TABS_ID} value={e} active={params.estimator === e}>
                      {e === 'dr' ? (
                        <p className={evalStyles.note}>
                          <strong>DR is unavailable.</strong> {data.dr.reason}
                        </p>
                      ) : (
                        <SignificanceDetails estimator={e} sig={data[e].significance} />
                      )}
                    </TabPanel>
                  ))}
                  <p className={evalStyles.note}>
                    No bootstrap histogram is drawn: evaluation/significance.py summarizes its 2,000 resamples into the interval and standard error and does not expose the individual resamples. The interval is a description of resampling variability over these {n} tasks, not a hypothesis test, and no p-value is computed.
                  </p>
                </section>
              </div>
            </Panel>
          }
          inspector={
            <Inspector
              label="Task pair"
              open={ipsRow !== null}
              onClose={() => selectTask(null)}
              selectionKey={ipsRow?.taskId}
              title={ipsRow?.taskId}
              subtitle={ipsRow ? (ipsRow.included ? 'Included in the paired IPS comparison' : 'Excluded from the paired IPS comparison') : undefined}
              announcement={ipsRow ? `Inspecting ${ipsRow.taskId}` : undefined}
              empty={<p>Select a task in the pairing table to see both policies’ terms for that paired observation.</p>}
            >
              {ipsRow ? (
                <>
                  <StateTag state={ipsRow.included ? 'included' : 'excluded'} label={ipsRow.included ? 'Included' : 'Excluded'} />
                  <InspectorSection title="IPS terms">
                    <KeyValueList
                      items={[
                        { key: `${A} contribution`, value: fixed(ipsRow.aContribution), mono: true },
                        { key: `${B} contribution`, value: fixed(ipsRow.bContribution), mono: true },
                        { key: `Difference ${A} − ${B}`, value: ipsRow.difference === null ? '— (excluded, not 0)' : signed(ipsRow.difference), mono: true },
                        { key: 'Supported A / B', value: `${ipsRow.aSupported ? 'yes' : 'no'} / ${ipsRow.bSupported ? 'yes' : 'no'}` },
                      ]}
                    />
                    {!ipsRow.included ? <p className={styles.reason}>{exclusionReason(ipsRow)}</p> : null}
                  </InspectorSection>
                  {snipsRow ? (
                    <InspectorSection title="SNIPS terms (numerator / weight)">
                      <KeyValueList
                        items={[
                          { key: A, value: `${fixed(snipsRow.aNumerator)} / ${fixed(snipsRow.aWeight)}`, mono: true },
                          { key: B, value: `${fixed(snipsRow.bNumerator)} / ${fixed(snipsRow.bWeight)}`, mono: true },
                        ]}
                      />
                    </InspectorSection>
                  ) : null}
                  <p className={evalStyles.note}>
                    <Link to={`/evaluation?source=live&reward=${params.reward}&task=${encodeURIComponent(ipsRow.taskId)}`}>Same task in Evaluation</Link>
                  </p>
                </>
              ) : null}
            </Inspector>
          }
        >
          <Span cols={12}>
            <Panel
              title="Task-level pairing"
              description={isSnips ? 'SNIPS (numerator, weight) per task for both policies. SNIPS’s Δ is a ratio of sums over included tasks — never a mean of per-task ratios, so no per-task SNIPS value exists.' : 'IPS contribution per task for both policies, as paired by evaluation/significance.py. An excluded task is shown with its reason, never as a zero difference.'}
            >
              {isSnips ? (
                <DataTable
                  idBase="live-inf-snips-rows"
                  caption="SNIPS per-task (numerator, weight) pairs for M10 and B0."
                  captionHidden
                  columns={snipsColumns}
                  rows={data.snips.tasks}
                  getRowId={(r) => r.taskId}
                  selectedId={snipsRow?.taskId ?? null}
                  onSelect={selectTask}
                  rowState={(r) => (r.included ? 'default' : 'excluded')}
                />
              ) : (
                <DataTable
                  idBase="live-inf-ips-rows"
                  caption="IPS per-task contributions for M10 and B0."
                  captionHidden
                  columns={ipsColumns}
                  rows={ipsRows}
                  getRowId={(r) => r.taskId}
                  selectedId={ipsRow?.taskId ?? null}
                  onSelect={selectTask}
                  rowState={(r) => (r.included ? 'default' : 'excluded')}
                />
              )}
            </Panel>
          </Span>
          <Span cols={12}>
            <Disclosure summary="Method & limitations">
              <ul>
                <li>Every number comes from evaluation/significance.py’s compare_ips / compare_snips, called unchanged in demo/app.py: a paired bootstrap that resamples whole tasks (the same task indices for both policies), {ipsSig.nBootstrap.toLocaleString()} resamples, seed {ipsSig.seed}, a {Math.round(ipsSig.confidenceLevel * 100)}% percentile interval. No p-value is computed.</li>
                <li>One world, one seed ({data.worldSeed}), {n} evaluable test tasks; across-task independence is assumed by the bootstrap and not verified.</li>
                <li>The estimand is exact logged rank 1 for one worker per task. Under the existing estimator definition an unsupported task contributes 0 to IPS and (0, 0) to SNIPS — so a policy with little support has many structural zeros.</li>
                <li>Support is asymmetric: baseline_v1 is close to B0, so B0 has far more supported tasks than M10. With every M10 contribution at 0, the interval reflects B0’s estimate alone.</li>
                <li>SNIPS is a ratio of sums: finite-sample biased, and a resample whose weight sum is 0 is undefined (counted as an undefined replicate, never 0).</li>
                <li>Rating is defined only for a rated, completed booking; tasks without one are excluded from IPS pairing, and SNIPS is undefined when no supported task has a rating.</li>
                <li>No histogram: significance.py does not expose its bootstrap resamples, and this screen does not recompute them.</li>
                <li>DR is not compared: the existing outcome model is rank-blind and its residual correction unclipped, so it is not valid for this rank-1 estimand.</li>
                <li>M10’s history features (smoothed_reputation, completion_rate, contact_booking_conversion) come from interactions logged under baseline_v1 — a feedback loop this comparison does not correct.</li>
              </ul>
            </Disclosure>
          </Span>
        </Workbench>
      </SourcePanels>
    </StageFrame>
  )
}

/** The fixture's bootstrap detail list, without a histogram — every value is
 * a SignificanceEstimate field as served. */
function SignificanceDetails({ estimator, sig }: { estimator: 'ips' | 'snips'; sig: SignificanceEstimate }) {
  return (
    <div className={styles.hero}>
      <KeyValueList
        columns={2}
        label={`${LABEL[estimator]} paired bootstrap details`}
        items={[
          { key: `Point estimate Δ (${A} − ${B})`, value: Number.isFinite(sig.estimate) ? signed(sig.estimate) : 'undefined', mono: true },
          { key: `${Math.round(sig.confidenceLevel * 100)}% interval`, value: interval(sig), mono: true, hint: sig.method },
          { key: 'Standard error', value: Number.isFinite(sig.standardError) ? fixed(sig.standardError) : 'undefined', mono: true },
          { key: 'Confidence level', value: String(sig.confidenceLevel), mono: true },
          { key: 'Tasks paired (n)', value: String(sig.nTasks), mono: true, hint: 'aligned, non-excluded task pairs — the resampling unit' },
          { key: 'Excluded from pairing', value: String(sig.excludedTaskCount), mono: true },
          { key: 'Bootstrap resamples', value: sig.nBootstrap.toLocaleString(), mono: true },
          { key: 'Undefined replicates', value: `${sig.nanReplicateCount} of ${sig.nBootstrap.toLocaleString()}`, mono: true, hint: estimator === 'snips' ? 'resamples whose ratio was undefined (zero weight sum) — never counted as 0' : 'always 0 for a mean-based comparison' },
          { key: 'Seed', value: String(sig.seed), mono: true },
        ]}
      />
    </div>
  )
}
