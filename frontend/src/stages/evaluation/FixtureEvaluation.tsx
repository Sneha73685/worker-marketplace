import type { ReactNode } from 'react'
import { StageFrame } from '../../shell/StageFrame'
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
import { LoadingState } from '../../ui/StateViews'
import { Term } from '../../ui/Term'
import { EstimateScale } from '../../instruments/EstimateScale'
import { TaskSupportStrip } from '../../instruments/TaskSupportStrip'
import { SUPPORT_LABEL, SUPPORT_TAG } from '../../instruments/helpers'
import type { SupportState } from '../../instruments/helpers'
import { useResource } from '../../lib/hooks/useResource'
import { getRankingModelOptions, loadPolicyEvaluation, loadPooledBehavior, REWARD_KIND_LABEL } from '../../lib/api'
import { fixed, pct } from '../../lib/format'
import type { RankingModelId, RewardKind, TaskIPSEstimate } from '../../lib/types'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { SourcePanels } from '../shared/SourceTabs'
import styles from './Evaluation.module.css'

const PARAMS = {
  model: enumParam(['b0', 'b1'] as const, 'b1'),
  reward: enumParam(['booking', 'completion', 'rating'] as const, 'booking'),
  task: stringParam,
}

const REWARD_OPTIONS: { value: RewardKind; label: string }[] = [
  { value: 'booking', label: 'Booking' },
  { value: 'completion', label: 'Completion' },
  { value: 'rating', label: 'Rating' },
]

function supportState(t: TaskIPSEstimate): SupportState {
  if (!t.targetAction) return 'no_target'
  if (!t.supported) return 'unsupported'
  if (t.reward === null) return 'reward_undefined'
  return 'supported'
}

function supportReason(t: TaskIPSEstimate): string {
  switch (supportState(t)) {
    case 'no_target':
      return 'No target action could be identified for this task, so it is not evaluated.'
    case 'unsupported':
      return `The logging policy did not expose the target worker at target rank ${t.targetAction?.targetRank ?? '—'}. IPS counts it as a 0 contribution; SNIPS adds nothing.`
    case 'reward_undefined':
      return 'The target action was logged, but no reward is defined for it under this reward kind. Excluded from the IPS denominator — never counted as 0.'
    default:
      return 'The logging policy exposed the target worker at the target rank, and the reward was observed.'
  }
}

/**
 * 06 Evaluation — Fixture tab, B0/B1. Support first (how much logged
 * evidence the target policy has), then IPS, SNIPS and DR as series on one
 * shared estimate scale, with the observed logged rate as a separate
 * reference. The DR r̂ values here are authored fixture values, not the
 * output of a fitted model.
 */
export function FixtureEvaluation({ tabs, tabsId }: { tabs: ReactNode; tabsId: string }) {
  const [params, setParams] = useStageParams(PARAMS)
  const modelOptions = getRankingModelOptions()
  const res = useResource(() => loadPolicyEvaluation(params.model, params.reward), [params.model, params.reward])
  const behavior = useResource(() => loadPooledBehavior(params.model), [params.model])
  if (!res.data || !behavior.data) {
    return (
      <StageFrame stageId="evaluation" scopeNote provenance={[{ kind: 'fixture', source: 'lib/api/policyEvaluation.ts' }]}>
        <LoadingState label="Computing IPS, SNIPS and DR over the fixture tasks…" />
      </StageFrame>
    )
  }
  const result = res.data
  const b = behavior.data
  const rewardLabel = REWARD_KIND_LABEL[params.reward]
  const ips = result.ips

  const observed =
    params.reward === 'booking'
      ? { label: 'Observed booking rate', value: b.rates.bookingRateOverExposed }
      : params.reward === 'completion'
        ? { label: 'Observed completion rate', value: b.rates.completionRateOverExposed }
        : { label: 'Observed mean rating', value: b.rates.meanRating }

  const states = ips.taskEstimates.map((t) => ({ taskId: t.taskId, state: supportState(t) }))
  const selected = ips.taskEstimates.find((t) => t.taskId === params.task) ?? null
  const selectedDr = result.dr?.taskEstimates.find((t) => t.taskId === params.task) ?? null
  const supportRate = ips.evaluatedCount ? ips.supportedCount / ips.evaluatedCount : NaN
  const drReason = `the reward model (models/reward_booking.py) is fit for booking only`

  const keyRows = [
    { key: 'ips', name: 'IPS', notation: 'Σ I·r/π ÷ N', estimate: ips.estimate, normalization: 'population-normalized', support: `${ips.supportedCount} / ${ips.evaluatedCount}` },
    { key: 'snips', name: 'SNIPS', notation: 'Σ I·r/π ÷ Σ I/π', estimate: result.snips.estimate, normalization: 'self-normalized', support: `${result.snips.supportedCount} / ${result.snips.evaluatedCount}` },
    {
      key: 'dr',
      name: 'DR',
      notation: 'r̂ + I/π (r − r̂)',
      estimate: result.dr?.estimate ?? null,
      normalization: result.dr ? 'doubly robust' : `unavailable — ${drReason}`,
      support: result.dr ? `${result.dr.supportedCount} / ${result.dr.evaluatedCount}` : '—',
    },
  ]

  const columns: Column<TaskIPSEstimate>[] = [
    { key: 'task', header: 'Task', entity: true, render: (t) => t.taskId },
    { key: 'target', header: 'Target worker', mono: true, render: (t) => t.targetAction?.workerId ?? '—' },
    { key: 'prop', header: 'π', align: 'num', render: (t) => fixed(t.propensity), sortValue: (t) => t.propensity },
    { key: 'weight', header: 'Weight 1/π', align: 'num', render: (t) => fixed(t.weight, 2), sortValue: (t) => t.weight },
    { key: 'reward', header: 'Reward', align: 'num', render: (t) => (t.reward === null ? '—' : Number.isInteger(t.reward) ? String(t.reward) : t.reward.toFixed(1)), sortValue: (t) => t.reward },
    { key: 'state', header: 'Support', render: (t) => <StateTag state={SUPPORT_TAG[supportState(t)]} label={SUPPORT_LABEL[supportState(t)]} />, sortValue: (t) => supportState(t) },
  ]

  return (
    <StageFrame
      stageId="evaluation"
      scopeNote
      provenance={[{ kind: 'fixture', source: 'lib/api/policyEvaluation.ts', fields: [{ key: 'Logging', value: result.loggingPolicyIds.join(', ') }], note: 'mirrors evaluation/ips.py and dr.py over the six fixture tasks' }]}
      context={
        <>
          {tabs}
          <SegmentedControl label="Target policy" options={modelOptions} value={params.model} onChange={(model: RankingModelId) => setParams({ model, task: null })} />
          <SegmentedControl label="Reward" options={REWARD_OPTIONS} value={params.reward} onChange={(reward) => setParams({ reward, task: null })} />
          <ContextGroup>
            <ContextFact label="Logging policy" value={result.loggingPolicyIds.join(', ')} />
            <ContextFact label="Tasks" value={result.taskCount} />
          </ContextGroup>
        </>
      }
    >
      <SourcePanels idBase={tabsId} value="fixture">
        <Workbench
          instrument={
            <Panel
              emphasis="primary"
              title={`${result.targetPolicyName} as the target policy · ${rewardLabel.toLowerCase()} reward`}
              description="The target policy is the one whose value we want; the logging policy generated the data. Read the support first — every estimate below can use only the supported tasks."
            >
              <div className={styles.stack}>
                <section aria-labelledby="support-h" className={styles.section}>
                  <h3 id="support-h" className={styles.h3}>
                    1 · Support
                  </h3>
                  <TaskSupportStrip states={states} selectedTaskId={params.task} onSelect={(task) => setParams({ task }, { replace: true })} />
                  <ReadoutRow label="Support diagnostics">
                    <Readout label="Support rate" value={pct(supportRate)} detail="supported / evaluated" />
                    <Readout label={'Effective sample size'} value={fixed(ips.effectiveSampleSize, 2)} detail={<><Term term="ESS" /> under inverse-propensity weighting</>} />
                    <Readout label="Max weight" value={fixed(ips.maximumWeight, 2)} detail="1 / lowest supported π" tone="uncertainty" />
                  </ReadoutRow>
                </section>
                <section aria-labelledby="estimates-h" className={styles.section}>
                  <h3 id="estimates-h" className={styles.h3}>
                    2 · Estimates on one scale
                  </h3>
                  <EstimateScale
                    estimates={[
                      { key: 'ips', label: 'IPS', value: Number.isFinite(ips.estimate) ? ips.estimate : null },
                      { key: 'snips', label: 'SNIPS', value: Number.isFinite(result.snips.estimate) ? result.snips.estimate : null },
                      { key: 'dr', label: 'DR', value: result.dr && Number.isFinite(result.dr.estimate) ? result.dr.estimate : null, unavailableReason: result.dr ? undefined : `${rewardLabel.toLowerCase()} reward: ${drReason}` },
                    ]}
                    observed={Number.isFinite(observed.value) ? observed : null}
                    naturalRange={params.reward === 'rating' ? [1, 5] : [0, 1]}
                  />
                  <DataTable
                    idBase="estimator-key"
                    caption="Estimator key — the exact value behind each mark. Three answers to the same question, not a ranking of which is best."
                    columns={[
                      { key: 'name', header: 'Estimator', entity: true, render: (r: (typeof keyRows)[number]) => <Term term={r.name as 'IPS' | 'SNIPS' | 'DR'} /> },
                      { key: 'notation', header: 'Notation', mono: true, render: (r: (typeof keyRows)[number]) => r.notation },
                      { key: 'estimate', header: 'Estimate', align: 'num', render: (r: (typeof keyRows)[number]) => fixed(r.estimate) },
                      { key: 'norm', header: 'Normalization', render: (r: (typeof keyRows)[number]) => r.normalization },
                      { key: 'support', header: 'Supported / evaluated', align: 'num', render: (r: (typeof keyRows)[number]) => r.support },
                    ]}
                    rows={keyRows}
                    getRowId={(r) => r.key}
                    rowState={(r) => (r.estimate === null ? 'undefined' : 'default')}
                  />
                  {result.dr ? (
                    <p className={styles.note}>
                      DR’s r̂ comes from an outcome model — a booking-probability model (models/reward_booking.py), not a propensity model. In this fixture the r̂ values are authored stand-ins, not predictions from a fitted model. Mean authored r̂ across evaluated tasks: <span className="num">{result.dr.rewardModelPredictionMean.toFixed(3)}</span>.
                    </p>
                  ) : null}
                </section>
              </div>
            </Panel>
          }
          inspector={
            <Inspector
              label="Task evidence"
              open={selected !== null}
              onClose={() => setParams({ task: null }, { replace: true })}
              selectionKey={selected?.taskId}
              title={selected?.taskId}
              subtitle={selected ? SUPPORT_LABEL[supportState(selected)] : undefined}
              announcement={selected ? `Inspecting ${selected.taskId}: ${SUPPORT_LABEL[supportState(selected)]}` : undefined}
              empty={<p>Select a task cell or a row in the support matrix to see what evidence it contributes.</p>}
            >
              {selected ? (
                <>
                  <StateTag state={SUPPORT_TAG[supportState(selected)]} label={SUPPORT_LABEL[supportState(selected)]} />
                  <p className={styles.note}>{supportReason(selected)}</p>
                  <InspectorSection title="IPS / SNIPS terms">
                    <KeyValueList
                      items={[
                        { key: 'Target action', value: selected.targetAction ? `${selected.targetAction.workerId} @ rank ${selected.targetAction.targetRank}` : '—', mono: true },
                        { key: 'Logged propensity π', value: fixed(selected.propensity), mono: true, muted: selected.propensity === null },
                        { key: 'Weight 1/π', value: fixed(selected.weight, 3), mono: true, muted: selected.weight === null },
                        { key: `Reward (${rewardLabel.toLowerCase()})`, value: selected.reward === null ? '—' : String(selected.reward), mono: true, muted: selected.reward === null },
                        { key: 'Weighted reward r/π', value: fixed(selected.weightedReward), mono: true, muted: selected.weightedReward === null },
                        { key: 'In IPS denominator', value: selected.includedInDenominator ? 'yes' : 'no' },
                      ]}
                    />
                  </InspectorSection>
                  {selectedDr ? (
                    <InspectorSection title="DR terms">
                      <KeyValueList
                        items={[
                          { key: 'Model reward r̂', value: fixed(selectedDr.modelReward), mono: true },
                          { key: 'Correction I/π (r − r̂)', value: fixed(selectedDr.correction), mono: true, muted: selectedDr.correction === null },
                          { key: 'Contribution', value: fixed(selectedDr.contribution), mono: true },
                        ]}
                      />
                    </InspectorSection>
                  ) : null}
                </>
              ) : null}
            </Inspector>
          }
        >
          <Span cols={12}>
            <Panel title="Task support matrix" description="Which tasks actually provide the evidence above. A dash is literally absent, never a hidden zero.">
              <DataTable
                idBase="support-matrix"
                caption={`Per-task IPS terms for ${result.targetPolicyName}, ${rewardLabel.toLowerCase()} reward.`}
                captionHidden
                columns={columns}
                rows={ips.taskEstimates}
                getRowId={(t) => t.taskId}
                selectedId={params.task}
                onSelect={(task) => setParams({ task }, { replace: true })}
                rowState={(t) => (supportState(t) === 'supported' ? 'default' : supportState(t) === 'reward_undefined' ? 'undefined' : 'excluded')}
              />
            </Panel>
          </Span>
          <Span cols={12}>
            <Disclosure summary="Method & limitations">
              <ul>
                <li>Point estimates only. No confidence interval, bootstrap or significance claim is made here — that belongs to Inference.</li>
                <li>No oracle (true suitability) value is available or compared; evaluation reads logged data only.</li>
                <li>Observed rates are realized logged behavior under baseline_v1; IPS/SNIPS/DR estimate the target policy’s value. Different questions — never the same number by construction.</li>
                <li>DR’s reward model is fit on exposure-selected observational data; its unsupported-task fallback has no propensity-based safety net.</li>
                <li>Six authored fixture tasks — not a statistically meaningful population on their own.</li>
              </ul>
            </Disclosure>
          </Span>
        </Workbench>
      </SourcePanels>
    </StageFrame>
  )
}
