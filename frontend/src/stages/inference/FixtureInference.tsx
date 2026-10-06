import type { ReactNode } from 'react'
import { StageFrame } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { Tabs, TabPanel } from '../../ui/Tabs'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { ChartTableToggle } from '../../ui/ChartTableToggle'
import { StateTag } from '../../ui/StateTag'
import { Disclosure } from '../../ui/Disclosure'
import { LoadingState } from '../../ui/StateViews'
import { Term } from '../../ui/Term'
import { BootstrapDistribution } from '../../instruments/BootstrapDistribution'
import { binReplicates, bootstrapDomain } from '../../instruments/helpers'
import { useResource } from '../../lib/hooks/useResource'
import { loadInference, SIGNIFICANCE_LOGGING_POLICY_ID, SIGNIFICANCE_REWARD_KIND } from '../../lib/api'
import { fixed, signed } from '../../lib/format'
import type { ComparisonEstimator, PolicyComparisonResult, SnipsTaskComparisonRow, TaskComparisonRow } from '../../lib/types'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { SourcePanels } from '../shared/SourceTabs'
import styles from './Inference.module.css'

const PARAMS = {
  estimator: enumParam(['ips', 'snips', 'dr'] as const, 'ips'),
  order: enumParam(['b1-b0', 'b0-b1'] as const, 'b1-b0'),
  task: stringParam,
}

const LABEL: Record<ComparisonEstimator, string> = { ips: 'IPS', snips: 'SNIPS', dr: 'DR' }
const TABS_ID = 'inference-estimator'

function exclusionReason(r: TaskComparisonRow, a: string, b: string): string {
  const sides: string[] = []
  if (r.aRewardUndefined) sides.push(`Policy A (${a})`)
  if (r.bRewardUndefined) sides.push(`Policy B (${b})`)
  return sides.length ? `Undefined contribution for ${sides.join(' and ')} — reward undefined for a supported target.` : 'Undefined contribution on at least one side.'
}

/**
 * 07 Inference — Fixture tab, B0/B1. How stable is the estimated difference
 * between two TARGET policies on the same logged data? The paired,
 * task-level bootstrap distribution is the hero; no p-value, no
 * "significant", no stars — the backend computes none.
 */
export function FixtureInference({ tabs: sourceTabs, tabsId }: { tabs: ReactNode; tabsId: string }) {
  const [params, setParams] = useStageParams(PARAMS)
  const swapped = params.order === 'b0-b1'
  const res = useResource(() => loadInference(swapped), [swapped])
  const rewardLabel = SIGNIFICANCE_REWARD_KIND.charAt(0).toUpperCase() + SIGNIFICANCE_REWARD_KIND.slice(1)

  if (!res.data) {
    return (
      <StageFrame stageId="inference" scopeNote provenance={[{ kind: 'fixture', source: 'lib/mock-data/significance.ts' }]}>
        <LoadingState label="Loading the bootstrap fixture…" />
      </StageFrame>
    )
  }
  const data = res.data
  const selected: PolicyComparisonResult = data.comparisons[params.estimator]
  const sig = selected.significance
  const a = selected.policyAName
  const b = selected.policyBName
  const support = data.support[params.estimator]
  const isSnips = params.estimator === 'snips'
  const rows: (TaskComparisonRow | SnipsTaskComparisonRow)[] = isSnips ? data.snipsRows : params.estimator === 'dr' ? data.drRows : data.ipsRows
  const excluded = rows.filter((r) => !r.included).length
  const selectedRow = rows.find((r) => r.taskId === params.task) ?? null

  const tabs = (['ips', 'snips', 'dr'] as const).map((e) => {
    const s = data.comparisons[e].significance
    return {
      value: e,
      label: LABEL[e],
      detail: (
        <span className="num">
          Δ {Number.isFinite(s.estimate) ? signed(s.estimate, 2) : '—'}
          {Number.isFinite(s.confidenceIntervalLow) ? ` [${s.confidenceIntervalLow.toFixed(2)}, ${s.confidenceIntervalHigh.toFixed(2)}]` : ' CI undefined'}
        </span>
      ),
    }
  })

  const ipsColumns: Column<TaskComparisonRow>[] = [
    { key: 'task', header: 'Task', entity: true, render: (r) => r.taskId },
    { key: 'a', header: `A contribution (${a})`, align: 'num', render: (r) => fixed(r.aContribution) },
    { key: 'b', header: `B contribution (${b})`, align: 'num', render: (r) => fixed(r.bContribution) },
    { key: 'd', header: 'Difference', align: 'num', render: (r) => (r.difference === null ? '—' : signed(r.difference)) },
    {
      key: 'state',
      header: 'Pairing',
      render: (r) => (
        <>
          <StateTag state={r.included ? 'included' : 'excluded'} label={r.included ? 'Included' : 'Excluded'} />
          {!r.included ? <span className={styles.reason}>{exclusionReason(r, a, b)}</span> : null}
        </>
      ),
    },
  ]
  const snipsColumns: Column<SnipsTaskComparisonRow>[] = [
    { key: 'task', header: 'Task', entity: true, render: (r) => r.taskId },
    { key: 'an', header: 'A numerator', align: 'num', render: (r) => fixed(r.aNumerator) },
    { key: 'aw', header: 'A weight', align: 'num', render: (r) => fixed(r.aWeight) },
    { key: 'bn', header: 'B numerator', align: 'num', render: (r) => fixed(r.bNumerator) },
    { key: 'bw', header: 'B weight', align: 'num', render: (r) => fixed(r.bWeight) },
    {
      key: 'state',
      header: 'Pairing',
      render: (r) => (
        <>
          <StateTag state={r.included ? 'included' : 'excluded'} label={r.included ? 'Included' : 'Excluded'} />
          {!r.included ? <span className={styles.reason}>No identifiable target action on at least one side.</span> : null}
        </>
      ),
    },
  ]

  return (
    <StageFrame
      stageId="inference"
      scopeNote
      provenance={[{ kind: 'fixture', source: 'lib/mock-data/significance.ts', fields: [{ key: 'Seed', value: String(sig.seed) }, { key: 'Resamples', value: String(sig.nBootstrap) }], note: 'generated by the real evaluation.significance functions' }]}
      context={
        <>
          {sourceTabs}
          <div className={styles.comparison} role="group" aria-label="Policy comparison">
            <span className={styles.policy}>
              <span className={styles.policyRole}>Policy A</span>
              <span className={styles.policyName}>{a}</span>
            </span>
            <span className={styles.delta} aria-hidden="true">
              −
            </span>
            <span className={styles.policy}>
              <span className={styles.policyRole}>Policy B</span>
              <span className={styles.policyName}>{b}</span>
            </span>
            <button type="button" className={styles.swap} onClick={() => setParams({ order: swapped ? 'b1-b0' : 'b0-b1' })}>
              Swap A ↔ B
            </button>
          </div>
          <ContextGroup>
            <ContextFact label="Logging policy" value={SIGNIFICANCE_LOGGING_POLICY_ID} />
            <ContextFact label="Reward" value={rewardLabel} mono={false} />
          </ContextGroup>
        </>
      }
    >
      <SourcePanels idBase={tabsId} value="fixture">
        <Workbench
          instrument={
            <Panel
              emphasis="primary"
              title={
                <>
                  <Term term="Δ" /> = {a} − {b}, paired bootstrap
                </>
              }
              description="Two target policies scored on the SAME logged data; the logging policy did not change. Choose an estimator — each has its own uncertainty."
            >
              <div className={styles.stack}>
                <Tabs idBase={TABS_ID} label="Estimator" variant="cards" tabs={tabs} value={params.estimator} onChange={(estimator) => setParams({ estimator, task: null }, { replace: true })} />
                {(['ips', 'snips', 'dr'] as const).map((e) => (
                  <TabPanel key={e} idBase={TABS_ID} value={e} active={params.estimator === e}>
                    <EstimatorPanel estimator={e} comparison={data.comparisons[e]} />
                  </TabPanel>
                ))}
              </div>
            </Panel>
          }
          inspector={
            <Inspector
              label="Task pair"
              open={selectedRow !== null}
              onClose={() => setParams({ task: null }, { replace: true })}
              selectionKey={selectedRow?.taskId}
              title={selectedRow?.taskId}
              subtitle={selectedRow ? (selectedRow.included ? 'Included in the paired comparison' : 'Excluded from the paired comparison') : undefined}
              announcement={selectedRow ? `Inspecting ${selectedRow.taskId}` : undefined}
              empty={<p>Select a task in the comparison table to see both policies’ contributions for that paired observation.</p>}
            >
              {selectedRow ? (
                <>
                  <StateTag state={selectedRow.included ? 'included' : 'excluded'} label={selectedRow.included ? 'Included' : 'Excluded'} />
                  <InspectorSection title={`${LABEL[params.estimator]} terms`}>
                    {'aContribution' in selectedRow ? (
                      <KeyValueList
                        items={[
                          { key: `A (${a}) contribution`, value: fixed(selectedRow.aContribution), mono: true },
                          { key: `B (${b}) contribution`, value: fixed(selectedRow.bContribution), mono: true },
                          { key: 'Difference', value: selectedRow.difference === null ? '— (excluded, not 0)' : signed(selectedRow.difference), mono: true },
                          { key: 'A supported / B supported', value: `${selectedRow.aSupported ? 'yes' : 'no'} / ${selectedRow.bSupported ? 'yes' : 'no'}` },
                        ]}
                      />
                    ) : (
                      <KeyValueList
                        items={[
                          { key: `A (${a}) numerator / weight`, value: `${fixed(selectedRow.aNumerator)} / ${fixed(selectedRow.aWeight)}`, mono: true },
                          { key: `B (${b}) numerator / weight`, value: `${fixed(selectedRow.bNumerator)} / ${fixed(selectedRow.bWeight)}`, mono: true },
                          { key: 'A supported / B supported', value: `${selectedRow.aSupported ? 'yes' : 'no'} / ${selectedRow.bSupported ? 'yes' : 'no'}` },
                        ]}
                      />
                    )}
                  </InspectorSection>
                </>
              ) : null}
            </Inspector>
          }
        >
          <Span cols={5}>
            <Panel title="Evidence per policy" description="Each policy’s own logged support, before pairing. The uncertainty above depends on it.">
              <DataTable
                idBase="evidence"
                caption={`Support context for ${LABEL[params.estimator]}, per target policy.`}
                columns={[
                  { key: 'metric', header: 'Measure', render: (r: { m: string; a: string; b: string }) => r.m },
                  { key: 'a', header: `A · ${a}`, align: 'num', render: (r: { m: string; a: string; b: string }) => r.a },
                  { key: 'b', header: `B · ${b}`, align: 'num', render: (r: { m: string; a: string; b: string }) => r.b },
                ]}
                rows={[
                  { m: 'Tasks evaluated', a: String(support.a.evaluatedCount), b: String(support.b.evaluatedCount) },
                  { m: 'Target supported', a: String(support.a.supportedCount), b: String(support.b.supportedCount) },
                  { m: 'ESS (IP-weighted)', a: fixed(support.a.effectiveSampleSize, 2), b: fixed(support.b.effectiveSampleSize, 2) },
                  { m: 'Lowest supported π', a: fixed(support.a.lowestSupportedPropensity), b: fixed(support.b.lowestSupportedPropensity) },
                ]}
                getRowId={(r) => r.m}
              />
            </Panel>
          </Span>
          <Span cols={7}>
            <Panel
              title="Task-level comparison"
              description={excluded > 0 ? `${excluded} of ${rows.length} tasks excluded from pairing — shown with the reason, never as a zero difference.` : 'Every aligned task contributed a paired observation.'}
            >
              {isSnips ? (
                <>
                  <DataTable
                    idBase="snips-rows"
                    caption="SNIPS per-task (numerator, weight) pairs for both policies."
                    captionHidden
                    columns={snipsColumns}
                    rows={data.snipsRows}
                    getRowId={(r) => r.taskId}
                    selectedId={params.task}
                    onSelect={(task) => setParams({ task }, { replace: true })}
                    rowState={(r) => (r.included ? 'default' : 'excluded')}
                  />
                  <p className={styles.reason}>SNIPS’s Δ is (ΣA numerator / ΣA weight) − (ΣB numerator / ΣB weight) over included tasks — never a mean of per-task ratios, so no per-task SNIPS value is shown.</p>
                </>
              ) : (
                <DataTable
                  idBase="ips-dr-rows"
                  caption={`${LABEL[params.estimator]} per-task contributions for both policies.`}
                  captionHidden
                  columns={ipsColumns}
                  rows={rows as TaskComparisonRow[]}
                  getRowId={(r) => r.taskId}
                  selectedId={params.task}
                  onSelect={(task) => setParams({ task }, { replace: true })}
                  rowState={(r) => (r.included ? 'default' : 'excluded')}
                />
              )}
            </Panel>
          </Span>
          <Span cols={12}>
            <Disclosure summary="Method & limitations">
              <ul>
                <li>No p-value, significance star or “statistically significant” claim appears anywhere — the backend computes none. “The interval spans zero” describes the interval; it is not a hypothesis test.</li>
                <li>The task is the resampling unit, never a candidate row: a task with many exposed candidates is still one paired observation.</li>
                <li>Swapping A and B negates the estimate, every replicate and the interval exactly (paired bootstrap over the same task indices) — not a second bootstrap run.</li>
                <li>DR is available for booking reward only (models/reward_booking.py is fit for booking), so this stage covers booking only.</li>
                <li>Across-task independence is assumed by the bootstrap and not separately verified. Six synthetic fixture tasks — a demonstration of the method, not production-scale evidence.</li>
              </ul>
            </Disclosure>
          </Span>
        </Workbench>
      </SourcePanels>
    </StageFrame>
  )
}

/**
 * One estimator's tab panel — rendered only while its tab is active
 * (TabPanel unmounts inactive panels), and always from ITS OWN comparison,
 * never the currently-selected one.
 */
function EstimatorPanel({ estimator, comparison }: { estimator: ComparisonEstimator; comparison: PolicyComparisonResult }) {
  const sig = comparison.significance
  const a = comparison.policyAName
  const b = comparison.policyBName
  const valid = comparison.replicates.filter((r): r is number => r !== null && Number.isFinite(r))
  const bins = valid.length ? binReplicates(valid, ...bootstrapDomain(valid, sig.estimate, sig.confidenceIntervalLow, sig.confidenceIntervalHigh)) : []
  return (
    <div className={styles.hero}>
      <ChartTableToggle
        label="Bootstrap distribution"
        chartLabel="Distribution"
        chart={
          <BootstrapDistribution
            replicates={comparison.replicates}
            estimate={sig.estimate}
            ciLow={sig.confidenceIntervalLow}
            ciHigh={sig.confidenceIntervalHigh}
            confidenceLevel={sig.confidenceLevel}
            nBootstrap={sig.nBootstrap}
            nanReplicateCount={sig.nanReplicateCount}
            metricLabel={LABEL[estimator]}
            aLabel={a}
            bLabel={b}
          />
        }
        table={
          <DataTable
            idBase={`bins-${estimator}`}
            caption={`${LABEL[estimator]} Δ bootstrap replicates per bin (${valid.length} valid of ${sig.nBootstrap}).`}
            columns={[
              { key: 'range', header: 'Δ bin', entity: true, render: (bn: { lo: number; hi: number; count: number }) => `${bn.lo.toFixed(3)} to ${bn.hi.toFixed(3)}` },
              { key: 'count', header: 'Replicates', align: 'num', render: (bn: { lo: number; hi: number; count: number }) => bn.count },
            ]}
            rows={bins}
            getRowId={(bn) => bn.lo.toFixed(6)}
            maxHeight={320}
          />
        }
      />
      <KeyValueList
        columns={2}
        label={`${LABEL[estimator]} bootstrap details`}
        items={[
          { key: 'Point estimate Δ', value: signed(sig.estimate), mono: true },
          {
            key: `${Math.round(sig.confidenceLevel * 100)}% interval`,
            value: Number.isFinite(sig.confidenceIntervalLow) ? `[${sig.confidenceIntervalLow.toFixed(3)}, ${sig.confidenceIntervalHigh.toFixed(3)}]` : 'undefined',
            mono: true,
            hint: sig.method,
          },
          { key: 'Standard error', value: fixed(sig.standardError), mono: true },
          { key: 'Bootstrap resamples', value: sig.nBootstrap.toLocaleString(), mono: true },
          { key: 'Valid / undefined replicates', value: `${(sig.nBootstrap - sig.nanReplicateCount).toLocaleString()} / ${sig.nanReplicateCount}`, mono: true },
          { key: 'Seed', value: String(sig.seed), mono: true },
          { key: 'Tasks paired (n)', value: String(sig.nTasks), mono: true, hint: 'aligned, non-excluded task pairs — the resampling unit' },
          { key: 'Excluded from pairing', value: String(sig.excludedTaskCount), mono: true },
        ]}
      />
    </div>
  )
}
