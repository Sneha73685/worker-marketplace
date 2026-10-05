import { useCallback } from 'react'
import { StageFrame } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { SegmentedControl } from '../../ui/SegmentedControl'
import { EntityPicker } from '../../ui/EntityPicker'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { Readout, ReadoutRow } from '../../ui/Readout'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { ChartTableToggle } from '../../ui/ChartTableToggle'
import { Disclosure } from '../../ui/Disclosure'
import { BehaviorFunnel } from '../../instruments/BehaviorFunnel'
import { BehaviorJourney } from '../../instruments/BehaviorJourney'
import { RatingBars } from '../../instruments/RatingBars'
import { useResource } from '../../lib/hooks/useResource'
import { computeFunnelDiagnostics, computeRatingDistribution, getRankingModelOptions, loadBehaviorTask, loadPooledBehavior } from '../../lib/api'
import { fixed, pad } from '../../lib/format'
import { terminalStage } from '../../lib/derive'
import type { BehaviorCandidate, RankingModelId } from '../../lib/types'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { useFixtureTask } from '../shared/useFixtureTask'
import { CarriedMismatch } from '../shared/CarriedMismatch'
import { fixtureTaskOption } from '../shared/taskOptions'
import { useReference } from '../shared/useReference'

const PARAMS = {
  view: enumParam(['task', 'pooled'] as const, 'task'),
  model: enumParam(['b0', 'b1'] as const, 'b1'),
  task: stringParam,
  worker: stringParam,
}

const VIEW_OPTIONS = [
  { value: 'task' as const, label: 'Per task' },
  { value: 'pooled' as const, label: 'Pooled' },
]

/**
 * 05 Behavior — fixture, B0/B1. What happened after exposure: the observed
 * funnel with step drop-off, and one exposed worker's realized journey.
 * The population is Exposure's exposed population — never a second exposure.
 */
export function BehaviorStage() {
  const [params, setParams] = useStageParams(PARAMS)
  const { zones, categories } = useReference()
  const modelOptions = getRankingModelOptions()
  const setTask = useCallback((task: string, replace: boolean) => setParams({ task, worker: null }, { replace }), [setParams])
  const { tasks, task, mismatch } = useFixtureTask(params.task, setTask)

  const behavior = useResource(() => loadBehaviorTask(task?.taskId ?? '', params.model), [task?.taskId, params.model])
  const pooled = useResource(() => loadPooledBehavior(params.model), [params.model])
  const bt = behavior.data
  const isTask = params.view === 'task'
  const diag = bt ? computeFunnelDiagnostics(bt.candidates) : null
  const counts = isTask ? diag?.counts : pooled.data?.counts
  const rates = isTask ? diag?.rates : pooled.data?.rates
  const distribution = isTask ? (bt ? computeRatingDistribution(bt.candidates) : null) : (pooled.data?.ratingDistribution ?? null)
  const selected = bt?.candidates.find((c) => c.workerId === params.worker) ?? null

  const columns: Column<BehaviorCandidate>[] = [
    { key: 'worker', header: 'Worker', entity: true, render: (c) => c.workerId, sortValue: (c) => c.workerId },
    { key: 'exp', header: 'Exposure rank', align: 'num', render: (c) => pad(c.exposureRank), sortValue: (c) => c.exposureRank },
    { key: 'model', header: 'Model rank', align: 'num', render: (c) => pad(c.modelRank), sortValue: (c) => c.modelRank },
    { key: 'prop', header: 'π', align: 'num', render: (c) => fixed(c.propensity), sortValue: (c) => c.propensity },
    { key: 'terminal', header: 'Observed outcome', render: (c) => terminalStage(c), sortValue: (c) => c.interaction?.funnelDepth ?? -1 },
  ]

  const scope = isTask ? (bt ? `Task ${bt.taskId}, ${bt.candidates.length} exposed` : 'Task') : `Pooled across ${pooled.data?.taskCount ?? tasks.length} fixture tasks`

  return (
    <StageFrame
      stageId="behavior"
      scopeNote
      provenance={[{ kind: 'fixture', source: 'lib/mock-data/behavior.ts', fields: [{ key: 'Policy', value: 'baseline_v1' }], note: 'interactions per canonical-architecture.md §5' }]}
      context={
        <>
          <SegmentedControl label="View" options={VIEW_OPTIONS} value={params.view} onChange={(view) => setParams({ view, worker: null })} />
          <SegmentedControl label="Model" options={modelOptions} value={params.model} onChange={(model: RankingModelId) => setParams({ model, worker: null })} />
          {isTask ? (
            <EntityPicker
              label="Task"
              groups={[{ id: 'fixture', label: 'Fixture tasks · B0/B1', source: 'fixture', status: 'ready', options: tasks.map((t) => fixtureTaskOption(t, zones, categories)) }]}
              value={task?.taskId ?? null}
              onChange={(id) => setTask(id, false)}
              valueFallback={params.task ? <span className="num">{params.task} (not in fixture)</span> : undefined}
            />
          ) : null}
          {bt ? (
            <ContextGroup>
              <ContextFact label="Logging policy" value={bt.policy.policyId} />
            </ContextGroup>
          ) : null}
        </>
      }
    >
      <Workbench
        instrument={
          <>
            <Panel emphasis="primary" title="Observed customer funnel">
              {isTask && mismatch ? (
                <CarriedMismatch carried={mismatch.carried} stageLabel="Behavior" nearest={mismatch.nearest} onUseNearest={() => mismatch.nearest && setTask(mismatch.nearest.taskId, false)} />
              ) : counts && rates ? (
                <BehaviorFunnel counts={counts} rates={rates} scopeLabel={scope} />
              ) : null}
            </Panel>
            {isTask && bt ? (
              <Panel title={`Exposed population · ${bt.taskId}`}>
                <DataTable
                  idBase="exposed-population"
                  caption="Every worker the exposure policy exposed for this task, with its observed outcome."
                  captionHidden
                  columns={columns}
                  rows={bt.candidates}
                  getRowId={(c) => c.workerId}
                  selectedId={params.worker}
                  onSelect={(worker) => setParams({ worker }, { replace: true })}
                  initialSort={{ key: 'exp', direction: 'ascending' }}
                />
              </Panel>
            ) : null}
            {distribution ? (
          <Panel title="Rating distribution" description="Ratings exist only for completed bookings, and not every completion has one.">
            {distribution ? (
              <ChartTableToggle
                label="Ratings"
                chartLabel="Bars"
                chart={<RatingBars distribution={distribution} highlighted={isTask ? (selected?.interaction?.rating ?? null) : null} />}
                table={
                  <DataTable
                    idBase="ratings-table"
                    caption="Count of rated completions per rating value."
                    columns={[
                      { key: 'r', header: 'Rating', entity: true, render: (r: { v: number; n: number }) => r.v },
                      { key: 'n', header: 'Completions', align: 'num', render: (r: { v: number; n: number }) => r.n },
                    ]}
                    rows={([1, 2, 3, 4, 5] as const).map((v) => ({ v, n: distribution[v] }))}
                    getRowId={(r) => String(r.v)}
                  />
                }
              />
            ) : null}
          </Panel>
            ) : null}
          </>
        }
        inspector={
          isTask ? (
            <Inspector
              label="Journey inspector"
              open={selected !== null}
              onClose={() => setParams({ worker: null }, { replace: true })}
              selectionKey={selected?.workerId}
              title={selected?.workerId}
              subtitle={selected ? terminalStage(selected) : undefined}
              announcement={selected ? `Inspecting ${selected.workerId}: ${terminalStage(selected)}` : undefined}
              empty={<p>Select a worker in the exposed population to see its observed path from exposure to outcome.</p>}
            >
              {selected ? (
                <>
                  <ReadoutRow label="Exposure">
                    <Readout label="Model rank" value={pad(selected.modelRank)} detail={selected.modelShown ? 'model-shown' : 'not model-shown'} />
                    <Readout label="Exposure rank" value={pad(selected.exposureRank)} />
                    <Readout label="Propensity π" value={fixed(selected.propensity)} tone="uncertainty" />
                  </ReadoutRow>
                  <InspectorSection title="Observed path">
                    <BehaviorJourney candidate={selected} />
                  </InspectorSection>
                </>
              ) : null}
            </Inspector>
          ) : undefined
        }
      >
        <Span cols={12}>
          <Disclosure summary="Method & limitations">
            <ul>
              <li>Observed funnel under baseline_v1 — realized behavior, not a causal effect of the selected model.</li>
              <li>Rates follow evaluation/funnel_metrics.py exactly: view rate is over exposed, not over the full candidate pool.</li>
              <li>funnel_depth has no separately observable “examined” level; examination happens inside the simulator but is never recorded, so no such stage is shown.</li>
              <li>“No observed interaction” (no row logged) is a distinct state from “impression only” (depth 0).</li>
              <li>Six authored fixture tasks — far too few to read as population rates.</li>
            </ul>
          </Disclosure>
        </Span>
      </Workbench>
    </StageFrame>
  )
}
