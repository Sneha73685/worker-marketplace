import { useCallback } from 'react'
import type { ReactNode } from 'react'
import { StageFrame } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { SegmentedControl } from '../../ui/SegmentedControl'
import { EntityPicker } from '../../ui/EntityPicker'
import { Disclosure } from '../../ui/Disclosure'
import { BehaviorFunnel } from '../../instruments/BehaviorFunnel'
import { useResource } from '../../lib/hooks/useResource'
import { computeFunnelDiagnostics, computeRatingDistribution, getRankingModelOptions, loadBehaviorTask, loadPooledBehavior } from '../../lib/api'
import type { RankingModelId } from '../../lib/types'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { useFixtureTask } from '../shared/useFixtureTask'
import { CarriedMismatch } from '../shared/CarriedMismatch'
import { fixtureTaskOption } from '../shared/taskOptions'
import { useReference } from '../shared/useReference'
import { SourcePanels } from '../shared/SourceTabs'
import { ExposedPopulationPanel, JourneyInspector, RatingPanel } from './BehaviorViews'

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
 * 05 Behavior — Fixture tab, B0/B1. What happened after exposure over the
 * six authored fixture tasks: the observed funnel with step drop-off, and
 * one exposed worker's realized journey. The population is Exposure's
 * exposed population — never a second exposure.
 */
export function FixtureBehavior({ tabs, tabsId }: { tabs: ReactNode; tabsId: string }) {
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
  const onSelect = (worker: string | null) => setParams({ worker }, { replace: true })

  const scope = isTask ? (bt ? `Task ${bt.taskId}, ${bt.candidates.length} exposed` : 'Task') : `Pooled across ${pooled.data?.taskCount ?? tasks.length} fixture tasks`

  return (
    <StageFrame
      stageId="behavior"
      scopeNote
      provenance={[{ kind: 'fixture', source: 'lib/mock-data/behavior.ts', fields: [{ key: 'Policy', value: 'baseline_v1' }], note: 'interactions per canonical-architecture.md §5' }]}
      context={
        <>
          {tabs}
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
      <SourcePanels idBase={tabsId} value="fixture">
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
              {isTask && bt ? <ExposedPopulationPanel bt={bt} selectedWorkerId={params.worker} onSelect={onSelect} /> : null}
              {distribution ? <RatingPanel distribution={distribution} highlighted={isTask ? (selected?.interaction?.rating ?? null) : null} /> : null}
            </>
          }
          inspector={isTask ? <JourneyInspector selected={selected} onClose={() => onSelect(null)} /> : undefined}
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
      </SourcePanels>
    </StageFrame>
  )
}
