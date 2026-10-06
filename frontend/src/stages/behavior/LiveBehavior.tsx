import { useCallback, useEffect } from 'react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { StageFrame } from '../../shell/StageFrame'
import type { StageProvenance } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { SegmentedControl } from '../../ui/SegmentedControl'
import { EntityPicker } from '../../ui/EntityPicker'
import { Disclosure } from '../../ui/Disclosure'
import { EmptyState, ErrorState, LoadingState } from '../../ui/StateViews'
import { Term } from '../../ui/Term'
import { BehaviorFunnel } from '../../instruments/BehaviorFunnel'
import { useResource } from '../../lib/hooks/useResource'
import { computeFunnelDiagnostics, computeRatingDistribution, liveBehaviorTask, loadLiveExposureTask, LIVE_EXPOSURE_MODEL_OPTIONS } from '../../lib/api'
import type { LiveExposureModelId } from '../../lib/api'
import { splitLabel } from '../../lib/format'
import { liveProvenance } from '../../lib/derive/provenance'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { useStageContext } from '../../state/StageContext'
import { liveTaskOption } from '../shared/taskOptions'
import { useReference } from '../shared/useReference'
import { useLiveTask } from '../shared/useLiveTask'
import { SourcePanels } from '../shared/SourceTabs'
import { ExposedPopulationPanel, JourneyInspector, RatingPanel } from './BehaviorViews'

const PARAMS = {
  model: enumParam(['m10', 'b0'] as const, 'm10'),
  task: stringParam,
  worker: stringParam,
}

/**
 * 05 Behavior — Live tab. What the live seed-301 world logged after
 * baseline_v1 exposed workers for one task: the observed funnel and each
 * exposed worker's realized journey, from interactions.parquet via
 * GET /api/exposure/<task_id> — the same exposed population Exposure shows.
 * The selected model (M10 by default, or B0) only labels each worker's
 * counterfactual rank; it changed nothing that was observed.
 */
export function LiveBehavior({ tabs, tabsId }: { tabs: ReactNode; tabsId: string }) {
  const [params, setParams] = useStageParams(PARAMS)
  const carried = useStageContext()
  const { zones, categories } = useReference()
  const setTask = useCallback((next: { task: string; worker: string | null }) => setParams(next, { replace: true }), [setParams])
  const { tasks, task } = useLiveTask(params.task, setTask)
  const record = useResource(
    (signal) => (params.task ? loadLiveExposureTask(params.task, signal) : { data: undefined, source: 'live' as const, meta: {}, status: 'loading' as const }),
    [params.task],
  )

  // Publish the worker only once a task is resolved: before that, the
  // carried worker is still waiting to be adopted by useLiveTask's default.
  useEffect(() => {
    if (params.task) carried.carryWorker(params.worker)
    // carried.carryWorker is stable
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params.task, params.worker])

  const rec = record.status === 'ready' ? record.data : undefined
  const bt = rec ? liveBehaviorTask(rec, params.model) : undefined
  const diag = bt ? computeFunnelDiagnostics(bt.candidates) : null
  const distribution = bt ? computeRatingDistribution(bt.candidates) : null
  const selected = bt?.candidates.find((c) => c.workerId === params.worker) ?? null
  const onSelect = (worker: string | null) => setParams({ worker }, { replace: true })

  const provenance: StageProvenance[] = [
    {
      kind: liveProvenance(params.task ? record.status : tasks.status),
      source: 'demo/app.py',
      fields: [
        ...(rec ? [{ key: 'World', value: rec.worldId.slice(0, 8), title: rec.worldId }] : []),
        { key: 'Outcomes', value: 'observed, interactions.parquet' },
      ],
    },
  ]

  let funnel
  if (!params.task) {
    funnel = tasks.status === 'error' ? <ErrorState title="The live task list could not be loaded." message={tasks.error} onRetry={tasks.retry} /> : <LoadingState label="Loading the live demo world’s tasks…" />
  } else if (record.status === 'loading') {
    funnel = <LoadingState label={`Loading the observed outcomes for ${params.task}…`} />
  } else if (record.status === 'error') {
    funnel = <ErrorState title={`The observed outcomes for ${params.task} could not be loaded.`} message={record.error} onRetry={record.retry} />
  } else if (rec && rec.candidatePoolSize === 0) {
    funnel = (
      <EmptyState title={`W(q) is empty for ${params.task}.`}>
        No worker was eligible, so nobody was exposed and no behavior was logged.{' '}
        <Link to={`/candidates?task=${encodeURIComponent(params.task)}`}>See the rule in Candidates</Link>.
      </EmptyState>
    )
  } else if (bt && diag) {
    funnel = <BehaviorFunnel counts={diag.counts} rates={diag.rates} scopeLabel={`Task ${bt.taskId}, ${bt.candidates.length} exposed`} />
  }

  return (
    <StageFrame
      stageId="behavior"
      provenance={provenance}
      context={
        <>
          {tabs}
          <SegmentedControl label="Model" options={LIVE_EXPOSURE_MODEL_OPTIONS} value={params.model} onChange={(model: LiveExposureModelId) => setParams({ model })} />
          <EntityPicker
            label="Task"
            groups={[
              {
                id: 'live',
                label: 'Live tasks · demo world',
                source: 'live',
                status: tasks.status,
                error: tasks.error,
                onRetry: tasks.retry,
                options: (tasks.data ?? []).map((t) => liveTaskOption(t, zones, categories)),
              },
            ]}
            value={params.task}
            onChange={(id) => setParams({ task: id, worker: null })}
            placeholder={tasks.status === 'loading' ? 'Loading live tasks…' : 'Select a task'}
            valueFallback={params.task ? <span className="num">{params.task}</span> : undefined}
          />
          <ContextGroup>
            {task ? <ContextFact label="Split" value={splitLabel(task.split)} /> : null}
            {rec ? (
              <>
                <ContextFact label="Logging policy" value={rec.policy.policyId} />
                <ContextFact label={<Term term="W(q)" />} value={rec.candidatePoolSize} />
              </>
            ) : null}
            {params.task ? (
              <Link to={`/exposure?task=${encodeURIComponent(params.task)}`} className="context-link">
                Same task in Exposure
              </Link>
            ) : null}
          </ContextGroup>
        </>
      }
    >
      <SourcePanels idBase={tabsId} value="live">
        <Workbench
          instrument={
            <>
              <Panel emphasis="primary" title="Observed customer funnel" description="Logged outcomes for the workers baseline_v1 actually exposed — realized behavior, not a causal effect of either model.">
                {funnel}
              </Panel>
              {bt && bt.candidates.length > 0 ? <ExposedPopulationPanel bt={bt} selectedWorkerId={params.worker} onSelect={onSelect} /> : null}
              {distribution && bt && bt.candidates.length > 0 ? <RatingPanel distribution={distribution} highlighted={selected?.interaction?.rating ?? null} /> : null}
            </>
          }
          inspector={<JourneyInspector selected={selected} onClose={() => onSelect(null)} />}
        >
          <Span cols={12}>
            <Disclosure summary="Method & limitations">
              <ul>
                <li>Observed funnel under baseline_v1 — realized behavior from the live demo world’s interactions.parquet, not a causal effect of M10 or B0. Neither model chose who was exposed; the Model control only labels each worker’s counterfactual rank.</li>
                <li>The population is exactly Exposure’s exposed population for this task (same logged record), never a second exposure.</li>
                <li>Rates follow evaluation/funnel_metrics.py exactly: view rate is over exposed, not over the full candidate pool.</li>
                <li>funnel_depth has no separately observable “examined” level; examination happens inside the simulator but is never recorded, so no such stage is shown. An impression that never progressed is depth 0.</li>
                <li>One task’s exposed population — at most top-N workers, far too few to read as population rates.</li>
              </ul>
            </Disclosure>
          </Span>
        </Workbench>
      </SourcePanels>
    </StageFrame>
  )
}
