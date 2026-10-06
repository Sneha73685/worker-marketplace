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
import { ExposureLadder } from '../../instruments/ExposureLadder'
import { useResource } from '../../lib/hooks/useResource'
import { computeExposureDiagnostics, liveExposureTask, loadLiveExposureTask, LIVE_EXPOSURE_MODEL_OPTIONS } from '../../lib/api'
import type { LiveExposureModelId } from '../../lib/api'
import { splitLabel } from '../../lib/format'
import { liveProvenance } from '../../lib/derive/provenance'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { useStageContext } from '../../state/StageContext'
import { liveTaskOption } from '../shared/taskOptions'
import { useReference } from '../shared/useReference'
import { useLiveTask } from '../shared/useLiveTask'
import { SourcePanels } from '../shared/SourceTabs'
import { topNNote } from '../shared/topNNote'
import { ExposureInspector, ExposureTaskPanels } from './ExposureTaskView'
import { exposedPropensityPoints } from './points'

const PARAMS = {
  model: enumParam(['m10', 'b0'] as const, 'm10'),
  task: stringParam,
  worker: stringParam,
}

/**
 * 04 Exposure — Live tab. The live seed-301 world's ACTUAL logged
 * baseline_v1 exposure for one task (GET /api/exposure/<task_id>), beside
 * the counterfactual ranking of the same W(q) by M10 (default) or B0. The
 * same task and worker carry in from Ranking; no fixture task is ever
 * substituted.
 */
export function LiveExposure({ tabs, tabsId }: { tabs: ReactNode; tabsId: string }) {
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

  const modelLabel = LIVE_EXPOSURE_MODEL_OPTIONS.find((m) => m.value === params.model)?.label ?? params.model
  const rec = record.status === 'ready' ? record.data : undefined
  const et = rec ? liveExposureTask(rec, params.model) : undefined
  const diag = et ? computeExposureDiagnostics(et.candidates) : null
  const selected = et?.candidates.find((c) => c.workerId === params.worker) ?? null
  const taskPoints = exposedPropensityPoints(et?.candidates ?? [])
  const note = rec ? topNNote(rec.candidatePoolSize, rec.policy.topN) : null
  const onSelect = (worker: string | null) => setParams({ worker }, { replace: true })

  const provenance: StageProvenance[] = [
    {
      kind: liveProvenance(params.task ? record.status : tasks.status),
      source: 'demo/app.py',
      fields: [
        ...(rec ? [{ key: 'World', value: rec.worldId.slice(0, 8), title: rec.worldId }] : []),
        { key: 'Exposure', value: 'actual logged baseline_v1' },
        { key: 'Ranking', value: 'counterfactual' },
      ],
    },
  ]

  let body
  if (!params.task) {
    body = tasks.status === 'error' ? <ErrorState title="The live task list could not be loaded." message={tasks.error} onRetry={tasks.retry} /> : <LoadingState label="Loading the live demo world’s tasks…" />
  } else if (record.status === 'loading') {
    body = <LoadingState label={`Loading the logged exposure for ${params.task}…`} />
  } else if (record.status === 'error') {
    body = <ErrorState title={`The logged exposure for ${params.task} could not be loaded.`} message={record.error} onRetry={record.retry} />
  } else if (et && et.candidates.length === 0) {
    body = (
      <EmptyState title={`W(q) is empty for ${params.task}.`}>
        No worker passes the observable eligibility rule for this task, so nothing was ranked and nothing was exposed.{' '}
        <Link to={`/candidates?task=${encodeURIComponent(params.task)}`}>See the rule in Candidates</Link>.
      </EmptyState>
    )
  } else if (et) {
    body = <ExposureLadder candidates={et.candidates} topN={et.policy.topN} modelLabel={modelLabel} policyId={et.policy.policyId} selectedWorkerId={params.worker} onSelect={onSelect} />
  }

  return (
    <StageFrame
      stageId="exposure"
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
                <ContextFact label={<Term term="ε" />} value={rec.policy.epsilon.toFixed(2)} />
                <ContextFact label={<Term term="top-N" />} value={rec.policy.topN} />
                <ContextFact label={<Term term="W(q)" />} value={rec.candidatePoolSize} />
              </>
            ) : null}
            {params.task ? (
              <Link to={`/ranking?task=${encodeURIComponent(params.task)}`} className="context-link">
                Same task in Ranking
              </Link>
            ) : null}
          </ContextGroup>
        </>
      }
    >
      <SourcePanels idBase={tabsId} value="live">
        <Workbench
          instrument={
            <Panel
              emphasis="primary"
              title={params.task ? `${modelLabel} ranking vs actual logged exposure · ${params.task}` : 'Model ranking vs actual logged exposure'}
              description={
                <>
                  Left: {modelLabel}’s ranking of W(q) — a counterfactual; its <Term term="top-N" /> is what it would show. Right: what baseline_v1 actually exposed, as logged. The exposure is the same whichever model you read it through.
                  {note ? <> {note}</> : null}
                </>
              }
            >
              {body}
            </Panel>
          }
          inspector={<ExposureInspector selected={selected} topN={et?.policy.topN} modelLabel={modelLabel} taskPoints={taskPoints} onClose={() => onSelect(null)} />}
        >
          {et && diag && et.candidates.length > 0 ? <ExposureTaskPanels et={et} diag={diag} taskPoints={taskPoints} selectedWorkerId={params.worker} onSelect={onSelect} /> : null}
          <Span cols={12}>
            <Disclosure summary="Method & limitations">
              <ul>
                <li>Actual exposure is the live demo world’s own logged baseline_v1 event, reconstructed by experiments/run_multi.py’s compute_world_actual_exposure and verified equal to the persisted interactions before it is served. It is never derived from M10’s or B0’s ranking.</li>
                <li>Model-shown means inside the selected model’s top-N — what that model would have shown. Neither model chose what was exposed; switching models changes what counts as model-shown, never what was exposed.</li>
                <li>Propensities are the logged π(w, r | q) of the ε-mixture policy, computed by simulator/exposure_policy.py; this screen never re-derives them. A candidate that was not exposed has no propensity — shown as “—”, never 0.</li>
                <li>One task at a time: W(q) here is at most a few dozen workers, and the top-N binds only when |W(q)| exceeds it. The project’s population-scale characterization of this policy is the M24 exposure-bias milestone (Brief).</li>
                <li>Split matters for M10: it was fit on the train split’s logged outcomes, so its ranking of a train task is in-sample.</li>
              </ul>
            </Disclosure>
          </Span>
        </Workbench>
      </SourcePanels>
    </StageFrame>
  )
}
