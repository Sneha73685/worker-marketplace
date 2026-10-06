import { useEffect, useMemo } from 'react'
import { Link } from 'react-router-dom'
import { StageFrame } from '../../shell/StageFrame'
import type { StageProvenance } from '../../shell/StageFrame'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Tabs, TabPanel } from '../../ui/Tabs'
import { EntityPicker } from '../../ui/EntityPicker'
import type { PickerGroup } from '../../ui/EntityPicker'
import { useResource } from '../../lib/hooks/useResource'
import { loadFixtureRankingTaskList, loadLiveTasks } from '../../lib/api'
import { useStageParams, optionalEnumParam, enumParam, stringParam } from '../../state/useStageParams'
import { useStageContext } from '../../state/StageContext'
import { fixtureTaskOption, liveTaskOption } from '../shared/taskOptions'
import { liveProvenance } from '../../lib/derive/provenance'
import { splitLabel } from '../../lib/format'
import { useReference } from '../shared/useReference'
import { LiveRanking } from './LiveRanking'
import { FixtureRanking } from './FixtureRanking'

const VIEWS = ['live', 'fixture'] as const
const DISPLAYS = ['ladders', 'shift', 'table'] as const
export type RankingDisplay = (typeof DISPLAYS)[number]

const PARAMS = {
  view: optionalEnumParam(VIEWS),
  task: stringParam,
  worker: stringParam,
  display: enumParam(DISPLAYS, 'ladders'),
}

const TABS_ID = 'ranking-mode'

/**
 * 03 Ranking — the primary redesign screen. Live by default:
 * M10HistoryLGBMRanker (primary, left) vs B0 (baseline, right) from
 * demo/app.py. The B0 vs B1 linear-contribution fixture is a clearly
 * labeled secondary tab, kept because it is the only place B1's scoring
 * logic is explained.
 */
export function RankingStage() {
  const [params, setParams] = useStageParams(PARAMS)
  const carried = useStageContext()
  const { zones, categories } = useReference()

  // The fixture list is synchronous: membership is known on the very first
  // render, so a fixture deep link never starts (and cancels) a live request.
  const fixtureTaskList = useMemo(() => loadFixtureRankingTaskList().data ?? [], [])
  const fixtureIds = useMemo(() => new Set(fixtureTaskList.map((t) => t.taskId)), [fixtureTaskList])

  // The view is explicit state. The only inference: a URL that names a
  // fixture task but no view (a legacy link such as /ranking-lab?task=t_05202)
  // opens that fixture task — and the view is then written to the URL. A
  // CARRIED fixture task never changes the view: Ranking stays live unless
  // the reviewer chose the fixture tab.
  const view: 'live' | 'fixture' = params.view ?? (params.task && fixtureIds.has(params.task) ? 'fixture' : 'live')

  // The live task list is requested only while the live view is shown.
  const liveTasks = useResource(
    (signal) => (view === 'live' ? loadLiveTasks(signal) : { data: undefined, source: 'live' as const, meta: {}, status: 'loading' as const }),
    [view],
  )

  useEffect(() => {
    if (!params.view && params.task && fixtureIds.has(params.task)) setParams({ view: 'fixture' }, { replace: true })
  }, [params.view, params.task, fixtureIds, setParams])

  // Default the task once its list is known: URL > carried task of the SAME
  // source as the current view > first non-empty live pool / first fixture
  // task. Written with replace so the URL is shareable without a history entry.
  useEffect(() => {
    if (params.task) return
    if (view === 'live') {
      if (carried.task?.source === 'live') {
        setParams({ task: carried.task.taskId, worker: carried.workerId }, { replace: true })
        return
      }
      const first = liveTasks.data?.find((t) => t.candidatePoolSize > 0)
      if (first) setParams({ task: first.taskId }, { replace: true })
    } else {
      if (carried.task?.source === 'fixture' && fixtureIds.has(carried.task.taskId)) {
        setParams({ task: carried.task.taskId }, { replace: true })
        return
      }
      const first = fixtureTaskList[0]
      if (first) setParams({ task: first.taskId }, { replace: true })
    }
  }, [params.task, view, liveTasks.data, fixtureTaskList, carried.task, carried.workerId, fixtureIds, setParams])

  // Carry the task forward so Exposure/Behavior can open on it (or explain why not).
  useEffect(() => {
    if (!params.task) return
    if (view === 'live') {
      const t = liveTasks.data?.find((x) => x.taskId === params.task)
      if (t) carried.carryTask({ taskId: t.taskId, source: 'live', declaredCategory: t.declaredCategory, zoneId: t.zoneId })
    } else {
      const t = fixtureTaskList.find((x) => x.taskId === params.task)
      if (t) carried.carryTask({ taskId: t.taskId, source: 'fixture', declaredCategory: t.declaredCategory, zoneId: t.zoneId })
    }
    // carried.carryTask is stable
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params.task, view, liveTasks.data, fixtureTaskList])

  useEffect(() => {
    carried.carryWorker(params.worker)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params.worker])

  const pickerGroups: PickerGroup[] =
    view === 'live'
      ? [
          {
            id: 'live',
            label: 'Live tasks · demo world',
            source: 'live',
            status: liveTasks.status,
            error: liveTasks.error,
            onRetry: liveTasks.retry,
            options: (liveTasks.data ?? []).map((t) => liveTaskOption(t, zones, categories)),
          },
        ]
      : [
          {
            id: 'fixture',
            label: 'Fixture tasks · B0/B1',
            source: 'fixture',
            status: 'ready',
            options: fixtureTaskList.map((t) => fixtureTaskOption(t, zones, categories)),
          },
        ]

  const selectedLive = liveTasks.data?.find((t) => t.taskId === params.task)
  const selectedFixture = fixtureTaskList.find((t) => t.taskId === params.task)

  const provenance: StageProvenance[] =
    view === 'live'
      ? [
          {
            kind: liveProvenance(liveTasks.status),
            source: 'demo/app.py',
            fields: [
              ...(liveTasks.meta.worldId ? [{ key: 'World', value: liveTasks.meta.worldId.slice(0, 8), title: liveTasks.meta.worldId }] : []),
              { key: 'Model', value: 'm10_history_lgbm' },
              { key: 'Baseline', value: 'b0' },
            ],
          },
        ]
      : [{ kind: 'fixture', source: 'lib/mock-data/ranking.ts', note: 'B0 vs B1 · linear contribution analysis' }]

  return (
    <StageFrame
      stageId="ranking"
      provenance={provenance}
      context={
        <>
          <Tabs
            idBase={TABS_ID}
            label="Ranking mode"
            tabs={[
              { value: 'live', label: 'Live · M10HistoryLGBMRanker vs B0' },
              { value: 'fixture', label: 'Fixture · B0 vs B1' },
            ]}
            value={view}
            onChange={(next) => setParams({ view: next, task: null, worker: null })}
          />
          <EntityPicker
            label="Task"
            groups={pickerGroups}
            value={params.task}
            onChange={(task) => setParams({ task, worker: null })}
            placeholder={view === 'live' && liveTasks.status === 'loading' ? 'Loading live tasks…' : 'Select a task'}
            valueFallback={params.task ? <span className="num">{params.task}</span> : undefined}
          />
          <ContextGroup>
            {view === 'live' && selectedLive ? (
              <>
                <ContextFact label="W(q)" value={selectedLive.candidatePoolSize} />
                <ContextFact label="Split" value={splitLabel(selectedLive.split)} />
                <ContextFact label="Urgency" value={`${selectedLive.urgency} (${selectedLive.urgencyLevel})`} />
              </>
            ) : null}
            {view === 'fixture' && selectedFixture ? <ContextFact label="Candidates" value={selectedFixture.candidateCount} /> : null}
            {params.task && view === 'live' ? (
              <Link to={`/candidates?task=${encodeURIComponent(params.task)}`} className="context-link">
                Inspect this pool in Candidates
              </Link>
            ) : null}
          </ContextGroup>
        </>
      }
    >
      <TabPanel idBase={TABS_ID} value="live" active={view === 'live'}>
        <LiveRanking
          taskId={params.task}
          listStatus={liveTasks.status}
          listError={liveTasks.error}
          onRetryList={liveTasks.retry}
          selectedWorkerId={params.worker}
          onSelectWorker={(worker) => setParams({ worker }, { replace: true })}
          display={params.display}
          onDisplay={(display) => setParams({ display }, { replace: true })}
          zones={zones}
          categories={categories}
        />
      </TabPanel>
      <TabPanel idBase={TABS_ID} value="fixture" active={view === 'fixture'}>
        <FixtureRanking
          taskId={params.task}
          selectedWorkerId={params.worker}
          onSelectWorker={(worker) => setParams({ worker }, { replace: true })}
          display={params.display === 'shift' ? 'ladders' : params.display}
          onDisplay={(display) => setParams({ display }, { replace: true })}
          zones={zones}
        />
      </TabPanel>
    </StageFrame>
  )
}
