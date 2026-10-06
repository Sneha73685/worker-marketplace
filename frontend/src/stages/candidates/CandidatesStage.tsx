import { useEffect, useMemo } from 'react'
import { Link } from 'react-router-dom'
import { StageFrame } from '../../shell/StageFrame'
import type { StageProvenance } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { EntityPicker } from '../../ui/EntityPicker'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { ChartTableToggle } from '../../ui/ChartTableToggle'
import { EmptyState, ErrorState, LoadingState } from '../../ui/StateViews'
import { Term } from '../../ui/Term'
import { PoolSizeStrip } from '../../instruments/PoolSizeStrip'
import { poolSizeCounts } from '../../instruments/helpers'
import { useResource } from '../../lib/hooks/useResource'
import { loadLiveRankingTask, loadLiveTasks, loadLiveWorld } from '../../lib/api'
import { dateTime, fixed, rupees, splitLabel } from '../../lib/format'
import { FEATURE_KEY_TO_NAME } from '../../lib/format/features'
import type { FeatureKey } from '../../lib/format/features'
import { formatFeatureValue } from '../../lib/format/features'
import { categoryLabel, zoneName } from '../../lib/derive'
import type { LiveTask, RankingCandidate } from '../../lib/types'
import { useStageParams, stringParam } from '../../state/useStageParams'
import { useStageContext } from '../../state/StageContext'
import { liveTaskOption } from '../shared/taskOptions'
import { useReference } from '../shared/useReference'
import { liveProvenance } from '../../lib/derive/provenance'
import { FeatureVector } from '../shared/FeatureVector'
import styles from './Candidates.module.css'

const PARAMS = {
  task: stringParam,
  worker: stringParam,
  size: { parse: (raw: string | null) => (raw !== null && /^\d+$/.test(raw) ? Number(raw) : null), serialize: (v: number | null) => (v === null ? null : String(v)) },
}

const NAME_TO_KEY = Object.fromEntries(Object.entries(FEATURE_KEY_TO_NAME).map(([k, v]) => [v, k])) as Record<string, FeatureKey>

/**
 * 02 Candidates — W(q), the eligible pool, before any model ranks it.
 * Primary instrument: the distribution of pool sizes across every live
 * task. Then one task's eligible pool and the exact feature matrix the
 * backend returns for it (no column the backend did not send).
 */
export function CandidatesStage() {
  const [params, setParams] = useStageParams(PARAMS)
  const carried = useStageContext()
  const { zones, categories } = useReference()
  const tasks = useResource(loadLiveTasks, [])
  const world = useResource(loadLiveWorld, [])
  const pool = useResource(
    (signal) => (params.task ? loadLiveRankingTask(params.task, signal) : { data: undefined, source: 'live' as const, meta: {}, status: 'loading' as const }),
    [params.task],
  )

  // Default: URL > carried live task > first task with a non-empty pool.
  useEffect(() => {
    if (params.task || !tasks.data) return
    if (carried.task?.source === 'live' && tasks.data.some((t) => t.taskId === carried.task!.taskId)) {
      setParams({ task: carried.task.taskId }, { replace: true })
      return
    }
    const first = tasks.data.find((t) => t.candidatePoolSize > 0)
    if (first) setParams({ task: first.taskId }, { replace: true })
  }, [params.task, tasks.data, carried.task, setParams])

  const selectedTask = tasks.data?.find((t) => t.taskId === params.task) ?? null

  useEffect(() => {
    if (selectedTask) carried.carryTask({ taskId: selectedTask.taskId, source: 'live', declaredCategory: selectedTask.declaredCategory, zoneId: selectedTask.zoneId })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTask?.taskId])

  useEffect(() => {
    carried.carryWorker(params.worker)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params.worker])

  const sizes = useMemo(() => (tasks.data ?? []).map((t) => t.candidatePoolSize), [tasks.data])
  const filteredTasks = useMemo(() => (tasks.data ?? []).filter((t) => params.size === null || t.candidatePoolSize === params.size), [tasks.data, params.size])
  const candidates = useMemo(() => (pool.status === 'ready' ? (pool.data?.candidates ?? []) : []), [pool.status, pool.data])
  const selectedWorker = candidates.find((c) => c.workerId === params.worker) ?? null

  // Feature columns: exactly the keys the ranking response carries, in
  // GET /api/world's feature_names order when that is available.
  const featureNames = useMemo(() => {
    const served = candidates[0] ? (Object.keys(FEATURE_KEY_TO_NAME) as FeatureKey[]).filter((k) => candidates[0].features[k] !== undefined).map((k) => FEATURE_KEY_TO_NAME[k]) : []
    const order = world.data?.featureNames
    return order ? order.filter((n) => served.includes(n as never)) : served
  }, [candidates, world.data])

  const provenance: StageProvenance[] = [
    {
      kind: liveProvenance(tasks.status),
      source: 'demo/app.py',
      fields: [
        ...(world.data ? [{ key: 'World', value: world.data.worldId.slice(0, 8), title: world.data.worldId }, { key: 'Seed', value: String(world.data.worldSeed) }] : []),
        { key: 'Rule', value: 'simulator.candidate_filter' },
      ],
    },
  ]

  const taskColumns: Column<LiveTask>[] = [
    { key: 'task', header: 'Task', entity: true, render: (t) => t.taskId, sortValue: (t) => t.taskId },
    { key: 'pool', header: '|W(q)|', align: 'num', render: (t) => t.candidatePoolSize, sortValue: (t) => t.candidatePoolSize },
    { key: 'category', header: 'Declared category', render: (t) => categoryLabel(categories, t.declaredCategory) ?? <span className={styles.muted}>not declared</span>, sortValue: (t) => t.declaredCategory ?? '' },
    { key: 'zone', header: 'Zone', render: (t) => zoneName(zones, t.zoneId), sortValue: (t) => t.zoneId },
    { key: 'urgency', header: 'Urgency', render: (t) => t.urgency, sortValue: (t) => t.urgencyLevel },
    { key: 'split', header: 'Split', render: (t) => splitLabel(t.split), sortValue: (t) => t.split ?? '' },
    { key: 'posted', header: 'Posted', mono: true, render: (t) => dateTime(t.postedAt), sortValue: (t) => t.postedAt },
  ]

  const poolColumns: Column<RankingCandidate>[] = [
    // Worker + exactly the served features. Zone and declared category live
    // in the inspector, so the matrix stays one readable block.
    { key: 'worker', header: 'Worker', entity: true, render: (c) => c.workerId, sortValue: (c) => c.workerId },
    ...featureNames.map<Column<RankingCandidate>>((name) => ({
      key: name,
      header: <FeatureHeader name={name} />,
      headerText: name,
      wrapHeader: true,
      align: 'num',
      render: (c) => formatFeatureValue(name, c.features[NAME_TO_KEY[name]]).text,
      sortValue: (c) => {
        const v = c.features[NAME_TO_KEY[name]]
        return v === null || v === undefined ? null : Number(v)
      },
    })),
  ]

  let poolBody
  if (!params.task) poolBody = tasks.status === 'error' ? null : <LoadingState label="Loading live tasks…" minHeight={160} />
  else if (pool.status === 'loading') poolBody = <LoadingState label={`Loading the eligible pool for ${params.task}…`} minHeight={160} />
  else if (pool.status === 'error') poolBody = <ErrorState title={`The pool for ${params.task} could not be loaded.`} message={pool.error} onRetry={pool.retry} minHeight={160} />
  else if (candidates.length === 0)
    poolBody = <EmptyState title={`W(q) is empty for ${params.task}.`}>No worker satisfies all three eligibility conditions below for this task.</EmptyState>
  else
    poolBody = (
      <DataTable
        idBase="pool-matrix"
        caption={`${candidates.length} eligible workers for ${params.task} × the ${featureNames.length} features the backend served (${pool.data?.featureSet ?? 'feature set'}). Values are shown exactly as returned.`}
        columns={poolColumns}
        rows={candidates}
        getRowId={(c) => c.workerId}
        selectedId={params.worker}
        onSelect={(worker) => setParams({ worker }, { replace: true })}
        initialSort={{ key: 'worker', direction: 'ascending' }}
        density="compact"
      />
    )

  return (
    <StageFrame
      stageId="candidates"
      provenance={provenance}
      context={
        <>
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
            onChange={(task) => setParams({ task, worker: null })}
            placeholder={tasks.status === 'loading' ? 'Loading live tasks…' : 'Select a task'}
          />
          <ContextGroup>
            {selectedTask ? <ContextFact label={<Term term="W(q)">|W(q)|</Term>} value={selectedTask.candidatePoolSize} /> : null}
            {selectedTask ? <ContextFact label="Split" value={splitLabel(selectedTask.split)} /> : null}
            {params.task ? (
              <Link className="context-link" to={`/ranking?view=live&task=${encodeURIComponent(params.task)}${params.worker ? `&worker=${encodeURIComponent(params.worker)}` : ''}`}>
                Rank this pool in Ranking →
              </Link>
            ) : null}
          </ContextGroup>
        </>
      }
    >
      <Workbench
        collapseEmptyInspector
        instrument={
          <>
            <Panel
              emphasis="primary"
              title="Candidate-pool size across tasks"
>
              {tasks.status === 'loading' ? (
                <LoadingState label="Loading every task’s pool size…" minHeight={180} />
              ) : tasks.status === 'error' ? (
                <ErrorState title="The live task list could not be loaded." message={tasks.error} onRetry={tasks.retry} minHeight={180} />
              ) : (
                <ChartTableToggle
                  label="Pool size distribution"
                  chart={<PoolSizeStrip sizes={sizes} markedSize={selectedTask?.candidatePoolSize ?? null} filterSize={params.size} onFilter={(size) => setParams({ size }, { replace: true })} />}
                  table={
                    <DataTable
                      idBase="pool-size-table"
                      caption="Number of tasks at each candidate-pool size."
                      columns={[
                        { key: 'size', header: '|W(q)|', align: 'num', entity: true, render: (r: { size: number; count: number }) => r.size },
                        { key: 'count', header: 'Tasks', align: 'num', render: (r: { size: number; count: number }) => r.count },
                      ]}
                      rows={poolSizeCounts(sizes)}
                      getRowId={(r) => String(r.size)}
                    />
                  }
                />
              )}
            </Panel>
            <Panel
              title={params.task ? `Eligible pool for ${params.task}` : 'Eligible pool'}
              flush={candidates.length > 0}
            >
              {poolBody}
            </Panel>
          </>
        }
        inspector={
          <Inspector
            label="Worker inspector"
            open={selectedWorker !== null}
            onClose={() => setParams({ worker: null }, { replace: true })}
            selectionKey={selectedWorker?.workerId}
            title={selectedWorker?.workerId}
            subtitle={selectedWorker ? `${zoneName(zones, selectedWorker.zoneId)} · ${categoryLabel(categories, selectedWorker.declaredCategory) ?? 'no declared category'}` : undefined}
            announcement={selectedWorker ? `Inspecting ${selectedWorker.workerId}` : undefined}
            empty={<p>Select a worker in the eligible pool to see its declared profile and feature vector.</p>}
          >
            {selectedWorker ? (
              <>
                <InspectorSection title="Observable feature vector">
                  <FeatureVector label="Feature vector" entries={featureNames.map((n) => [n, selectedWorker.features[NAME_TO_KEY[n]]] as [string, number | null | undefined])} />
                </InspectorSection>
                {selectedWorker.worker ? (
                  <InspectorSection title="Declared worker profile">
                    <KeyValueList
                      items={[
                        { key: 'Service radius', value: `${fixed(selectedWorker.worker.serviceRadiusKm, 1)} km`, mono: true },
                        { key: 'Years experience', value: String(selectedWorker.worker.yearsExperience), mono: true },
                        { key: 'Declared price', value: rupees(selectedWorker.worker.declaredPrice) },
                        { key: 'Verified', value: selectedWorker.worker.verificationFlag ? 'yes' : 'no' },
                        { key: 'Joined', value: dateTime(selectedWorker.worker.joinedAt), mono: true },
                        { key: 'Sub-skill tags', value: selectedWorker.worker.declaredSubskillTags.join(', ') || 'none', mono: true, stack: true },
                      ]}
                    />
                  </InspectorSection>
                ) : null}
              </>
            ) : null}
          </Inspector>
        }
      >
        <Span cols={7}>
          <Panel
            title={params.size === null ? `All tasks (${filteredTasks.length})` : `Tasks with |W(q)| = ${params.size} (${filteredTasks.length})`}
            actions={
              params.size !== null ? (
                <button type="button" className={styles.clear} onClick={() => setParams({ size: null }, { replace: true })}>
                  Clear size filter
                </button>
              ) : undefined
            }
          >
            {tasks.status === 'ready' ? (
              <DataTable
                idBase="task-table"
                caption="Live tasks in posted order, with each task’s candidate-pool size."
                captionHidden
                columns={taskColumns}
                rows={filteredTasks}
                getRowId={(t) => t.taskId}
                selectedId={params.task}
                onSelect={(task) => task && setParams({ task, worker: null })}
                maxHeight={420}
              />
            ) : (
              <p className={styles.muted}>Waiting for the live task list.</p>
            )}
          </Panel>
        </Span>
        <Span cols={5}>
          <Panel title="Eligibility rule" description="simulator/candidate_filter.py — observable data only; no model is involved.">
            <ol className={styles.rule}>
              <li>
                <strong>Already on the platform.</strong> The worker’s <code>joined_at</code> is on or before the task’s <code>posted_at</code>.
              </li>
              <li>
                <strong>Category-eligible.</strong> If the task declares a category, the worker’s declared category or declared sub-skill tags must be eligible for it, including taxonomy bridge skills. Tasks with no declared category skip this condition.
              </li>
              <li>
                <strong>Within reach.</strong> The haversine distance between the worker’s and the task’s zone centroids, multiplied by the detour factor
                {world.data ? (
                  <>
                    {' '}
                    (<span className="num">{world.data.detourFactor}</span> in this world)
                  </>
                ) : null}
                , is at most the worker’s <code>service_radius_km</code>.
              </li>
            </ol>
            {selectedTask ? (
              <KeyValueList
                label="Selected task"
                items={[
                  { key: 'Task', value: selectedTask.taskId, mono: true },
                  { key: 'Free text', value: selectedTask.freeText, stack: true },
                  { key: 'Declared category', value: categoryLabel(categories, selectedTask.declaredCategory) ?? 'not declared — category condition skipped', muted: !selectedTask.declaredCategory },
                  { key: 'Zone', value: `${zoneName(zones, selectedTask.zoneId)} (${selectedTask.zoneId})` },
                  { key: 'Posted', value: dateTime(selectedTask.postedAt), mono: true },
                  { key: 'Budget', value: rupees(selectedTask.budget), muted: selectedTask.budget === null },
                ]}
              />
            ) : null}
          </Panel>
        </Span>
      </Workbench>
    </StageFrame>
  )
}

/** snake_case feature name that may break before each underscore
 * (distance / _ratio) — the exact name, just allowed to wrap. */
function FeatureHeader({ name }: { name: string }) {
  const parts = name.split('_')
  return (
    <span className={styles.featureHeader}>
      {parts.map((part, i) => (
        <span key={i}>
          {i > 0 ? (
            <>
              <wbr />_
            </>
          ) : null}
          {part}
        </span>
      ))}
    </span>
  )
}
