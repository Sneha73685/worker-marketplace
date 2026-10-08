import { useCallback, useMemo } from 'react'
import { Link } from 'react-router-dom'
import { stageById } from '../app/stages'
import { EntityPicker } from '../ui/EntityPicker'
import type { PickerGroup, PickerOption } from '../ui/EntityPicker'
import { SourceMarker } from '../ui/Provenance'
import { EmptyState, ErrorState, LoadingState } from '../ui/StateViews'
import { useResource } from '../lib/hooks/useResource'
import type { ResourceState } from '../lib/hooks/useResource'
import { loadLiveRankingTask, PRIMARY_MODEL } from '../lib/api'
import { categoryLabel, zoneName } from '../lib/derive'
import { liveProvenance } from '../lib/derive/provenance'
import { isLiveRanked } from '../lib/derive/ranking'
import { plural, rupees, shortDate, shortHash, splitLabel } from '../lib/format'
import type { Category, LiveTask, RankingTask, Zone } from '../lib/types'
import { stringParam, useStageParams } from '../state/useStageParams'
import { useLiveTask } from '../stages/shared/useLiveTask'
import { useReference } from '../stages/shared/useReference'
import { WorkerCard } from './WorkerCard'
import { Details } from './Details'
import { KeyValueList } from '../ui/KeyValueList'
import styles from './Marketplace.module.css'

const PARAMS = { task: stringParam }

const URGENCY_TEXT: Record<LiveTask['urgency'], string> = { urgent: 'Urgent', standard: 'Standard urgency', low: 'Low urgency' }

/** Research stages a single request can be followed into, in chain order. */
const BRIDGE: Array<{ id: string; scope: 'request' | 'pooled' }> = [
  { id: 'candidates', scope: 'request' },
  { id: 'ranking', scope: 'request' },
  { id: 'exposure', scope: 'request' },
  { id: 'behavior', scope: 'request' },
  { id: 'evaluation', scope: 'pooled' },
  { id: 'inference', scope: 'pooled' },
]

function requestTitle(t: LiveTask, categories: Category[]): string {
  return categoryLabel(categories, t.declaredCategory) ?? 'Uncategorised request'
}

function requestOption(t: LiveTask, zones: Zone[], categories: Category[]): PickerOption {
  return {
    id: t.taskId,
    label: `${requestTitle(t, categories)} · ${zoneName(zones, t.zoneId)}`,
    meta: `${URGENCY_TEXT[t.urgency]} · ${t.budget === null ? 'no budget stated' : `${rupees(t.budget)} budget`} · ${t.taskId}`,
    aside: t.candidatePoolSize === 0 ? 'no eligible workers' : `${t.candidatePoolSize} eligible`,
    keywords: `${t.taskId} ${t.declaredCategory ?? ''} ${t.zoneId} ${t.freeText}`,
  }
}

/**
 * The Marketplace — the customer's window into the same research system.
 * A visitor picks one of the live demo world's requests and sees the
 * workers M10HistoryLGBMRanker puts in its top-N, with the observable
 * inputs it scored, then follows that request into the research stages.
 *
 * Live only (GET /api/tasks, GET /api/ranking/<task_id>): with the backend
 * down it says so and shows nothing — no fixture is ever substituted. Task
 * state is the established one: the `task` URL param, defaulted and carried
 * by useLiveTask exactly as the live research stages do.
 */
export function MarketplaceView() {
  const [params, setParams] = useStageParams(PARAMS)
  const setTask = useCallback((next: { task: string }) => setParams({ task: next.task }, { replace: true }), [setParams])
  const { tasks, task } = useLiveTask(params.task, setTask)
  const { zones, categories } = useReference()

  const ranking = useResource(
    (signal) => (task ? loadLiveRankingTask(task.taskId, signal) : { data: undefined, source: 'live' as const, meta: {}, status: 'loading' as const }),
    [task?.taskId],
  )

  const options = useMemo(() => (tasks.data ?? []).map((t) => requestOption(t, zones, categories)), [tasks.data, zones, categories])
  const unknownTask = tasks.status === 'ready' && params.task !== null && task === null

  // "Next request": the next task (list order) whose pool is non-empty, wrapping.
  const nextRequest = useMemo(() => {
    const list = tasks.data ?? []
    if (list.length === 0) return null
    const start = list.findIndex((t) => t.taskId === task?.taskId)
    for (let i = 1; i <= list.length; i++) {
      const candidate = list[(start + i + list.length) % list.length]
      if (candidate.candidatePoolSize > 0 && candidate.taskId !== task?.taskId) return candidate
    }
    return null
  }, [tasks.data, task?.taskId])

  const pickerGroups: PickerGroup[] = [
    {
      id: 'live',
      label: 'Customer requests · live demo world',
      source: 'live',
      status: tasks.status,
      error: tasks.error,
      onRetry: tasks.retry,
      options,
    },
  ]

  const provenance = liveProvenance(tasks.status)
  const worldId = tasks.meta.worldId

  return (
    <>
      <title>Marketplace — The Signal Deck</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroText}>
            <p className={styles.eyebrow}>
              <SourceMarker kind={provenance} />
              <span>Synthetic marketplace · Research demonstration</span>
              {worldId ? (
                <span className={styles.eyebrowWorld} title={worldId}>
                  world <span className="num">{shortHash(worldId)}</span>
                </span>
              ) : null}
            </p>
            <h1 className={styles.title}>Worker Marketplace</h1>
            <p className={styles.lede}>
              Pick a customer request from the simulated city and see which workers the recommender puts forward — and what it could observe about each of them.
            </p>
          </div>
          <Link to="/brief" className={styles.workbenchLink}>
            Open the research workbench <span aria-hidden="true">→</span>
          </Link>
        </header>

        {tasks.status === 'error' ? (
          <Unavailable message={tasks.error} onRetry={tasks.retry} />
        ) : (
          <>
            <section className={styles.request} aria-labelledby="mk-request-heading">
              <div className={styles.requestBar}>
                <h2 className={styles.sectionLabel} id="mk-request-heading">
                  The request
                </h2>
                <div className={styles.picker}>
                  <EntityPicker
                    label="Request"
                    groups={pickerGroups}
                    value={task?.taskId ?? null}
                    onChange={(id) => setParams({ task: id })}
                    placeholder={tasks.status === 'loading' ? 'Loading requests…' : 'Choose a request'}
                    plainLabels
                    filterPlaceholder="Filter by category, zone, words in the request…"
                  />
                  {nextRequest ? (
                    <button type="button" className={styles.nextButton} onClick={() => setParams({ task: nextRequest.taskId })}>
                      Next request <span aria-hidden="true">→</span>
                    </button>
                  ) : null}
                </div>
              </div>
              {tasks.status === 'loading' ? (
                <LoadingState label="Loading the live demo world’s requests…" minHeight={180} />
              ) : unknownTask ? (
                <EmptyState title={`There is no request “${params.task}” in this demo world.`}>
                  The link may come from a different world. Choose a request above
                  {nextRequest ? (
                    <>
                      , or{' '}
                      <button type="button" className={styles.inlineButton} onClick={() => setParams({ task: nextRequest.taskId }, { replace: true })}>
                        open the first one with eligible workers
                      </button>
                    </>
                  ) : null}
                  .
                </EmptyState>
              ) : task ? (
                <RequestCard task={task} zones={zones} categories={categories} />
              ) : null}
            </section>

            {task ? <Recommendations task={task} ranking={ranking} zones={zones} categories={categories} /> : null}
            {task ? <ResearchBridge taskId={task.taskId} /> : null}
          </>
        )}
      </div>
    </>
  )
}

function RequestCard({ task, zones, categories }: { task: LiveTask; zones: Zone[]; categories: Category[] }) {
  return (
    <article className={styles.requestCard} aria-label="Selected request">
      <div className={styles.requestMain}>
        <h3 className={styles.requestTitle}>
          {requestTitle(task, categories)} <span className={styles.requestZone}>in {zoneName(zones, task.zoneId)}</span>
        </h3>
        <blockquote className={styles.requestText}>
          <p>{task.freeText}</p>
        </blockquote>
      </div>
      <dl className={styles.requestFacts}>
        <div>
          <dt>Budget</dt>
          <dd data-muted={task.budget === null}>{task.budget === null ? 'Not stated' : <span className="num">{rupees(task.budget)}</span>}</dd>
        </div>
        <div>
          <dt>Urgency</dt>
          <dd>{URGENCY_TEXT[task.urgency]}</dd>
        </div>
        <div>
          <dt>Posted</dt>
          <dd>{shortDate(task.postedAt)}</dd>
        </div>
        <div>
          <dt>Request</dt>
          <dd className="num">{task.taskId}</dd>
        </div>
      </dl>
    </article>
  )
}

function Recommendations({
  task,
  ranking,
  zones,
  categories,
}: {
  task: LiveTask
  ranking: ResourceState<RankingTask>
  zones: Zone[]
  categories: Category[]
}) {
  const data = ranking.status === 'ready' ? ranking.data : undefined
  const candidates = (data?.candidates ?? []).filter(isLiveRanked)
  const shown = candidates.filter((c) => c.shown).sort((a, b) => a.primary.rank - b.primary.rank)
  const pool = data ? candidates.length : task.candidatePoolSize
  const topN = data?.topN ?? null
  const rest = pool - shown.length
  const heldOut = task.split === 'val' || task.split === 'test'

  let body
  if (ranking.status === 'loading') {
    body = <LoadingState label="Ranking the eligible workers with M10…" minHeight={260} />
  } else if (ranking.status === 'error') {
    body = <ErrorState title="These recommendations could not be loaded." message={ranking.error} onRetry={ranking.retry} minHeight={200} />
  } else if (shown.length === 0) {
    body = (
      <EmptyState title="No worker in this world is eligible for this request.">
        A worker is eligible only if they had joined before it was posted, cover its category (directly or through a bridge skill), and are within their service
        radius of its zone — so there is no one to rank, and nothing is shown. <Link to={`/candidates?task=${encodeURIComponent(task.taskId)}`}>See the rule in Candidates</Link>.
      </EmptyState>
    )
  } else {
    body = (
      <>
        <ol className={styles.grid}>
          {shown.map((c) => (
            <li key={c.workerId}>
              <WorkerCard candidate={c} taskId={task.taskId} poolSize={pool} budgetStated={task.budget !== null} zones={zones} categories={categories} />
            </li>
          ))}
        </ol>
        <p className={styles.poolNote}>
          {rest > 0 ? (
            <>
              {plural(rest, 'more eligible worker')} {rest === 1 ? 'was' : 'were'} ranked below the top {topN}.{' '}
              <Link to={`/ranking?task=${encodeURIComponent(task.taskId)}&display=table`}>See the full ranking</Link>
            </>
          ) : (
            <>
              All {plural(pool, 'eligible worker')} {pool === 1 ? 'is' : 'are'} shown{topN !== null && pool < topN ? ` — fewer than the top ${topN} the marketplace shows` : ''}.
            </>
          )}
        </p>
      </>
    )
  }

  return (
    <section className={styles.recs} aria-labelledby="mk-recs-heading">
      <div className={styles.recsHead}>
        <div>
          <h2 className={styles.sectionLabel} id="mk-recs-heading">
            Recommended for this request
          </h2>
          {data ? (
            <p className={styles.recsCount}>
              {shown.length > 0 ? `Top ${shown.length} of ${plural(pool, 'eligible worker')}` : 'No eligible workers'}
            </p>
          ) : null}
          {shown.length > 0 ? (
            <p className={styles.honesty}>These workers are ranked by M10, the marketplace’s recommender. Each card’s model details show what it scored.</p>
          ) : null}
        </div>
        <div className={styles.model}>
          <p className={styles.modelName}>
            <span className={styles.modelMark} aria-hidden="true" />
            Ranked by {PRIMARY_MODEL.name}
          </p>
          <p className={styles.modelText}>Booking-oriented ranking model: predicts P(booking = 1).</p>
          <p className={styles.modelMeta}>
            Request split: <strong>{splitLabel(task.split)}</strong>
          </p>
          <Details summary="Research context">
            <KeyValueList
              label="Research context"
              items={[
                { key: 'Model', value: `${PRIMARY_MODEL.name} (${PRIMARY_MODEL.sourceRef})`, stack: true },
                { key: 'Objective', value: 'An LGBMClassifier predicting P(booking = 1); workers are ordered by that predicted probability.', stack: true },
                {
                  key: 'Feature family',
                  value: `${data?.featureSet ?? 'M10_HISTORY'} — ${PRIMARY_MODEL.featureCount} observable features: B1’s seven plus completion_rate and contact_booking_conversion.`,
                  stack: true,
                },
                {
                  key: 'Split',
                  value: `This request is in the ${splitLabel(task.split)} split${
                    heldOut ? ', so its logged outcomes were not part of what M10 was fit on.' : task.split === 'train' ? ', so its logged outcomes were part of what M10 was fit on.' : '.'
                  }`,
                  stack: true,
                },
                {
                  key: 'World',
                  value: `One fixed synthetic world${data?.worldId ? ` (${data.worldId})` : ''}: requests, workers and outcomes are generated by this project’s simulator, not real people.`,
                  stack: true,
                },
              ]}
            />
          </Details>
        </div>
      </div>
      {body}
    </section>
  )
}

function ResearchBridge({ taskId }: { taskId: string }) {
  return (
    <section className={styles.bridge} aria-labelledby="mk-bridge-heading">
      <div className={styles.bridgeHead}>
        <h2 className={styles.sectionLabel} id="mk-bridge-heading">
          Follow this request into the research workbench
        </h2>
        <Link to="/evaluation" className="context-link">
          See how this recommendation is evaluated →
        </Link>
      </div>
      <ol className={styles.bridgeList}>
        {BRIDGE.map(({ id, scope }) => {
          const stage = stageById(id)
          const href = scope === 'request' ? `${stage.path}?task=${encodeURIComponent(taskId)}` : stage.path
          return (
            <li key={id}>
              <Link to={href} className={styles.bridgeLink}>
                <span className={styles.bridgeIndex}>{stage.index}</span>
                <span className={styles.bridgeLabel}>{stage.label}</span>
                <span className={styles.bridgeQuestion}>{stage.question}</span>
                <span className={styles.bridgeScope}>{scope === 'request' ? 'This request' : 'All test-split requests'}</span>
              </Link>
            </li>
          )
        })}
      </ol>
    </section>
  )
}

function Unavailable({ message, onRetry }: { message?: string; onRetry: () => void }) {
  return (
    <section className={styles.unavailable} role="alert" aria-labelledby="mk-unavailable-heading">
      <p className={styles.unavailableMark}>
        <SourceMarker kind="unavailable" />
        <span>Unavailable</span>
      </p>
      <h2 className={styles.unavailableTitle} id="mk-unavailable-heading">
        Live marketplace unavailable
      </h2>
      <p className={styles.unavailableText}>
        The Marketplace shows only live recommendations from the demo backend, and it did not respond. Start it from the repository root with{' '}
        <code className={styles.code}>python -m demo.app</code>, then retry. Nothing is shown in its place while it is offline.
      </p>
      {message ? <p className={styles.unavailableDetail}>Details: {message}</p> : null}
      <div className={styles.unavailableActions}>
        <button type="button" className={styles.retry} onClick={onRetry}>
          Retry
        </button>
        <Link to="/brief" className="context-link">
          Open the research workbench
        </Link>
      </div>
    </section>
  )
}
