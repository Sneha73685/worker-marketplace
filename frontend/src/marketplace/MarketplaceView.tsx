import { useEffect, useId, useMemo, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { stageById } from '../app/stages'
import { EmptyState, ErrorState, LoadingState } from '../ui/StateViews'
import { useResource } from '../lib/hooks/useResource'
import type { ResourceState } from '../lib/hooks/useResource'
import { loadLiveRankingTask } from '../lib/api'
import { categoryLabel, zoneName } from '../lib/derive'
import { isLiveRanked } from '../lib/derive/ranking'
import { rupees } from '../lib/format'
import type { Category, LiveTask, RankingTask, Zone } from '../lib/types'
import { stringParam, useStageParams } from '../state/useStageParams'
import { useLiveTask } from '../stages/shared/useLiveTask'
import { useReference } from '../stages/shared/useReference'
import { EMPTY_REQUEST, matchRequest, OTHER_CATEGORY, requestFromTask } from './matchRequest'
import type { RequestMatch, ServiceRequest } from './matchRequest'
import { WorkerCard } from './WorkerCard'
import styles from './Marketplace.module.css'

const PARAMS = { task: stringParam }

/** A match plus the area the customer asked for (snapshotted at submit). */
type ShownMatch = RequestMatch & { requestedZoneId: string }

/** The Marketplace never picks a request on its own — the customer makes one
 * (or opens one by link), so useLiveTask's defaulting is switched off. */
const NO_DEFAULT_REQUEST = () => {}

const EXAMPLE_COUNT = 3

/** Research stages a request can be inspected in (developer footer). */
const WORKBENCH_LINKS: Array<{ id: string; perRequest: boolean }> = [
  { id: 'candidates', perRequest: true },
  { id: 'ranking', perRequest: true },
  { id: 'exposure', perRequest: true },
  { id: 'behavior', perRequest: true },
  { id: 'evaluation', perRequest: false },
  { id: 'inference', perRequest: false },
]

/**
 * The Marketplace — the customer-facing product surface. A customer says
 * what they need; the demo backend only ranks the simulated city's own
 * requests, so the request is matched to the closest one (and the page says
 * so), then GET /api/ranking/<task_id> supplies the workers the recommender
 * puts forward. Live only: with the backend down it says the marketplace is
 * offline and shows nothing in its place. Task state is the Workbench's own
 * (`task` URL param, carried by useLiveTask).
 */
export function MarketplaceView() {
  const [params, setParams] = useStageParams(PARAMS)
  const { tasks, task } = useLiveTask(params.task, NO_DEFAULT_REQUEST)
  const { zones, categories } = useReference()
  const [form, setForm] = useState<ServiceRequest>(EMPTY_REQUEST)
  const [match, setMatch] = useState<ShownMatch | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [prefilledFor, setPrefilledFor] = useState<string | null>(null)
  const resultsRef = useRef<HTMLHeadingElement>(null)
  const ids = { description: useId(), category: useId(), zone: useId(), budget: useId(), error: useId() }

  // A request opened by link or Back/Forward fills the form from that
  // request; a request the customer just submitted keeps what they typed.
  if (task && task.taskId !== prefilledFor) {
    setPrefilledFor(task.taskId)
    if (match?.task.taskId !== task.taskId) {
      setForm(requestFromTask(task))
      setMatch(null)
    }
  }

  const ranking = useResource(
    (signal) => (task ? loadLiveRankingTask(task.taskId, signal) : { data: undefined, source: 'live' as const, meta: {}, status: 'loading' as const }),
    [task?.taskId],
  )

  // After a request, move focus to its results once they are on screen
  // (the URL's task updates a render after the submit).
  const focusResultsFor = useRef<string | null>(null)
  useEffect(() => {
    if (task && focusResultsFor.current === task.taskId) {
      focusResultsFor.current = null
      resultsRef.current?.focus()
    }
  }, [task])

  const examples = useMemo(() => pickExamples(tasks.data ?? [], categories), [tasks.data, categories])
  const unknownTask = tasks.status === 'ready' && params.task !== null && task === null

  function open(m: RequestMatch, requestedZoneId: string) {
    setError(null)
    setMatch({ ...m, requestedZoneId })
    setPrefilledFor(m.task.taskId)
    if (m.task.taskId === task?.taskId) resultsRef.current?.focus()
    else focusResultsFor.current = m.task.taskId
    setParams({ task: m.task.taskId })
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!tasks.data) return
    if (!form.description.trim() && !form.category) {
      setError('Tell us what you need done, or choose a service.')
      document.getElementById(ids.description)?.focus()
      return
    }
    const m = matchRequest(form, tasks.data)
    if (!m) {
      setError('We couldn’t find a similar request in the demo city. Try a different service or area.')
      return
    }
    open(m, form.zoneId)
  }

  return (
    <>
      <title>Marketplace — Worker Marketplace</title>
      <div className={styles.page}>
        <header className={styles.hero}>
          <div className={styles.heroTop}>
            <span className={styles.demoBadge}>Demo · simulated city</span>
            <Link to="/brief" className={styles.workbenchLink}>
              Research Workbench <span aria-hidden="true">→</span>
            </Link>
          </div>
          <h1 className={styles.title}>Worker Marketplace</h1>
          <p className={styles.lede}>Find the right person for the job. Tell us what you need done, and we’ll recommend local workers who can do it.</p>
        </header>

        {tasks.status === 'error' ? (
          <Unavailable message={tasks.error} onRetry={tasks.retry} />
        ) : (
          <form className={styles.requestForm} onSubmit={submit} noValidate aria-label="Request a service">
            <div className={styles.field}>
              <label htmlFor={ids.description} className={styles.label}>
                What do you need done?
              </label>
              <textarea
                id={ids.description}
                className={styles.textarea}
                rows={2}
                placeholder="I need an electrician to fix a ceiling fan"
                value={form.description}
                onChange={(e) => setForm({ ...form, description: e.target.value })}
                aria-describedby={error ? ids.error : undefined}
                aria-invalid={error ? true : undefined}
              />
            </div>
            <div className={styles.fieldRow}>
              <div className={styles.field}>
                <label htmlFor={ids.category} className={styles.label}>
                  Service
                </label>
                <select id={ids.category} className={styles.select} value={form.category} onChange={(e) => setForm({ ...form, category: e.target.value })}>
                  <option value="">Any service</option>
                  {categories.map((c) => (
                    <option key={c.categoryId} value={c.categoryId}>
                      {c.label}
                    </option>
                  ))}
                  <option value={OTHER_CATEGORY}>Not sure / other</option>
                </select>
              </div>
              <div className={styles.field}>
                <label htmlFor={ids.zone} className={styles.label}>
                  Area
                </label>
                <select id={ids.zone} className={styles.select} value={form.zoneId} onChange={(e) => setForm({ ...form, zoneId: e.target.value })}>
                  <option value="">Anywhere in the city</option>
                  {zones.map((z) => (
                    <option key={z.zoneId} value={z.zoneId}>
                      {z.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className={styles.field}>
                <label htmlFor={ids.budget} className={styles.label}>
                  Budget <span className={styles.optional}>(optional)</span>
                </label>
                <div className={styles.budgetInput}>
                  <span aria-hidden="true">₹</span>
                  <input
                    id={ids.budget}
                    type="number"
                    inputMode="numeric"
                    min={0}
                    step={50}
                    placeholder="500"
                    value={form.budget}
                    onChange={(e) => setForm({ ...form, budget: e.target.value })}
                  />
                </div>
              </div>
              <button type="submit" className={styles.submit} disabled={tasks.status !== 'ready'}>
                {tasks.status === 'ready' ? 'Request a service' : 'Loading…'}
              </button>
            </div>
            {error ? (
              <p className={styles.formError} id={ids.error} role="alert">
                {error}
              </p>
            ) : null}
            {examples.length > 0 ? (
              <div className={styles.examples}>
                <span className={styles.examplesLabel}>Or try:</span>
                {examples.map((t) => (
                  <button
                    type="button"
                    key={t.taskId}
                    className={styles.exampleChip}
                    onClick={() => {
                      setForm(requestFromTask(t))
                      open({ task: t, sameCategory: true, sameZone: true }, t.zoneId)
                    }}
                  >
                    {categoryLabel(categories, t.declaredCategory)} in {zoneName(zones, t.zoneId)}
                  </button>
                ))}
              </div>
            ) : null}
          </form>
        )}

        {unknownTask ? (
          <p className={styles.notice} role="status">
            That request link isn’t available in this demo. Describe what you need above to find workers.
          </p>
        ) : null}

        {task ? (
          <section className={styles.results} aria-labelledby="mk-results-heading">
            <div className={styles.resultsHead}>
              <h2 className={styles.resultsTitle} id="mk-results-heading" ref={resultsRef} tabIndex={-1}>
                Recommended workers
              </h2>
              <p className={styles.resultsSub}>Based on your request</p>
            </div>
            <MatchedRequest task={task} match={match} zones={zones} categories={categories} />
            <Recommendations task={task} ranking={ranking} zones={zones} categories={categories} />
          </section>
        ) : null}

        {task ? <DeveloperFooter taskId={task.taskId} /> : null}
      </div>
    </>
  )
}

/** One example per service (in taxonomy order): the request with the most
 * eligible workers — deterministic, and always a request with results. */
function pickExamples(tasks: LiveTask[], categories: Category[]): LiveTask[] {
  const out: LiveTask[] = []
  for (const c of categories) {
    const best = tasks
      .filter((t) => t.declaredCategory === c.categoryId && t.candidatePoolSize > 0)
      .sort((a, b) => b.candidatePoolSize - a.candidatePoolSize || a.taskId.localeCompare(b.taskId))[0]
    if (best) out.push(best)
    if (out.length === EXAMPLE_COUNT) break
  }
  return out
}

function MatchedRequest({ task, match, zones, categories }: { task: LiveTask; match: ShownMatch | null; zones: Zone[]; categories: Category[] }) {
  const service = categoryLabel(categories, task.declaredCategory) ?? 'Uncategorised'
  return (
    <div className={styles.matched}>
      {match ? (
        <p className={styles.matchedNote}>
          {!match.sameCategory
            ? 'This demo city has no requests for that service, so here is the closest request it has:'
            : !match.sameZone
              ? `This demo city has no ${service.toLowerCase()} requests in ${zoneName(zones, match.requestedZoneId)}, so here is the closest one, in ${zoneName(zones, task.zoneId)}:`
              : 'This demo runs on a simulated city, so your request was matched to the closest request in it:'}
        </p>
      ) : null}
      <blockquote className={styles.matchedText}>
        <p>{task.freeText}</p>
      </blockquote>
      <p className={styles.matchedMeta}>
        {service} <span aria-hidden="true">·</span> {zoneName(zones, task.zoneId)} <span aria-hidden="true">·</span>{' '}
        {task.budget === null ? 'No budget stated' : `Budget ${rupees(task.budget)}`}
      </p>
    </div>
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
  if (ranking.status === 'loading') return <LoadingState label="Finding workers for your request…" minHeight={220} />
  if (ranking.status === 'error') {
    return <ErrorState title="We couldn’t load workers for this request." message={ranking.error} onRetry={ranking.retry} minHeight={200} />
  }
  const candidates = (ranking.data?.candidates ?? []).filter(isLiveRanked)
  const shown = candidates.filter((c) => c.shown).sort((a, b) => a.primary.rank - b.primary.rank)
  if (shown.length === 0) {
    return (
      <EmptyState title="No workers are available for this request yet.">
        No one in this area offers that service right now. Try a nearby area or a different service.
      </EmptyState>
    )
  }
  const rest = candidates.length - shown.length
  return (
    <>
      <ol className={styles.grid} aria-label="Recommended workers, best match first">
        {shown.map((c, i) => (
          <li key={c.workerId}>
            <WorkerCard candidate={c} taskId={task.taskId} budget={task.budget} topMatch={i === 0} zones={zones} categories={categories} />
          </li>
        ))}
      </ol>
      <p className={styles.poolNote}>
        {rest > 0
          ? `${rest} more ${rest === 1 ? 'worker' : 'workers'} can also do this job.`
          : `${shown.length === 1 ? 'This is the only worker' : `These are all ${shown.length} workers`} available for this request.`}
      </p>
    </>
  )
}

function DeveloperFooter({ taskId }: { taskId: string }) {
  return (
    <footer className={styles.devFooter} aria-label="For developers">
      <span className={styles.devLabel}>For developers — inspect this recommendation in the Workbench:</span>
      <ul className={styles.devLinks}>
        {WORKBENCH_LINKS.map(({ id, perRequest }) => {
          const stage = stageById(id)
          return (
            <li key={id}>
              <Link to={perRequest ? `${stage.path}?task=${encodeURIComponent(taskId)}` : stage.path}>{stage.label}</Link>
            </li>
          )
        })}
      </ul>
    </footer>
  )
}

function Unavailable({ message, onRetry }: { message?: string; onRetry: () => void }) {
  return (
    <section className={styles.unavailable} role="alert" aria-labelledby="mk-unavailable-heading">
      <h2 className={styles.unavailableTitle} id="mk-unavailable-heading">
        The marketplace is offline right now
      </h2>
      <p className={styles.unavailableText}>We can’t reach the service that finds workers, so no recommendations can be shown. Please try again in a moment.</p>
      <button type="button" className={styles.primaryButton} onClick={onRetry}>
        Try again
      </button>
      <p className={styles.unavailableDetail}>
        For developers: {message ?? 'the demo backend isn’t responding.'} The backend starts from the repository root with <code>python -m demo.app</code>.
      </p>
    </section>
  )
}
