import { useState } from 'react'
import { PageHeader } from '../../components/page-header/PageHeader'
import { Section } from '../../components/section/Section'
import { ReadoutStrip } from '../../components/instrument/ReadoutStrip'
import type { ReadoutField } from '../../components/instrument/ReadoutStrip'
import { TaskSelector } from '../../components/instrument/TaskSelector'
import { SegmentedControl } from '../../components/instrument/SegmentedControl'
import { BehaviorFunnel } from '../../components/instrument/BehaviorFunnel'
import { ExposedPopulationList } from './ExposedPopulationList'
import { BehaviorWorkerDetail } from './BehaviorWorkerDetail'
import { RatingDistributionChart } from './RatingDistributionChart'
import {
  computeFunnelDiagnostics,
  computeRatingDistribution,
  getBehaviorTask,
  getCategories,
  getPooledBehaviorMetrics,
  getRankingModelOptions,
  getRankingTaskList,
  getZones,
} from '../../lib/api'
import type { FunnelCounts, RankingModelId } from '../../lib/types'
import styles from './BehaviorLabPage.module.css'

type ViewMode = 'per-task' | 'pooled'

const VIEW_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: 'per-task', label: 'Per task' },
  { value: 'pooled', label: 'Pooled' },
]

function formatPct(value: number): string {
  return Number.isNaN(value) ? '—' : `${(value * 100).toFixed(1)}%`
}

interface Transition {
  key: string
  from: string
  to: string
  fromCount: number
  toCount: number
  rate: number
}

function transitionsFromCounts(counts: FunnelCounts): Transition[] {
  const rate = (num: number, den: number) => (den === 0 ? NaN : num / den)
  return [
    { key: 'exposed-viewed', from: 'Exposed', to: 'Viewed', fromCount: counts.exposedCount, toCount: counts.viewedCount, rate: rate(counts.viewedCount, counts.exposedCount) },
    { key: 'viewed-contacted', from: 'Viewed', to: 'Contacted', fromCount: counts.viewedCount, toCount: counts.contactedCount, rate: rate(counts.contactedCount, counts.viewedCount) },
    { key: 'contacted-booked', from: 'Contacted', to: 'Booked', fromCount: counts.contactedCount, toCount: counts.bookedCount, rate: rate(counts.bookedCount, counts.contactedCount) },
    { key: 'booked-completed', from: 'Booked', to: 'Completed', fromCount: counts.bookedCount, toCount: counts.completedCount, rate: rate(counts.completedCount, counts.bookedCount) },
    { key: 'completed-rated', from: 'Completed', to: 'Rated', fromCount: counts.completedCount, toCount: counts.completedRatingCount, rate: rate(counts.completedRatingCount, counts.completedCount) },
  ]
}

function DropOffTable({ counts }: { counts: FunnelCounts }) {
  const transitions = transitionsFromCounts(counts)
  return (
    <div className={styles.tableWrap}>
      <table className={styles.dropOffTable}>
        <thead>
          <tr>
            <th scope="col">Transition</th>
            <th scope="col" className={styles.num}>
              Count
            </th>
            <th scope="col" className={styles.num}>
              Rate
            </th>
            <th scope="col" className={styles.num}>
              Drop
            </th>
          </tr>
        </thead>
        <tbody>
          {transitions.map((t) => (
            <tr key={t.key}>
              <td className="mono">
                {t.from} → {t.to}
              </td>
              <td className={`${styles.num} mono tabular-nums`}>
                {t.toCount} / {t.fromCount}
              </td>
              <td className={`${styles.num} mono tabular-nums`}>{formatPct(t.rate)}</td>
              <td className={`${styles.num} mono tabular-nums`}>{t.fromCount - t.toCount}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function BehaviorLabPage() {
  const taskList = getRankingTaskList()
  const zones = getZones()
  const categories = getCategories()
  const modelOptions = getRankingModelOptions()

  const [selectedTaskId, setSelectedTaskId] = useState(taskList[0]?.taskId ?? '')
  const [selectedModelId, setSelectedModelId] = useState<RankingModelId>('b1')
  const [viewMode, setViewMode] = useState<ViewMode>('per-task')
  const [selectedWorkerId, setSelectedWorkerId] = useState<string | null>(null)

  function handleSelectTask(taskId: string) {
    setSelectedTaskId(taskId)
    setSelectedWorkerId(null)
  }

  function handleSelectModel(modelId: RankingModelId) {
    setSelectedModelId(modelId)
    setSelectedWorkerId(null)
  }

  function handleSetViewMode(mode: ViewMode) {
    setViewMode(mode)
    if (mode === 'pooled') setSelectedWorkerId(null)
  }

  const behaviorTask = getBehaviorTask(selectedTaskId, selectedModelId)
  const pooled = getPooledBehaviorMetrics(selectedModelId)
  const perTaskDiagnostics = behaviorTask ? computeFunnelDiagnostics(behaviorTask.candidates) : null

  if (!behaviorTask || !perTaskDiagnostics) {
    return (
      <>
        <title>Behavior Lab — Worker Marketplace Research Console</title>
        <p className={styles.noData}>No behavior fixture is loaded.</p>
      </>
    )
  }

  const zoneName = zones.find((z) => z.zoneId === behaviorTask.zoneId)?.name ?? behaviorTask.zoneId
  const categoryLabel = behaviorTask.declaredCategory
    ? categories.find((c) => c.categoryId === behaviorTask.declaredCategory)?.label ?? behaviorTask.declaredCategory
    : null

  const configFields: ReadoutField[] = [
    { label: 'Model / ranking policy', value: modelOptions.find((m) => m.value === selectedModelId)?.label ?? selectedModelId },
    { label: 'Exposure / logging policy', value: behaviorTask.policy.policyId },
    { label: 'Epsilon', value: behaviorTask.policy.epsilon.toFixed(2) },
    { label: 'Top-N', value: String(behaviorTask.policy.topN) },
  ]

  const taskFields: ReadoutField[] = [
    { label: 'Task', value: behaviorTask.taskId },
    { label: 'Category', value: categoryLabel ?? 'not declared', muted: !categoryLabel },
    { label: 'Zone', value: zoneName },
    { label: 'Urgency', value: behaviorTask.urgency },
    { label: 'Budget', value: behaviorTask.budget !== null ? `₹${behaviorTask.budget}` : 'not declared', muted: behaviorTask.budget === null },
  ]

  const selectedCandidate = selectedWorkerId
    ? behaviorTask.candidates.find((c) => c.workerId === selectedWorkerId) ?? null
    : null

  const activeCounts = viewMode === 'per-task' ? perTaskDiagnostics.counts : pooled.counts
  const activeRates = viewMode === 'per-task' ? perTaskDiagnostics.rates : pooled.rates
  const activeDistribution = viewMode === 'per-task' ? computeRatingDistribution(behaviorTask.candidates) : pooled.ratingDistribution

  return (
    <>
      <title>Behavior Lab — Worker Marketplace Research Console</title>

      <PageHeader title="Behavior Lab" questionLabel="Question this screen answers" question="What happened after the marketplace exposed a worker?" />

      <Section
        id="configuration"
        index="01"
        title="Task &amp; policy configuration"
        description="Behavior Lab's population is the exposed population from Exposure Observatory — never a second exposure. Observed outcomes below are realized behavior under baseline_v1, not a causal effect of the model."
      >
        <div className={styles.configuration}>
          <div className={styles.controls}>
            <SegmentedControl ariaLabel="View" options={VIEW_OPTIONS} value={viewMode} onChange={handleSetViewMode} />
            <SegmentedControl ariaLabel="Model" options={modelOptions} value={selectedModelId} onChange={handleSelectModel} />
          </div>
          {viewMode === 'per-task' ? (
            <>
              <TaskSelector
                tasks={taskList}
                selectedTaskId={selectedTaskId}
                onSelectTask={handleSelectTask}
                categories={categories}
                zones={zones}
              />
              <ReadoutStrip fields={taskFields} aria-label="Task summary" />
            </>
          ) : (
            <p className={styles.pooledNote}>
              Pooled across all {pooled.taskCount} fixture tasks — mock/demo data, not a live marketplace log.
            </p>
          )}
          <ReadoutStrip fields={configFields} aria-label="Policy configuration" />
        </div>
      </Section>

      <Section
        id="cascade"
        index="02"
        title="Customer behavior cascade"
        description="Observed funnel, not a causal claim — evaluation/funnel_metrics.py's own rate definitions (view rate is over exposed, not over the full candidate pool)."
      >
        <BehaviorFunnel counts={activeCounts} rates={activeRates} />
      </Section>

      <Section
        id="dropoff"
        index="03"
        title="Drop-off analysis"
        description="Where the largest observed losses occur, stage by stage."
      >
        <DropOffTable counts={activeCounts} />
      </Section>

      <Section
        id="ratings"
        index="04"
        title="Rating distribution"
        description="Ratings exist only for completed bookings, and not every completion has one."
      >
        <RatingDistributionChart
          distribution={activeDistribution}
          highlightedRating={viewMode === 'per-task' ? selectedCandidate?.interaction?.rating ?? null : null}
        />
      </Section>

      {viewMode === 'per-task' ? (
        <Section
          id="population"
          index="05"
          title="Exposed population &amp; selected candidate"
          description="Every worker the exposure policy actually exposed for this task — select one to see its observed, realized journey."
        >
          <div className={styles.populationGrid}>
            <ExposedPopulationList
              candidates={behaviorTask.candidates}
              selectedWorkerId={selectedWorkerId}
              onSelectWorker={setSelectedWorkerId}
            />
            <BehaviorWorkerDetail candidate={selectedCandidate} />
          </div>
        </Section>
      ) : null}
    </>
  )
}
