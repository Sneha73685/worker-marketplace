import { useState } from 'react'
import { PageHeader } from '../../components/page-header/PageHeader'
import { Section } from '../../components/section/Section'
import { ReadoutStrip } from '../../components/instrument/ReadoutStrip'
import type { ReadoutField } from '../../components/instrument/ReadoutStrip'
import { TaskSelector } from '../../components/instrument/TaskSelector'
import { SegmentedControl } from '../../components/instrument/SegmentedControl'
import { ExposureLadder } from '../../components/instrument/ExposureLadder'
import { PropensityStrip } from '../../components/instrument/PropensityStrip'
import { ExposureWorkerDetail } from './ExposureWorkerDetail'
import { MetricReadout } from '../../components/metric-readout/MetricReadout'
import {
  computeExposureDiagnostics,
  getCategories,
  getExposureTask,
  getPooledExposureMetrics,
  getRankingModelOptions,
  getRankingTaskList,
  getZones,
} from '../../lib/api'
import type { ExposureCounts, ExposureRates, RankingModelId } from '../../lib/types'
import styles from './ExposureObservatoryPage.module.css'

type ViewMode = 'per-task' | 'pooled'

const VIEW_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: 'per-task', label: 'Per task' },
  { value: 'pooled', label: 'Pooled' },
]

function formatRate(value: number): string {
  return Number.isNaN(value) ? '—' : `${(value * 100).toFixed(1)}%`
}

function formatDisplacement(value: number): string {
  return Number.isNaN(value) ? '—' : value.toFixed(2)
}

interface DiagnosticsProps {
  counts: ExposureCounts
  rates: ExposureRates
  epsilon: number
  topN: number
}

function ExposureDiagnostics({ counts, rates, epsilon, topN }: DiagnosticsProps) {
  return (
    <div className={styles.diagnostics}>
      <div className={styles.metricsRow}>
        <MetricReadout label="Candidate pool" value={counts.candidateCount} />
        <MetricReadout label="Model shown" value={counts.modelShownCount} />
        <MetricReadout label="Actual exposure" value={counts.exposedCount} />
        <MetricReadout label="Shown ∩ exposed" value={counts.modelShownAndExposedCount} />
        <MetricReadout label="Shown ∩ not exposed" value={counts.modelShownButUnexposedCount} />
        <MetricReadout label="Not-shown ∩ exposed" value={counts.exposedButNotModelShownCount} />
        <MetricReadout
          label="Neither"
          value={counts.candidateCount - counts.modelShownAndExposedCount - counts.modelShownButUnexposedCount - counts.exposedButNotModelShownCount}
        />
      </div>
      <div className={styles.metricsRow}>
        <MetricReadout label="Exposure rate" value={formatRate(rates.exposureRate)} detail="exposed / candidates" />
        <MetricReadout
          label="Mean rank displacement"
          value={formatDisplacement(rates.meanRankDisplacement)}
          detail="mean |model rank − exposure rank|, exposed only"
        />
        <MetricReadout label="Epsilon" value={epsilon.toFixed(2)} />
        <MetricReadout label="Top-N" value={topN} />
      </div>
    </div>
  )
}

export function ExposureObservatoryPage() {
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

  const exposureTask = getExposureTask(selectedTaskId, selectedModelId)
  const pooled = getPooledExposureMetrics(selectedModelId)
  const perTaskDiagnostics = exposureTask ? computeExposureDiagnostics(exposureTask.candidates) : null

  if (!exposureTask || !perTaskDiagnostics) {
    return (
      <>
        <title>Exposure Observatory — Worker Marketplace Research Console</title>
        <p className={styles.noData}>No exposure fixture is loaded.</p>
      </>
    )
  }

  const zoneName = zones.find((z) => z.zoneId === exposureTask.zoneId)?.name ?? exposureTask.zoneId
  const categoryLabel = exposureTask.declaredCategory
    ? categories.find((c) => c.categoryId === exposureTask.declaredCategory)?.label ?? exposureTask.declaredCategory
    : null

  const configFields: ReadoutField[] = [
    { label: 'Model / ranking policy', value: modelOptions.find((m) => m.value === selectedModelId)?.label ?? selectedModelId },
    { label: 'Exposure / logging policy', value: exposureTask.policy.policyId },
    { label: 'Epsilon', value: exposureTask.policy.epsilon.toFixed(2) },
    { label: 'Top-N', value: String(exposureTask.policy.topN) },
    { label: 'Candidates', value: String(exposureTask.candidates.length) },
  ]

  const taskFields: ReadoutField[] = [
    { label: 'Task', value: exposureTask.taskId },
    { label: 'Category', value: categoryLabel ?? 'not declared', muted: !categoryLabel },
    { label: 'Zone', value: zoneName },
    { label: 'Urgency', value: exposureTask.urgency },
    { label: 'Budget', value: exposureTask.budget !== null ? `₹${exposureTask.budget}` : 'not declared', muted: exposureTask.budget === null },
  ]

  const selectedCandidate = selectedWorkerId
    ? exposureTask.candidates.find((c) => c.workerId === selectedWorkerId) ?? null
    : null

  const taskExposedPropensities = exposureTask.candidates
    .filter((c) => c.exposed && c.propensity !== null)
    .map((c) => c.propensity as number)
    .sort((a, b) => a - b)
  const taskQuantiles = {
    p01: taskExposedPropensities[0] ?? NaN,
    p50: taskExposedPropensities[Math.floor((taskExposedPropensities.length - 1) / 2)] ?? NaN,
    p99: taskExposedPropensities[taskExposedPropensities.length - 1] ?? NaN,
  }
  // Reuse the pooled machinery's own real quantile function for anything
  // shown numerically — this task-local summary is presentation-only
  // (p50 as "middle of a sorted small array" reads clearly for ~7 points).

  return (
    <>
      <title>Exposure Observatory — Worker Marketplace Research Console</title>

      <PageHeader
        title="Exposure Observatory"
        questionLabel="Question this screen answers"
        question="How did actual marketplace exposure diverge from what the model would have shown?"
      />

      <Section
        id="configuration"
        index="01"
        title="Task &amp; policy configuration"
        description="The exposure policy runs once per task, independent of which model you compare it against — switching models changes what counts as 'shown,' never what was actually exposed."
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

      {viewMode === 'per-task' ? (
        <Section
          id="ladder"
          index="02"
          title="Model ranking vs. actual exposure"
          description="Left: every candidate at its real model rank, with the model's top-N boundary marked. Right: exposure's own order — never inferred from the model."
        >
          <ExposureLadder
            candidates={exposureTask.candidates}
            topN={exposureTask.policy.topN}
            modelLabel={modelOptions.find((m) => m.value === selectedModelId)?.label ?? selectedModelId}
            policyId={exposureTask.policy.policyId}
            selectedWorkerId={selectedWorkerId}
            onSelectWorker={setSelectedWorkerId}
          />
        </Section>
      ) : null}

      <Section
        id="propensity"
        index={viewMode === 'per-task' ? '03' : '02'}
        title="Propensity distribution"
        description={
          viewMode === 'per-task'
            ? "This task's exposed candidates only — the logged π(w, r∣q) for each, never recomputed here."
            : 'Every exposed candidate across every fixture task, pooled — the support this policy actually produced.'
        }
      >
        {viewMode === 'per-task' ? (
          <PropensityStrip
            p01={taskQuantiles.p01}
            p50={taskQuantiles.p50}
            p99={taskQuantiles.p99}
            highlightedValue={selectedCandidate?.exposed ? selectedCandidate.propensity : null}
            highlightedLabel={selectedCandidate?.workerId}
            populationLabel={`${taskExposedPropensities.length} exposed candidate${taskExposedPropensities.length === 1 ? '' : 's'}, this task`}
          />
        ) : (
          <PropensityStrip
            p01={pooled.propensityQuantiles.p01}
            p50={pooled.propensityQuantiles.p50}
            p99={pooled.propensityQuantiles.p99}
            populationLabel={`${pooled.counts.exposedCount} exposed candidates, pooled across ${pooled.taskCount} tasks`}
          />
        )}
      </Section>

      <Section
        id="diagnostics"
        index={viewMode === 'per-task' ? '04' : '03'}
        title="Exposure diagnostics"
        description={viewMode === 'per-task' ? 'This task only.' : `Pooled across all ${pooled.taskCount} fixture tasks.`}
      >
        <ExposureDiagnostics
          counts={viewMode === 'per-task' ? perTaskDiagnostics.counts : pooled.counts}
          rates={viewMode === 'per-task' ? perTaskDiagnostics.rates : pooled.rates}
          epsilon={exposureTask.policy.epsilon}
          topN={exposureTask.policy.topN}
        />
      </Section>

      {viewMode === 'per-task' ? (
        <Section
          id="selected-candidate"
          index="05"
          title="Selected candidate"
          description="What actually happened to this candidate — never a fabricated exposure rank for one the policy didn't expose."
        >
          <ExposureWorkerDetail
            candidate={selectedCandidate}
            taskPropensityQuantiles={taskExposedPropensities.length ? taskQuantiles : null}
            exposedCountThisTask={taskExposedPropensities.length}
          />
        </Section>
      ) : null}
    </>
  )
}
