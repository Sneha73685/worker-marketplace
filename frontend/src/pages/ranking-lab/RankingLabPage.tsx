import { useEffect, useState } from 'react'
import { PageHeader } from '../../components/page-header/PageHeader'
import { Section } from '../../components/section/Section'
import { ReadoutStrip } from '../../components/instrument/ReadoutStrip'
import type { ReadoutField } from '../../components/instrument/ReadoutStrip'
import { LadderPair } from '../../components/instrument/LadderPair'
import { TaskSelector } from '../../components/instrument/TaskSelector'
import { MockBadge } from '../../components/mock-badge/MockBadge'
import { WorkerDetail } from './WorkerDetail'
import {
  getCategories,
  getLiveRankingTask,
  getLiveRankingTaskList,
  getRankingTask,
  getRankingTaskList,
  getZones,
} from '../../lib/api'
import type { RankingTask, RankingTaskSummary } from '../../lib/types'
import styles from './RankingLabPage.module.css'

export function RankingLabPage() {
  const mockTaskList = getRankingTaskList()
  const zones = getZones()
  const categories = getCategories()

  // Live tasks (from demo/app.py's GET /api/tasks) are fetched once and
  // appended to the six authored fixtures — never replacing them, never
  // silently substituted if the backend is unreachable (liveListError just
  // means the selector shows six tasks instead of more, not zero).
  const [liveTaskList, setLiveTaskList] = useState<RankingTaskSummary[]>([])
  const [liveListError, setLiveListError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    getLiveRankingTaskList()
      .then((tasks) => {
        if (!cancelled) setLiveTaskList(tasks)
      })
      .catch((error: unknown) => {
        if (!cancelled) setLiveListError(error instanceof Error ? error.message : 'demo backend unreachable')
      })
    return () => {
      cancelled = true
    }
  }, [])

  const taskList = [...mockTaskList, ...liveTaskList]

  const [selectedTaskId, setSelectedTaskId] = useState(taskList[0]?.taskId ?? '')
  const [selectedWorkerId, setSelectedWorkerId] = useState<string | null>(null)
  const selectedSummary = taskList.find((t) => t.taskId === selectedTaskId)

  // A live task's full ranking is fetched on selection — never pre-fetched
  // for every live task up front, and never cached across selections here
  // (RankingTask objects are small; simplicity over a memoization layer
  // this screen does not need yet).
  const [liveTask, setLiveTask] = useState<RankingTask | undefined>(undefined)
  const [liveTaskLoading, setLiveTaskLoading] = useState(false)
  const [liveTaskError, setLiveTaskError] = useState<string | null>(null)

  useEffect(() => {
    if (selectedSummary?.source !== 'live') {
      setLiveTask(undefined)
      setLiveTaskError(null)
      return
    }
    let cancelled = false
    setLiveTaskLoading(true)
    setLiveTaskError(null)
    getLiveRankingTask(selectedTaskId)
      .then((result) => {
        if (cancelled) return
        setLiveTask(result)
        setLiveTaskLoading(false)
      })
      .catch((error: unknown) => {
        if (cancelled) return
        setLiveTaskError(error instanceof Error ? error.message : 'demo backend unreachable')
        setLiveTaskLoading(false)
      })
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTaskId, selectedSummary?.source])

  function handleSelectTask(taskId: string) {
    setSelectedTaskId(taskId)
    setSelectedWorkerId(null)
  }

  const task = selectedSummary?.source === 'live' ? liveTask : getRankingTask(selectedTaskId)

  if (!task) {
    return (
      <>
        <title>Ranking Lab — Worker Marketplace Research Console</title>
        <p className={styles.noData}>
          {selectedSummary?.source === 'live'
            ? liveTaskLoading
              ? 'Loading live ranking from the demo backend…'
              : `Could not load this task from the demo backend${liveTaskError ? `: ${liveTaskError}` : ''}. Is demo/app.py running on localhost:8000?`
            : 'No ranking fixture is loaded.'}
        </p>
      </>
    )
  }

  const zoneName = zones.find((z) => z.zoneId === task.zoneId)?.name ?? task.zoneId
  const categoryLabel = task.declaredCategory
    ? categories.find((c) => c.categoryId === task.declaredCategory)?.label ?? task.declaredCategory
    : null

  const headerFields: ReadoutField[] = [
    { label: 'Task', value: task.taskId },
    { label: 'Category', value: categoryLabel ?? 'not declared', muted: !categoryLabel },
    { label: 'Zone', value: zoneName },
    { label: 'Urgency', value: task.urgency },
    { label: 'Budget', value: task.budget !== null ? `₹${task.budget}` : 'not declared', muted: task.budget === null },
    { label: 'Candidates', value: String(task.candidates.length) },
  ]

  const selectedCandidate = selectedWorkerId ? task.candidates.find((c) => c.workerId === selectedWorkerId) ?? null : null

  const isLive = task.source === 'live'
  const secondarySide = isLive
    ? {
        modelId: task.candidates[0]?.primaryModelId ?? 'm10_history_lgbm',
        modelLabel: 'M10HistoryLGBM — LightGBM (live)',
        candidates: task.candidates.map((c) => ({ workerId: c.workerId, rank: c.primary!.rank, score: c.primary!.score })),
      }
    : {
        modelId: 'b1',
        modelLabel: 'B1 — Weighted',
        candidates: task.candidates.map((c) => ({ workerId: c.workerId, rank: c.b1!.rank, score: c.b1!.score })),
      }

  return (
    <>
      <title>Ranking Lab — Worker Marketplace Research Console</title>

      <PageHeader
        title="Ranking Lab"
        questionLabel="Question this screen answers"
        question="How do different ranking models order the same observable candidate pool?"
      />

      {liveListError ? (
        <p className={styles.noData}>Demo backend unreachable for the live task list ({liveListError}) — showing fixture tasks only.</p>
      ) : null}

      <Section
        id="task-investigation"
        index="01"
        title="Task investigation"
        description="Every candidate below is drawn from this one task's eligible pool — the same observable inputs, ranked two different ways."
      >
        <div className={styles.investigation}>
          <div className={styles.badgeRow}>
            {isLive ? <MockBadge label={`Live — ${task.taskId} from demo/app.py`} /> : <MockBadge />}
          </div>
          <TaskSelector
            tasks={taskList}
            selectedTaskId={selectedTaskId}
            onSelectTask={handleSelectTask}
            categories={categories}
            zones={zones}
          />
          <ReadoutStrip fields={headerFields} aria-label="Task summary" />
        </div>
      </Section>

      <Section
        id="model-rankings"
        index="02"
        title="Model rankings"
        description={
          isLive
            ? 'B0 sorts by distance alone. M10HistoryLGBM is this project\'s primary demo recommender (LightGBM over 9 observable features). Select a candidate to link it across both.'
            : 'B0 sorts by distance alone. B1 combines seven observable features with fixed weights. Select a candidate to link it across both.'
        }
      >
        <LadderPair
          primary={{
            modelId: 'b0',
            modelLabel: 'B0 — Nearest',
            candidates: task.candidates.map((c) => ({ workerId: c.workerId, rank: c.b0.rank, score: c.b0.score })),
          }}
          secondary={secondarySide}
          selectedWorkerId={selectedWorkerId}
          onSelectWorker={setSelectedWorkerId}
        />
      </Section>

      <Section
        id="selected-candidate"
        index="03"
        title="Selected candidate"
        description="Why the observable feature vector produced these scores — never hidden competence, reliability, or suitability."
      >
        <WorkerDetail candidate={selectedCandidate} />
      </Section>
    </>
  )
}
