import { Link } from 'react-router-dom'
import { Workbench } from '../../shell/Workbench'
import { Panel } from '../../ui/Panel'
import { SegmentedControl } from '../../ui/SegmentedControl'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { Readout, ReadoutRow } from '../../ui/Readout'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { EmptyState, ErrorState, LoadingState } from '../../ui/StateViews'
import { Term } from '../../ui/Term'
import { LadderPair } from '../../instruments/LadderPair'
import { RankShift } from '../../instruments/RankShift'
import { useResource } from '../../lib/hooks/useResource'
import { useMediaQuery } from '../../lib/hooks/useMediaQuery'
import { loadLiveRankingTask } from '../../lib/api'
import type { ResourceStatus } from '../../lib/api'
import { dateTime, fixed, pad, rupees, signed } from '../../lib/format'
import { FEATURE_KEY_TO_NAME } from '../../lib/format/features'
import type { FeatureKey } from '../../lib/format/features'
import { categoryLabel, zoneName } from '../../lib/derive'
import type { Category, Zone } from '../../lib/types'
import { isLiveRanked } from '../../lib/derive/ranking'
import type { LiveRankedCandidate } from '../../lib/derive/ranking'
import { FeatureVector } from '../shared/FeatureVector'
import { topNNote } from '../shared/topNNote'
import type { RankingDisplay } from './RankingStage'
import styles from './Ranking.module.css'

interface LiveRankingProps {
  taskId: string | null
  listStatus: ResourceStatus
  listError?: string
  onRetryList: () => void
  selectedWorkerId: string | null
  onSelectWorker: (workerId: string | null) => void
  display: RankingDisplay
  onDisplay: (display: RankingDisplay) => void
  zones: Zone[]
  categories: Category[]
}


export function LiveRanking({ taskId, listStatus, listError, onRetryList, selectedWorkerId, onSelectWorker, display, onDisplay, zones, categories }: LiveRankingProps) {
  const wide = useMediaQuery('(min-width: 1800px)')
  const displayOptions: { value: RankingDisplay; label: string }[] = [
    { value: 'ladders', label: wide ? 'Ladders + shift' : 'Ladders' },
    { value: 'shift', label: 'Rank shift' },
    { value: 'table', label: 'Table' },
  ]
  const ranking = useResource((signal) => (taskId ? loadLiveRankingTask(taskId, signal) : { data: undefined, source: 'live' as const, meta: {}, status: 'loading' as const }), [taskId])
  const task = ranking.status === 'ready' ? ranking.data : undefined
  // Typed as live-ranked: every live candidate carries M10's result.
  const candidates = (task?.candidates ?? []).filter(isLiveRanked)
  const selected = candidates.find((c) => c.workerId === selectedWorkerId) ?? null
  const topN = task?.topN ?? null

  let body
  if (!taskId) {
    body =
      listStatus === 'error' ? (
        <ErrorState title="The live task list could not be loaded." message={listError} onRetry={onRetryList} />
      ) : (
        <LoadingState label="Loading the live demo world’s tasks…" />
      )
  } else if (ranking.status === 'loading') {
    body = <LoadingState label={`Ranking ${taskId} with M10HistoryLGBMRanker and B0…`} />
  } else if (ranking.status === 'error') {
    body = <ErrorState title={`The live ranking for ${taskId} could not be loaded.`} message={ranking.error} onRetry={ranking.retry} />
  } else if (candidates.length === 0) {
    body = (
      <EmptyState title={`W(q) is empty for ${taskId}.`}>
        No worker passes the observable eligibility rule for this task, so there is nothing to rank.{' '}
        <Link to={`/candidates?task=${encodeURIComponent(taskId)}`}>See the rule in Candidates</Link>.
      </EmptyState>
    )
  } else if (display === 'shift') {
    body = (
      <RankShift
        rows={candidates.map((c) => ({ workerId: c.workerId, a: c.primary.rank, b: c.b0.rank }))}
        aLabel="M10HistoryLGBM"
        bLabel="B0"
        topN={topN}
        selectedWorkerId={selectedWorkerId}
        onSelect={onSelectWorker}
      />
    )
  } else if (display === 'table') {
    body = <LiveRankTable candidates={candidates} topN={topN} selectedWorkerId={selectedWorkerId} onSelect={onSelectWorker} />
  } else {
    const ladders = (
      <LadderPair
        idBase="live-ladders"
        left={{
          ladderId: 'm10',
          modelLabel: 'M10HistoryLGBMRanker',
          role: 'primary',
          roleLabel: 'primary · P(booking = 1)',
          rows: candidates.map((c) => ({ workerId: c.workerId, rank: c.primary.rank, score: c.primary.score })),
          topN,
          scoreLabel: 'score',
        }}
        right={{
          ladderId: 'b0',
          modelLabel: 'B0 — Nearest',
          role: 'baseline',
          roleLabel: 'baseline · −distance_ratio',
          rows: candidates.map((c) => ({ workerId: c.workerId, rank: c.b0.rank, score: c.b0.score })),
          topN,
          scoreLabel: 'score',
        }}
        selectedWorkerId={selectedWorkerId}
        onSelect={onSelectWorker}
      />
    )
    // ≥1800px: the instrument is ~1200px wide and two ladders alone leave
    // sparse rows — put the whole-pool rank shift beside them instead.
    body = wide ? (
      <div className={styles.wideComposition}>
        {ladders}
        <RankShift
          rows={candidates.map((c) => ({ workerId: c.workerId, a: c.primary.rank, b: c.b0.rank }))}
          aLabel="M10HistoryLGBM"
          bLabel="B0"
          topN={topN}
          selectedWorkerId={selectedWorkerId}
          onSelect={onSelectWorker}
          width={500}
        />
      </div>
    ) : (
      ladders
    )
  }

  return (
    <Workbench
      instrument={
        <Panel
          emphasis="primary"
          title={task ? `${task.taskId} · ${candidates.length} candidates` : (taskId ?? 'Live ranking')}
          description={
            topN !== null ? (
              <>
                Both models rank the same observable pool. Each model’s <Term term="top-N" /> ({topN}) is what it would show — a counterfactual ranking, not the logged exposure (see Exposure).
                {topNNote(candidates.length, topN) ? <> {topNNote(candidates.length, topN)}</> : null}
              </>
            ) : (
              'Both models rank the same observable pool.'
            )
          }
          actions={<SegmentedControl label="Display" hideLabel options={displayOptions} value={display} onChange={onDisplay} />}
        >
          {body}
        </Panel>
      }
      inspector={
        <Inspector
          label="Worker inspector"
          open={selected !== null}
          onClose={() => onSelectWorker(null)}
          selectionKey={selected?.workerId}
          title={selected?.workerId}
          subtitle={selected ? `${zoneName(zones, selected.zoneId)} · ${categoryLabel(categories, selected.declaredCategory) ?? 'no declared category'}` : undefined}
          announcement={selected ? `Inspecting ${selected.workerId}: M10 rank ${selected.primary.rank}, B0 rank ${selected.b0.rank}.` : undefined}
          empty={<p>Select a worker in either ladder, the rank-shift view or the table to see its feature vector, both ranks and both scores.</p>}
        >
          {selected ? <LiveWorkerDetail candidate={selected} topN={topN} /> : null}
        </Inspector>
      }
    >
      {task?.liveTask ? (
        <Panel title={`Task ${task.taskId}`} description="The observable task row the pool was built for (GET /api/ranking/<task_id>).">
          <KeyValueList
            columns={2}
            label="Task"
            items={[
              { key: 'Free text', value: task.liveTask.freeText },
              { key: 'Declared category', value: categoryLabel(categories, task.declaredCategory) ?? 'not declared', muted: !task.declaredCategory },
              { key: 'Zone', value: `${zoneName(zones, task.zoneId)} (${task.zoneId})` },
              { key: 'Budget', value: rupees(task.budget), muted: task.budget === null },
              { key: 'Posted', value: dateTime(task.liveTask.postedAt), mono: true },
              { key: 'Customer', value: task.liveTask.customerId, mono: true },
            ]}
          />
        </Panel>
      ) : null}
    </Workbench>
  )
}

function LiveRankTable({ candidates, topN, selectedWorkerId, onSelect }: { candidates: LiveRankedCandidate[]; topN: number | null; selectedWorkerId: string | null; onSelect: (id: string | null) => void }) {
  const columns: Column<LiveRankedCandidate>[] = [
    { key: 'worker', header: 'Worker', entity: true, render: (c) => c.workerId, sortValue: (c) => c.workerId },
    { key: 'm10Rank', header: 'M10 rank', align: 'num', render: (c) => pad(c.primary.rank), sortValue: (c) => c.primary.rank },
    { key: 'm10Score', header: 'M10 score', align: 'num', render: (c) => fixed(c.primary.score), sortValue: (c) => c.primary.score },
    { key: 'b0Rank', header: 'B0 rank', align: 'num', render: (c) => pad(c.b0.rank), sortValue: (c) => c.b0.rank },
    { key: 'b0Score', header: 'B0 score', align: 'num', render: (c) => fixed(c.b0.score), sortValue: (c) => c.b0.score },
    { key: 'shift', header: 'B0 − M10 rank', align: 'num', render: (c) => signed(c.b0.rank - c.primary.rank, 0), sortValue: (c) => c.b0.rank - c.primary.rank },
    { key: 'shown', header: topN !== null ? `M10 would show (top ${topN})` : 'M10 would show', render: (c) => (c.shown ? 'yes' : 'no'), sortValue: (c) => (c.shown ? 1 : 0) },
  ]
  return (
    <DataTable
      idBase="live-rank-table"
      caption="Every candidate’s rank and raw score under M10HistoryLGBMRanker and B0. Scores are on each model’s own scale and are not comparable across models."
      columns={columns}
      rows={candidates}
      getRowId={(c) => c.workerId}
      selectedId={selectedWorkerId}
      onSelect={onSelect}
      initialSort={{ key: 'm10Rank', direction: 'ascending' }}
    />
  )
}

function LiveWorkerDetail({ candidate, topN }: { candidate: LiveRankedCandidate; topN: number | null }) {
  const m10 = candidate.primary
  const shift = candidate.b0.rank - m10.rank
  const w = candidate.worker
  const featureEntries = (Object.keys(FEATURE_KEY_TO_NAME) as FeatureKey[]).map(
    (key) => [FEATURE_KEY_TO_NAME[key], candidate.features[key]] as [string, number | null | undefined],
  )
  return (
    <>
      <ReadoutRow label="Ranks and scores">
        <Readout label="M10 rank" value={pad(m10.rank)} tone="signal" detail={candidate.shown ? `inside top ${topN ?? 'N'} (would show)` : `outside top ${topN ?? 'N'}`} />
        <Readout label="B0 rank" value={pad(candidate.b0.rank)} detail={shift === 0 ? 'same position as M10' : `B0 places it ${Math.abs(shift)} ${shift > 0 ? 'lower' : 'higher'} than M10`} />
        <Readout label="M10 score" value={fixed(m10.score)} detail="raw P(booking = 1)" />
        <Readout label="B0 score" value={fixed(candidate.b0.score)} detail="−distance_ratio" />
      </ReadoutRow>

      <InspectorSection title="Observable feature vector (M10_HISTORY, 9 features)">
        <FeatureVector label="Feature vector" entries={featureEntries} />
      </InspectorSection>

      <InspectorSection title="How M10 scores this worker">
        <p className={styles.note}>
          M10HistoryLGBMRanker is a nonlinear LightGBM classifier over the nine features above, scoring raw P(booking = 1). It has no fixed per-feature weights, so no linear contribution breakdown is shown for it. That breakdown exists only for B1, in the fixture tab.
        </p>
      </InspectorSection>

      {w ? (
        <InspectorSection title="Declared worker profile">
          <KeyValueList
            items={[
              { key: 'Zone', value: w.zoneId, mono: true },
              { key: 'Service radius', value: `${fixed(w.serviceRadiusKm, 1)} km`, mono: true },
              { key: 'Years experience', value: String(w.yearsExperience), mono: true },
              { key: 'Declared price', value: rupees(w.declaredPrice), muted: w.declaredPrice === null },
              { key: 'Verified', value: w.verificationFlag ? 'yes' : 'no' },
              { key: 'Joined', value: dateTime(w.joinedAt), mono: true },
              { key: 'Sub-skill tags', value: w.declaredSubskillTags.length ? w.declaredSubskillTags.join(', ') : 'none', mono: true, stack: true },
            ]}
          />
        </InspectorSection>
      ) : null}
    </>
  )
}
