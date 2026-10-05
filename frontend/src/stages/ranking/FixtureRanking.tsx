import { Workbench } from '../../shell/Workbench'
import { Panel } from '../../ui/Panel'
import { SegmentedControl } from '../../ui/SegmentedControl'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { Readout, ReadoutRow } from '../../ui/Readout'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { EmptyState } from '../../ui/StateViews'
import { ProvenanceChip } from '../../ui/Provenance'
import { LadderPair } from '../../instruments/LadderPair'
import { useResource } from '../../lib/hooks/useResource'
import { B1_WEIGHTS, loadFixtureRankingTask } from '../../lib/api'
import { fixed, pad, signed } from '../../lib/format'
import { FEATURE_KEY_TO_NAME } from '../../lib/format/features'
import { zoneName } from '../../lib/derive'
import type { ObservableFeatures, Zone } from '../../lib/types'
import { isFixtureRanked } from '../../lib/derive/ranking'
import type { FixtureRankedCandidate } from '../../lib/derive/ranking'
import { FeatureVector } from '../shared/FeatureVector'
import type { RankingDisplay } from './RankingStage'
import styles from './Ranking.module.css'

type B1Key = keyof typeof B1_WEIGHTS

const B1_KEYS: B1Key[] = ['distanceRatio', 'categoryMatch', 'lexicalOverlap', 'yearsExperience', 'priceFit', 'verificationFlag', 'smoothedReputation']

interface Contribution {
  key: B1Key
  name: string
  signedValue: number
  weight: number
  contribution: number
  note?: string
}

/** models/b1_weighted.py's exact linear combination, row by row. */
function contributions(features: ObservableFeatures): Contribution[] {
  return B1_KEYS.map((key) => {
    const weight = B1_WEIGHTS[key]
    const name = FEATURE_KEY_TO_NAME[key]
    if (key === 'distanceRatio') {
      const v = -features.distanceRatio
      return { key, name, signedValue: v, weight, contribution: weight * v, note: 'entered as −distance_ratio' }
    }
    if (key === 'categoryMatch') {
      const v = features.categoryMatch ?? 0
      return { key, name, signedValue: v, weight, contribution: weight * v, note: features.categoryMatch === null ? 'null folded to 0 inside B1 only' : undefined }
    }
    const v = features[key] as number
    return { key, name, signedValue: v, weight, contribution: weight * v }
  })
}

const DISPLAY_OPTIONS: { value: RankingDisplay; label: string }[] = [
  { value: 'ladders', label: 'Ladders' },
  { value: 'table', label: 'Table' },
]

interface FixtureRankingProps {
  taskId: string | null
  selectedWorkerId: string | null
  onSelectWorker: (workerId: string | null) => void
  display: RankingDisplay
  onDisplay: (display: RankingDisplay) => void
  zones: Zone[]
}

/** Secondary, clearly-labeled fixture: B0 vs B1 with B1's linear contribution analysis. */
export function FixtureRanking({ taskId, selectedWorkerId, onSelectWorker, display, onDisplay, zones }: FixtureRankingProps) {
  const res = useResource(() => loadFixtureRankingTask(taskId ?? ''), [taskId])
  const task = res.data
  const candidates = (task?.candidates ?? []).filter(isFixtureRanked)
  const selected = candidates.find((c) => c.workerId === selectedWorkerId) ?? null

  const columns: Column<FixtureRankedCandidate>[] = [
    { key: 'worker', header: 'Worker', entity: true, render: (c) => c.workerId, sortValue: (c) => c.workerId },
    { key: 'b0Rank', header: 'B0 rank', align: 'num', render: (c) => pad(c.b0.rank), sortValue: (c) => c.b0.rank },
    { key: 'b0Score', header: 'B0 score', align: 'num', render: (c) => fixed(c.b0.score), sortValue: (c) => c.b0.score },
    { key: 'b1Rank', header: 'B1 rank', align: 'num', render: (c) => pad(c.b1.rank), sortValue: (c) => c.b1.rank },
    { key: 'b1Score', header: 'B1 score', align: 'num', render: (c) => fixed(c.b1.score), sortValue: (c) => c.b1.score },
  ]

  return (
    <Workbench
      instrument={
        <Panel
          emphasis="primary"
          title={task ? `${task.taskId} · B0 vs B1` : 'Fixture ranking'}
          description="Linear contribution analysis: B1 is a fixed weighted sum of seven observable features, so each worker’s score decomposes exactly."
          actions={<SegmentedControl label="Display" hideLabel options={DISPLAY_OPTIONS} value={display} onChange={onDisplay} />}
        >
          <div className={styles.fixtureBadge}>
            <ProvenanceChip kind="fixture" source="lib/mock-data/ranking.ts" fields={[{ key: 'Comparison', value: 'B0 vs B1' }]} compact />
          </div>
          {!task ? (
            <EmptyState title={taskId ? `${taskId} is not one of the six fixture tasks.` : 'Select a fixture task.'}>Choose one in the Task picker above.</EmptyState>
          ) : display === 'table' ? (
            <DataTable
              idBase="fixture-rank-table"
              caption="Each candidate’s rank and score under B0 and B1 (fixture). Scores are on each model’s own scale."
              columns={columns}
              rows={candidates}
              getRowId={(c) => c.workerId}
              selectedId={selectedWorkerId}
              onSelect={onSelectWorker}
              initialSort={{ key: 'b1Rank', direction: 'ascending' }}
            />
          ) : (
            <LadderPair
              idBase="fixture-ladders"
              left={{
                ladderId: 'fx-b0',
                modelLabel: 'B0 — Nearest',
                role: 'baseline',
                roleLabel: 'baseline · −distance_ratio',
                rows: candidates.map((c) => ({ workerId: c.workerId, rank: c.b0.rank, score: c.b0.score })),
                topN: null,
                scoreLabel: 'score',
              }}
              right={{
                ladderId: 'fx-b1',
                modelLabel: 'B1 — Weighted',
                role: 'compared',
                roleLabel: 'weighted sum of 7 features',
                rows: candidates.map((c) => ({ workerId: c.workerId, rank: c.b1.rank, score: c.b1.score })),
                topN: null,
                scoreLabel: 'score',
              }}
              selectedWorkerId={selectedWorkerId}
              onSelect={onSelectWorker}
            />
          )}
        </Panel>
      }
      inspector={
        <Inspector
          label="Worker inspector"
          open={selected !== null}
          onClose={() => onSelectWorker(null)}
          selectionKey={selected?.workerId}
          title={selected?.workerId}
          subtitle={selected ? `${zoneName(zones, selected.zoneId)} · ${selected.declaredCategory ?? 'no declared category'} · fixture` : undefined}
          announcement={selected ? `Inspecting ${selected.workerId}: B0 rank ${selected.b0.rank}, B1 rank ${selected.b1.rank}.` : undefined}
          empty={<p>Select a worker to see why B1’s fixed weights placed it where they did.</p>}
        >
          {selected ? <FixtureWorkerDetail candidate={selected} /> : null}
        </Inspector>
      }
    />
  )
}

function FixtureWorkerDetail({ candidate }: { candidate: FixtureRankedCandidate }) {
  const b1 = candidate.b1
  const rows = contributions(candidate.features)
  const sum = rows.reduce((s, r) => s + r.contribution, 0)
  const shift = b1.rank - candidate.b0.rank
  const columns: Column<Contribution>[] = [
    {
      key: 'feature',
      header: 'Feature',
      entity: true,
      render: (r) => (
        <>
          {r.name}
          {r.note ? <span className={styles.cellNote}>{r.note}</span> : null}
        </>
      ),
    },
    { key: 'value', header: 'Value', align: 'num', render: (r) => fixed(r.signedValue) },
    { key: 'weight', header: 'Weight', align: 'num', render: (r) => fixed(r.weight, 2) },
    { key: 'contribution', header: 'Contribution', align: 'num', render: (r) => signed(r.contribution) },
  ]
  return (
    <>
      <ReadoutRow label="Ranks and scores">
        <Readout label="B0 rank" value={pad(candidate.b0.rank)} />
        <Readout label="B1 rank" value={pad(b1.rank)} detail={shift === 0 ? 'same as B0' : `${Math.abs(shift)} ${shift > 0 ? 'lower' : 'higher'} than B0`} />
        <Readout label="B0 score" value={fixed(candidate.b0.score)} detail="−distance_ratio" />
        <Readout label="B1 score" value={fixed(b1.score)} detail="fixed linear sum" />
      </ReadoutRow>
      <InspectorSection title="B1 contribution breakdown">
        <DataTable
          idBase={`contrib-${candidate.workerId}`}
          caption="feature × weight = contribution (models/b1_weighted.py, config/model/b1_weights.yaml)"
          columns={columns}
          rows={rows}
          getRowId={(r) => r.key}
          footer={
            <tr>
              <th scope="row" colSpan={3} className={styles.sumLabel}>
                Sum (= B1 score)
              </th>
              <td className={styles.sumValue}>{signed(sum)}</td>
            </tr>
          }
        />
        <p className={styles.note}>A fixed linear combination of observable features — not a probability and not a confidence estimate.</p>
      </InspectorSection>
      <InspectorSection title="Observable feature vector (B1, 7 features)">
        <FeatureVector label="Feature vector" entries={B1_KEYS.map((k) => [FEATURE_KEY_TO_NAME[k], candidate.features[k]] as [string, number | null])} />
      </InspectorSection>
    </>
  )
}
