import { Span } from '../../shell/Workbench'
import { Panel } from '../../ui/Panel'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { Readout, ReadoutRow } from '../../ui/Readout'
import { DataTable } from '../../ui/DataTable'
import { ChartTableToggle } from '../../ui/ChartTableToggle'
import { Term } from '../../ui/Term'
import { ExposureMarker } from '../../instruments/ExposureMarker'
import { PartitionMatrix } from '../../instruments/PartitionMatrix'
import { PropensityDots } from '../../instruments/PropensityDots'
import { exposureState, EXPOSURE_STATE_LABEL } from '../../lib/api'
import { fixed, pad, pct } from '../../lib/format'
import type { ExposureCandidate, ExposureCounts, ExposureRates, ExposureTask } from '../../lib/types'
import type { TaskPoint } from './points'
import styles from './Exposure.module.css'

/**
 * One task's per-task Exposure readouts — shared verbatim by the live and
 * fixture tabs, so both render the same instruments from the same
 * ExposureTask shape: the candidate inspector, the shown × exposed
 * partition, and the logged propensities.
 */

/** "π ranks k of n" over this task's logged propensities (ties share the
 * higher rank) — computed from the values on screen, nothing new. */
function propensityRankStatement(value: number, all: number[]): string {
  const higher = all.filter((v) => v > value).length
  const tied = all.filter((v) => v === value).length
  return `π ranks ${higher + 1} of ${all.length} logged propensities in this task${tied > 1 ? ` (tied with ${tied - 1} other${tied > 2 ? 's' : ''})` : ''}; the highlighted point in Logged propensities is this candidate.`
}

interface InspectorProps {
  selected: ExposureCandidate | null
  topN: number | undefined
  modelLabel: string
  taskPoints: TaskPoint[]
  onClose: () => void
}

export function ExposureInspector({ selected, topN, modelLabel, taskPoints, onClose }: InspectorProps) {
  return (
    <Inspector
      label="Candidate inspector"
      open={selected !== null}
      onClose={onClose}
      selectionKey={selected?.workerId}
      title={selected?.workerId}
      subtitle={selected ? EXPOSURE_STATE_LABEL[exposureState(selected)] : undefined}
      announcement={selected ? `Inspecting ${selected.workerId}: ${EXPOSURE_STATE_LABEL[exposureState(selected)]}` : undefined}
      empty={<p>Select a candidate in either column to see what actually happened to it.</p>}
    >
      {selected ? (
        <>
          <p className={styles.state}>
            <ExposureMarker state={exposureState(selected)} size={14} /> {EXPOSURE_STATE_LABEL[exposureState(selected)]}
          </p>
          <ReadoutRow label="Ranks">
            <Readout label="Model rank" value={pad(selected.modelRank)} detail={selected.modelShown ? `inside top ${topN}` : `outside top ${topN}`} />
            <Readout label="Exposure rank" value={pad(selected.exposureRank)} detail={selected.exposed ? 'logged' : 'not exposed'} />
            <Readout
              label="Rank displacement"
              value={selected.exposed && selected.exposureRank !== null ? String(Math.abs(selected.modelRank - selected.exposureRank)) : '—'}
              detail="|model rank − exposure rank|"
              tone="bias"
            />
            <Readout label="Propensity π" value={fixed(selected.propensity)} tone="uncertainty" detail={selected.exposed ? 'logged at exposure' : 'undefined — not exposed'} />
          </ReadoutRow>
          <InspectorSection title="Record">
            <KeyValueList
              items={[
                { key: 'Model score', value: fixed(selected.modelScore), mono: true, hint: `${modelLabel}, own scale` },
                { key: 'Model-shown', value: selected.modelShown ? 'yes' : 'no' },
                { key: 'Exposed', value: selected.exposed ? 'yes' : 'no' },
              ]}
            />
          </InspectorSection>
          {selected.exposed && selected.propensity !== null ? (
            <p className={styles.rankNote}>{propensityRankStatement(selected.propensity, taskPoints.map((pt) => pt.value))}</p>
          ) : null}
        </>
      ) : null}
    </Inspector>
  )
}

interface TaskPanelsProps {
  et: ExposureTask
  diag: { counts: ExposureCounts; rates: ExposureRates }
  taskPoints: TaskPoint[]
  selectedWorkerId: string | null
  onSelect: (workerId: string | null) => void
}

export function ExposureTaskPanels({ et, diag, taskPoints, selectedWorkerId, onSelect }: TaskPanelsProps) {
  const propTable = (
    <DataTable
      idBase="propensity-table"
      caption="Logged propensity of each exposed candidate (π, as recorded by the exposure policy)."
      columns={[
        { key: 'worker', header: 'Worker', entity: true, render: (c: ExposureCandidate) => c.workerId },
        { key: 'rank', header: 'Exposure rank', align: 'num', render: (c: ExposureCandidate) => pad(c.exposureRank), sortValue: (c: ExposureCandidate) => c.exposureRank },
        { key: 'p', header: 'π', align: 'num', render: (c: ExposureCandidate) => fixed(c.propensity), sortValue: (c: ExposureCandidate) => c.propensity },
      ]}
      rows={et.candidates.filter((c) => c.exposed)}
      getRowId={(c) => c.workerId}
      selectedId={selectedWorkerId}
      onSelect={onSelect}
      initialSort={{ key: 'rank', direction: 'ascending' }}
    />
  )
  return (
    <>
      <Span cols={6}>
        <Panel title="Shown × exposed partition">
          <PartitionMatrix counts={diag.counts} topN={et.policy.topN} scopeLabel={`Task ${et.taskId}`} />
          <div className={styles.readouts}>
            <ReadoutRow label="Task rates">
              <Readout label="Exposure rate" value={pct(diag.rates.exposureRate)} detail="exposed / candidates" />
              <Readout label="Mean rank displacement" value={fixed(diag.rates.meanRankDisplacement, 2)} detail="exposed only" tone="bias" />
            </ReadoutRow>
          </div>
        </Panel>
      </Span>
      <Span cols={6}>
        <Panel title="Logged propensities" description={<>Each exposed candidate’s <Term term="π(w,r|q)" />, never recomputed here.</>}>
          <ChartTableToggle label="Propensities" chartLabel="Points" chart={<PropensityDots points={taskPoints} highlightId={selectedWorkerId} populationLabel={`Task ${et.taskId}`} />} table={propTable} />
        </Panel>
      </Span>
    </>
  )
}
