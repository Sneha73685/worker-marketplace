import { Panel } from '../../ui/Panel'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { Readout, ReadoutRow } from '../../ui/Readout'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { ChartTableToggle } from '../../ui/ChartTableToggle'
import { BehaviorJourney } from '../../instruments/BehaviorJourney'
import { RatingBars } from '../../instruments/RatingBars'
import { fixed, pad } from '../../lib/format'
import { terminalStage } from '../../lib/derive'
import type { BehaviorCandidate, BehaviorTask, RatingDistribution } from '../../lib/types'

/**
 * Behavior readouts shared verbatim by the live and fixture tabs: the
 * exposed-population table, the rating distribution and the journey
 * inspector, all over the existing BehaviorTask shape.
 */

const COLUMNS: Column<BehaviorCandidate>[] = [
  { key: 'worker', header: 'Worker', entity: true, render: (c) => c.workerId, sortValue: (c) => c.workerId },
  { key: 'exp', header: 'Exposure rank', align: 'num', render: (c) => pad(c.exposureRank), sortValue: (c) => c.exposureRank },
  { key: 'model', header: 'Model rank', align: 'num', render: (c) => pad(c.modelRank), sortValue: (c) => c.modelRank },
  { key: 'prop', header: 'π', align: 'num', render: (c) => fixed(c.propensity), sortValue: (c) => c.propensity },
  { key: 'terminal', header: 'Observed outcome', render: (c) => terminalStage(c), sortValue: (c) => c.interaction?.funnelDepth ?? -1 },
]

export function ExposedPopulationPanel({ bt, selectedWorkerId, onSelect }: { bt: BehaviorTask; selectedWorkerId: string | null; onSelect: (workerId: string | null) => void }) {
  return (
    <Panel title={`Exposed population · ${bt.taskId}`}>
      <DataTable
        idBase="exposed-population"
        caption="Every worker the exposure policy exposed for this task, with its observed outcome."
        captionHidden
        columns={COLUMNS}
        rows={bt.candidates}
        getRowId={(c) => c.workerId}
        selectedId={selectedWorkerId}
        onSelect={onSelect}
        initialSort={{ key: 'exp', direction: 'ascending' }}
      />
    </Panel>
  )
}

export function RatingPanel({ distribution, highlighted }: { distribution: RatingDistribution; highlighted: number | null }) {
  return (
    <Panel title="Rating distribution" description="Ratings exist only for completed bookings, and not every completion has one.">
      <ChartTableToggle
        label="Ratings"
        chartLabel="Bars"
        chart={<RatingBars distribution={distribution} highlighted={highlighted} />}
        table={
          <DataTable
            idBase="ratings-table"
            caption="Count of rated completions per rating value."
            columns={[
              { key: 'r', header: 'Rating', entity: true, render: (r: { v: number; n: number }) => r.v },
              { key: 'n', header: 'Completions', align: 'num', render: (r: { v: number; n: number }) => r.n },
            ]}
            rows={([1, 2, 3, 4, 5] as const).map((v) => ({ v, n: distribution[v] }))}
            getRowId={(r) => String(r.v)}
          />
        }
      />
    </Panel>
  )
}

export function JourneyInspector({ selected, onClose }: { selected: BehaviorCandidate | null; onClose: () => void }) {
  return (
    <Inspector
      label="Journey inspector"
      open={selected !== null}
      onClose={onClose}
      selectionKey={selected?.workerId}
      title={selected?.workerId}
      subtitle={selected ? terminalStage(selected) : undefined}
      announcement={selected ? `Inspecting ${selected.workerId}: ${terminalStage(selected)}` : undefined}
      empty={<p>Select a worker in the exposed population to see its observed path from exposure to outcome.</p>}
    >
      {selected ? (
        <>
          <ReadoutRow label="Exposure">
            <Readout label="Model rank" value={pad(selected.modelRank)} detail={selected.modelShown ? 'model-shown' : 'not model-shown'} />
            <Readout label="Exposure rank" value={pad(selected.exposureRank)} />
            <Readout label="Propensity π" value={fixed(selected.propensity)} tone="uncertainty" />
          </ReadoutRow>
          <InspectorSection title="Observed path">
            <BehaviorJourney candidate={selected} />
          </InspectorSection>
        </>
      ) : null}
    </Inspector>
  )
}
