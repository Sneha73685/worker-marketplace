import { useCallback, useMemo } from 'react'
import { StageFrame } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { SegmentedControl } from '../../ui/SegmentedControl'
import { EntityPicker } from '../../ui/EntityPicker'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { Readout, ReadoutRow } from '../../ui/Readout'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { ChartTableToggle } from '../../ui/ChartTableToggle'
import { Disclosure } from '../../ui/Disclosure'
import { Term } from '../../ui/Term'
import { ExposureLadder } from '../../instruments/ExposureLadder'
import { ExposureMarker } from '../../instruments/ExposureMarker'
import { PartitionMatrix } from '../../instruments/PartitionMatrix'
import { PropensityDots } from '../../instruments/PropensityDots'
import { useResource } from '../../lib/hooks/useResource'
import { getRankingModelOptions, loadExposureTask, loadPooledExposure, computeExposureDiagnostics, exposureState, EXPOSURE_STATE_LABEL } from '../../lib/api'
import { fixed, pad, pct } from '../../lib/format'
import type { ExposureCandidate, RankingModelId } from '../../lib/types'
import { useStageParams, enumParam, stringParam } from '../../state/useStageParams'
import { useFixtureTask } from '../shared/useFixtureTask'
import { CarriedMismatch } from '../shared/CarriedMismatch'
import { fixtureTaskOption } from '../shared/taskOptions'
import { useReference } from '../shared/useReference'
import styles from './Exposure.module.css'

const PARAMS = {
  view: enumParam(['task', 'pooled'] as const, 'task'),
  model: enumParam(['b0', 'b1'] as const, 'b1'),
  task: stringParam,
  worker: stringParam,
}

/** "π ranks k of n" over this task's logged propensities (ties share the
 * higher rank) — computed from the values on screen, nothing new. */
function propensityRankStatement(value: number, all: number[]): string {
  const higher = all.filter((v) => v > value).length
  const tied = all.filter((v) => v === value).length
  return `π ranks ${higher + 1} of ${all.length} logged propensities in this task${tied > 1 ? ` (tied with ${tied - 1} other${tied > 2 ? 's' : ''})` : ''}; the highlighted point in Logged propensities is this candidate.`
}

const VIEW_OPTIONS = [
  { value: 'task' as const, label: 'Per task' },
  { value: 'pooled' as const, label: 'Pooled' },
]

/**
 * 04 Exposure — fixture, B0/B1. How logged exposure under baseline_v1
 * diverged from what the selected model would have shown. The exposure
 * policy runs once per task; switching models changes what counts as
 * "shown", never what was exposed.
 */
export function ExposureStage() {
  const [params, setParams] = useStageParams(PARAMS)
  const { zones, categories } = useReference()
  const modelOptions = getRankingModelOptions()
  const modelLabel = modelOptions.find((m) => m.value === params.model)?.label ?? params.model
  const setTask = useCallback((task: string, replace: boolean) => setParams({ task, worker: null }, { replace }), [setParams])
  const { tasks, task, mismatch } = useFixtureTask(params.task, setTask)

  const exposure = useResource(() => loadExposureTask(task?.taskId ?? '', params.model), [task?.taskId, params.model])
  const pooled = useResource(() => loadPooledExposure(params.model), [params.model])
  const et = exposure.data
  const diag = et ? computeExposureDiagnostics(et.candidates) : null
  const selected = et?.candidates.find((c) => c.workerId === params.worker) ?? null

  // Pooled propensities: every exposed candidate across every fixture task (actual values).
  const pooledPoints = useMemo(
    () =>
      tasks.flatMap((t) =>
        (loadExposureTask(t.taskId, params.model).data?.candidates ?? [])
          .filter((c) => c.exposed && c.propensity !== null)
          .map((c) => ({ id: `${t.taskId}:${c.workerId}`, value: c.propensity as number })),
      ),
    [tasks, params.model],
  )
  const perTaskRows = useMemo(
    () =>
      tasks.map((t) => {
        const cands = loadExposureTask(t.taskId, params.model).data?.candidates ?? []
        return { taskId: t.taskId, ...computeExposureDiagnostics(cands) }
      }),
    [tasks, params.model],
  )

  const policy = et?.policy ?? null
  const taskPoints = (et?.candidates ?? []).filter((c) => c.exposed && c.propensity !== null).map((c) => ({ id: c.workerId, value: c.propensity as number }))
  const isTask = params.view === 'task'

  const propTable = (rows: ExposureCandidate[]) => (
    <DataTable
      idBase="propensity-table"
      caption="Logged propensity of each exposed candidate (π, as recorded by the exposure policy)."
      columns={[
        { key: 'worker', header: 'Worker', entity: true, render: (c: ExposureCandidate) => c.workerId },
        { key: 'rank', header: 'Exposure rank', align: 'num', render: (c: ExposureCandidate) => pad(c.exposureRank), sortValue: (c: ExposureCandidate) => c.exposureRank },
        { key: 'p', header: 'π', align: 'num', render: (c: ExposureCandidate) => fixed(c.propensity), sortValue: (c: ExposureCandidate) => c.propensity },
      ]}
      rows={rows.filter((c) => c.exposed)}
      getRowId={(c) => c.workerId}
      selectedId={params.worker}
      onSelect={(worker) => setParams({ worker }, { replace: true })}
      initialSort={{ key: 'rank', direction: 'ascending' }}
    />
  )

  const perTaskColumns: Column<(typeof perTaskRows)[number]>[] = [
    { key: 'task', header: 'Task', entity: true, render: (r) => r.taskId },
    { key: 'cand', header: 'Candidates', align: 'num', render: (r) => r.counts.candidateCount },
    { key: 'shown', header: 'Model-shown', align: 'num', render: (r) => r.counts.modelShownCount },
    { key: 'exposed', header: 'Exposed', align: 'num', render: (r) => r.counts.exposedCount },
    { key: 'both', header: 'Shown ∩ exposed', align: 'num', render: (r) => r.counts.modelShownAndExposedCount },
    { key: 'outside', header: 'Exposed outside shown', align: 'num', render: (r) => r.counts.exposedButNotModelShownCount },
    { key: 'rate', header: 'Exposure rate', align: 'num', render: (r) => pct(r.rates.exposureRate), sortValue: (r) => r.rates.exposureRate },
  ]

  return (
    <StageFrame
      stageId="exposure"
      scopeNote
      provenance={[{ kind: 'fixture', source: 'lib/mock-data/exposure.ts', fields: [{ key: 'Policy', value: 'baseline_v1' }], note: 'propensities reproduce simulator/exposure_policy.py exactly' }]}
      context={
        <>
          <SegmentedControl label="View" options={VIEW_OPTIONS} value={params.view} onChange={(view) => setParams({ view, worker: null })} />
          <SegmentedControl label="Model" options={modelOptions} value={params.model} onChange={(model: RankingModelId) => setParams({ model, worker: null })} />
          {isTask ? (
            <EntityPicker
              label="Task"
              groups={[{ id: 'fixture', label: 'Fixture tasks · B0/B1', source: 'fixture', status: 'ready', options: tasks.map((t) => fixtureTaskOption(t, zones, categories)) }]}
              value={task?.taskId ?? null}
              onChange={(id) => setTask(id, false)}
              valueFallback={params.task ? <span className="num">{params.task} (not in fixture)</span> : undefined}
            />
          ) : null}
          {policy ? (
            <ContextGroup>
              <ContextFact label="Logging policy" value={policy.policyId} />
              <ContextFact label={<Term term="ε" />} value={policy.epsilon.toFixed(2)} />
              <ContextFact label={<Term term="top-N" />} value={policy.topN} />
            </ContextGroup>
          ) : null}
        </>
      }
    >
      <Workbench
        instrument={
          isTask ? (
            <Panel emphasis="primary" title={task ? `${modelLabel} ranking vs logged exposure · ${task.taskId}` : 'Model ranking vs logged exposure'}>
              {mismatch ? (
                <CarriedMismatch carried={mismatch.carried} stageLabel="Exposure" nearest={mismatch.nearest} onUseNearest={() => mismatch.nearest && setTask(mismatch.nearest.taskId, false)} />
              ) : et && policy ? (
                <ExposureLadder candidates={et.candidates} topN={policy.topN} modelLabel={modelLabel} policyId={policy.policyId} selectedWorkerId={params.worker} onSelect={(worker) => setParams({ worker }, { replace: true })} />
              ) : null}
            </Panel>
          ) : (
            <Panel emphasis="primary" title={`Shown × exposed, pooled across ${pooled.data?.taskCount ?? tasks.length} fixture tasks`}>
              {pooled.data && policy ? (
                <>
                  <PartitionMatrix counts={pooled.data.counts} topN={policy.topN} scopeLabel={`Pooled (${pooled.data.taskCount} tasks)`} />
                  <div className={styles.readouts}>
                    <ReadoutRow label="Pooled rates">
                      <Readout label="Exposure rate" value={pct(pooled.data.rates.exposureRate)} detail="exposed / candidates" />
                      <Readout label="Model-shown exposure rate" value={pct(pooled.data.rates.modelShownExposureRate)} detail="shown ∩ exposed / shown" />
                      <Readout label="Mean rank displacement" value={fixed(pooled.data.rates.meanRankDisplacement, 2)} detail="|model rank − exposure rank|, exposed only" tone="bias" />
                    </ReadoutRow>
                  </div>
                </>
              ) : null}
            </Panel>
          )
        }
        inspector={
          isTask ? (
            <Inspector
              label="Candidate inspector"
              open={selected !== null}
              onClose={() => setParams({ worker: null }, { replace: true })}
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
                    <Readout label="Model rank" value={pad(selected.modelRank)} detail={selected.modelShown ? `inside top ${policy?.topN}` : `outside top ${policy?.topN}`} />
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
          ) : undefined
        }
      >
        {isTask && et && diag && policy ? (
          <>
            <Span cols={6}>
              <Panel title="Shown × exposed partition">
                <PartitionMatrix counts={diag.counts} topN={policy.topN} scopeLabel={`Task ${et.taskId}`} />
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
                <ChartTableToggle label="Propensities" chartLabel="Points" chart={<PropensityDots points={taskPoints} highlightId={params.worker} populationLabel={`Task ${et.taskId}`} />} table={propTable(et.candidates)} />
              </Panel>
            </Span>
          </>
        ) : null}
        {!isTask ? (
          <>
            <Span cols={12}>
              <Panel title="Logged propensities, pooled">
                <PropensityDots points={pooledPoints} populationLabel={`Pooled across ${tasks.length} tasks`} />
              </Panel>
            </Span>
            <Span cols={12}>
              <Panel title="Per-task partition">
                <DataTable idBase="exposure-per-task" caption={`Exposure partition per fixture task under ${modelLabel}.`} columns={perTaskColumns} rows={perTaskRows} getRowId={(r) => r.taskId} />
              </Panel>
            </Span>
          </>
        ) : null}
        <Span cols={12}>
          <Disclosure summary="Method & limitations">
            <ul>
              <li>The exposure policy (baseline_v1, an ε-mixture over a deterministic heuristic ranking) runs once per task, independent of which model is compared. Switching models changes what counts as model-shown, never what was exposed.</li>
              <li>Propensities are the logged π(w, r | q) reproduced from simulator/exposure_policy.py’s formula; this screen never re-derives them. A candidate that was not exposed has no propensity — shown as “—”, never 0.</li>
              <li>Rank displacement is |model rank − exposure rank| over exposed candidates only (evaluation/exposure_metrics.py).</li>
              <li>Six authored fixture tasks — a demonstration of the diagnostics, not a population-scale exposure study. The project’s model-free characterization of this policy is the M24 exposure-bias milestone, summarized in the Brief’s research record.</li>
            </ul>
          </Disclosure>
        </Span>
      </Workbench>
    </StageFrame>
  )
}
