import { Link } from 'react-router-dom'
import { StageFrame } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { LoadingState } from '../../ui/StateViews'
import { StatusMarker } from '../../ui/StatusMarker'
import { SeedTrace } from '../../instruments/SeedTrace'
import { useResource } from '../../lib/hooks/useResource'
import { useMediaQuery } from '../../lib/hooks/useMediaQuery'
import { EXPERIMENT_SCOPE_NOTES, loadExperimentLab } from '../../lib/api'
import { fixed, signed } from '../../lib/format'
import type { ExperimentRun } from '../../lib/types'
import { useStageParams, stringParam } from '../../state/useStageParams'
import styles from './Experiments.module.css'

const PARAMS = { run: stringParam }

/**
 * 08 Experiments — fixture, B0/B1. Repeated run_single invocations over
 * world seeds, seed first (reproducibility is the point). Executed records,
 * frozen specification, stubs and unavailable information are each marked
 * as what they are.
 */
export function ExperimentsStage() {
  const [params, setParams] = useStageParams(PARAMS)
  const stackTrace = useMediaQuery('(min-width: 1200px)')
  const res = useResource(() => loadExperimentLab(), [])
  if (!res.data) {
    return (
      <StageFrame stageId="experiments" scopeNote provenance={[{ kind: 'fixture', source: 'lib/mock-data/experimentLab.ts' }]}>
        <LoadingState label="Loading the experiment fixture…" />
      </StageFrame>
    )
  }
  const { configuration: cfg, runs, trainTaskCount, valTaskCount, testTaskCount } = res.data
  const selected = runs.find((r) => r.runId === params.run) ?? null
  const completed = runs.filter((r) => r.status === 'completed').length
  const seeds = [...cfg.seeds]

  const columns: Column<ExperimentRun>[] = [
    { key: 'seed', header: 'World seed', wrapHeader: true, entity: true, render: (r) => r.worldSeed, sortValue: (r) => r.worldSeed },
    { key: 'run', header: 'Run', mono: true, render: (r) => r.runId, sortValue: (r) => r.runId },
    { key: 'model', header: 'Model', mono: true, render: (r) => r.modelType.toUpperCase(), sortValue: (r) => r.modelType },
    { key: 'mseed', header: 'Model seed', wrapHeader: true, align: 'num', render: (r) => r.modelSeed },
    { key: 'status', header: 'Status', render: (r) => r.status },
    { key: 'pool', header: 'Mean pool / test task', wrapHeader: true, align: 'num', render: (r) => fixed(r.meanTestCandidatePoolSize, 2), sortValue: (r) => r.meanTestCandidatePoolSize },
    { key: 'score', header: 'Mean score (own scale)', wrapHeader: true, align: 'num', render: (r) => signed(r.meanTestScore), sortValue: (r) => r.meanTestScore },
  ]

  // One point per seed that actually has a matching run (never a placeholder).
  const bySeed = (model: 'b0' | 'b1' | null, pick: (r: ExperimentRun) => number) =>
    seeds.flatMap((seed) => {
      const run = runs.find((r) => r.worldSeed === seed && (model === null || r.modelType === model))
      return run ? [{ seed, value: pick(run) }] : []
    })

  return (
    <StageFrame
      stageId="experiments"
      scopeNote
      provenance={[{ kind: 'fixture', source: 'lib/mock-data/experimentLab.ts', fields: [{ key: 'Config', value: cfg.experimentConfigName }], note: 'one run_single-shaped experiment' }]}
      context={
        <ContextGroup>
          <ContextFact label="Experiment" value={cfg.experimentConfigName} />
          <ContextFact label="World seeds" value={`[${cfg.seeds.join(', ')}]`} />
          <ContextFact label="Model configs" value={cfg.modelConfigs.map((m) => m.modelConfigName).join(', ')} />
          <ContextFact label="Runs" value={`${completed} of ${runs.length} completed`} />
        </ContextGroup>
      }
    >
      <Workbench
        instrument={
          <Panel
            emphasis="primary"
            title="Run log"
            description={`One row per experiments.run_single(world_seed, model_config) call — ${cfg.seeds.length} seeds × ${cfg.modelConfigs.length} model configs.`}
          >
            <div className={styles.split}>
              <div className={styles.runs}>
              <DataTable
                idBase="runs"
                caption="Experiment runs, seed first. Status is each run record’s own status field."
                columns={columns}
                rows={runs}
                getRowId={(r) => r.runId}
                selectedId={params.run}
                onSelect={(run) => setParams({ run }, { replace: true })}
                initialSort={{ key: 'seed', direction: 'ascending' }}
                density="compact"
              />
              </div>
              <SeedTrace
                layout={stackTrace ? 'stack' : 'wrap'}
                seeds={seeds}
                selectedSeed={selected?.worldSeed ?? null}
                series={[
                  { key: 'pool', title: 'Mean candidate pool / test task', scaleNote: 'model-independent — one series', points: bySeed(null, (r) => r.meanTestCandidatePoolSize), digits: 2 },
                  { key: 'b0', title: 'B0 mean test score', scaleNote: 'own raw scale (−distance_ratio)', points: bySeed('b0', (r) => r.meanTestScore), digits: 3 },
                  { key: 'b1', title: 'B1 mean test score', scaleNote: 'own raw scale — not comparable with B0', points: bySeed('b1', (r) => r.meanTestScore), digits: 3 },
                ]}
              />
              <p className={styles.illustrative}>{EXPERIMENT_SCOPE_NOTES.illustrative}</p>
            </div>
          </Panel>
        }
        inspector={
          <Inspector
            label="Reproducibility sheet"
            open={selected !== null}
            onClose={() => setParams({ run: null }, { replace: true })}
            selectionKey={selected?.runId}
            title={selected?.runId}
            subtitle={selected ? `world seed ${selected.worldSeed} · ${selected.modelType.toUpperCase()}` : undefined}
            announcement={selected ? `Inspecting ${selected.runId}` : undefined}
            empty={<p>Select a run to see exactly what reproduces it.</p>}
          >
            {selected ? (
              <>
                <InspectorSection title="Identity (exact)">
                  <KeyValueList
                    items={[
                      { key: 'world_seed', value: String(selected.worldSeed), mono: true },
                      { key: 'world_id', value: selected.worldId, mono: true, hint: 'sha256(world_seed, world_config, taxonomy, zones)[:16]' },
                      { key: 'model_config', value: selected.modelConfigName, mono: true },
                      { key: 'model_type', value: selected.modelType, mono: true },
                      { key: 'feature_set', value: selected.featureSet, mono: true },
                      { key: 'model_seed', value: String(selected.modelSeed), mono: true, hint: 'no effect on B0/B1 output' },
                      { key: 'status', value: selected.status, mono: true },
                    ]}
                  />
                </InspectorSection>
                <InspectorSection title="Split (task counts exact; candidate counts illustrative)">
                  <KeyValueList
                    items={[
                      { key: 'Tasks train / val / test', value: `${trainTaskCount} / ${valTaskCount} / ${testTaskCount}`, mono: true, hint: `${cfg.splitStrategy} 60/20/20 split` },
                      { key: 'Candidates train / val / test', value: `${selected.trainCandidateCount} / ${selected.valCandidateCount} / ${selected.testCandidateCount}`, mono: true },
                    ]}
                  />
                </InspectorSection>
                <p className={styles.note}>Same (world_seed, world_config, model_config) always produces the same world: worlds are content-addressed and cached by world_id, never regenerated.</p>
              </>
            ) : null}
          </Inspector>
        }
      >
        <Span cols={7}>
          <Panel title="Frozen specification" description="simulator.config_loader.resolve_experiment_config output.">
            <div className={styles.manifest}>
              <KeyValueList
                label="Experiment"
                columns={2}
                items={[
                  { key: 'experiment_config', value: cfg.experimentConfigName, mono: true },
                  { key: 'split_strategy', value: cfg.splitStrategy, mono: true },
                  { key: 'seeds', value: `[${cfg.seeds.join(', ')}]`, mono: true },
                  { key: 'world_config', value: cfg.worldConfig.worldConfigName, mono: true },
                  { key: 'world_seed (config default)', value: String(cfg.worldConfig.worldSeed), mono: true, hint: 'the seeds list above is what varies' },
                  { key: 'n_workers / n_customers / n_tasks', value: `${cfg.worldConfig.nWorkers} / ${cfg.worldConfig.nCustomers} / ${cfg.worldConfig.nTasks}`, mono: true },
                  { key: 'window_days', value: String(cfg.worldConfig.windowDays), mono: true },
                  { key: 'detour_factor', value: cfg.worldConfig.detourFactor.toFixed(2), mono: true },
                  { key: 'exposure_top_n', value: String(cfg.worldConfig.exposureTopN), mono: true },
                  { key: 'baseline_policy_epsilon', value: cfg.worldConfig.baselinePolicyEpsilon.toFixed(2), mono: true },
                  { key: 'sensitivity_parameters', value: cfg.worldConfig.sensitivityParameters.map((p) => `${p.parameter}=${p.level}`).join(', '), mono: true, stack: true },
                ]}
              />
              <DataTable
                idBase="model-configs"
                caption="Model configs"
                columns={[
                  { key: 'name', header: 'model_config', entity: true, render: (m: (typeof cfg.modelConfigs)[number]) => m.modelConfigName },
                  { key: 'type', header: 'model_type', mono: true, render: (m: (typeof cfg.modelConfigs)[number]) => m.modelType },
                  { key: 'fs', header: 'feature_set', mono: true, render: (m: (typeof cfg.modelConfigs)[number]) => m.featureSet },
                  { key: 'seed', header: 'model_seed', align: 'num', render: (m: (typeof cfg.modelConfigs)[number]) => m.modelSeed },
                ]}
                rows={cfg.modelConfigs}
                getRowId={(m) => m.modelConfigName}
              />
              <p className={styles.note}>{EXPERIMENT_SCOPE_NOTES.modelSeed}</p>
            </div>
          </Panel>
        </Span>
        <Span cols={5}>
          <Panel title="What exists, and what this stage shows">
            <ul className={styles.lifecycle}>
              <li>
                <StatusMarker status="implemented" label="Implemented · shown" />
                <span>
                  <code>experiments/run_single.py</code> — the runs above follow its return shape.
                </span>
              </li>
              <li>
                <StatusMarker status="implemented" label="Implemented · not served" />
                <span>
                  <code>experiments/run_multi.py</code>. {EXPERIMENT_SCOPE_NOTES.executedRecord} <Link to="/brief">Open the research record</Link>.
                </span>
              </li>
              <li>
                <StatusMarker status="stub" label="Stub" />
                <span>{EXPERIMENT_SCOPE_NOTES.sweep}</span>
              </li>
              <li>
                <StatusMarker status="stub" label="Stub" />
                <span>{EXPERIMENT_SCOPE_NOTES.ablation}</span>
              </li>
            </ul>
          </Panel>
        </Span>
      </Workbench>
    </StageFrame>
  )
}
