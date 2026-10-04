import { useState } from 'react'
import { PageHeader } from '../../components/page-header/PageHeader'
import { Section } from '../../components/section/Section'
import { ReadoutStrip } from '../../components/instrument/ReadoutStrip'
import type { ReadoutField } from '../../components/instrument/ReadoutStrip'
import { MetricReadout } from '../../components/metric-readout/MetricReadout'
import { ExperimentManifest } from './ExperimentManifest'
import { RunTicker } from './RunTicker'
import { ExperimentTrace } from './ExperimentTrace'
import {
  getExperimentConfiguration,
  getExperimentRuns,
  getRun,
  getCandidatePoolAggregate,
  getMeanTestScoreAggregate,
  getRunsBySeed,
} from '../../lib/api'
import styles from './ExperimentLabPage.module.css'

export function ExperimentLabPage() {
  const configuration = getExperimentConfiguration()
  const runs = getExperimentRuns()
  const runsBySeed = getRunsBySeed()
  const poolAggregate = getCandidatePoolAggregate()
  const b0Aggregate = getMeanTestScoreAggregate('b0')
  const b1Aggregate = getMeanTestScoreAggregate('b1')

  const [selectedRunId, setSelectedRunId] = useState(runs[0].runId)
  const selectedRun = getRun(selectedRunId) ?? runs[0]

  const headerFields: ReadoutField[] = [
    { label: 'Experiment', value: configuration.experimentConfigName },
    { label: 'Runs', value: String(runs.length) },
    { label: 'World seeds', value: `[${configuration.seeds.join(', ')}]` },
    { label: 'Model configs', value: configuration.modelConfigs.map((m) => m.modelConfigName).join(', ') },
    { label: 'Status', value: 'completed' },
  ]

  return (
    <>
      <title>Experiment Lab — Worker Marketplace Research Console</title>

      <PageHeader
        title="Experiment Lab"
        questionLabel="Question this screen answers"
        question="Systematically vary world, model, and experiment conditions; compare repeated runs without losing reproducibility."
      >
        <ReadoutStrip fields={headerFields} aria-label="Experiment metadata" />
      </PageHeader>

      <Section
        id="manifest"
        index="01"
        title="Experiment manifest"
        description="A frozen specification, not a form — every field mirrors a real simulator.config_loader requirement. Sweep and ablation are shown explicitly as not built, never fabricated."
      >
        <ExperimentManifest configuration={configuration} runCount={runs.length} />
      </Section>

      <Section
        id="ticker"
        index="02"
        title="Run ticker"
        description="One row per real experiments.run_single(world_seed=..., model_config=...) invocation. World seed is the reproducibility key — select a run to inspect it below."
      >
        <RunTicker runs={runs} selectedRunId={selectedRunId} onSelectRun={setSelectedRunId} />
      </Section>

      <Section
        id="aggregate"
        index="03"
        title="Aggregate result"
        description="Exactly what run_single's own output supports — candidate-pool size (comparable across model types) and mean test score (model-scoped). No policy value, no confidence interval: that machinery isn't wired to arbitrary experiment runs yet."
      >
        <div className={styles.aggregateGrid}>
          <MetricReadout
            label="Candidate pool size — mean"
            value={poolAggregate.mean.toFixed(2)}
            detail={`min ${poolAggregate.min.toFixed(2)} · max ${poolAggregate.max.toFixed(2)} · n=${poolAggregate.n} runs`}
          />
          <MetricReadout
            label="B0 mean test score"
            value={b0Aggregate.mean.toFixed(3)}
            detail={`min ${b0Aggregate.min.toFixed(3)} · max ${b0Aggregate.max.toFixed(3)} · n=${b0Aggregate.n} runs`}
          />
          <MetricReadout
            label="B1 mean test score"
            value={`${b1Aggregate.mean >= 0 ? '+' : ''}${b1Aggregate.mean.toFixed(3)}`}
            detail={`min ${b1Aggregate.min.toFixed(3)} · max ${b1Aggregate.max.toFixed(3)} · n=${b1Aggregate.n} runs`}
          />
        </div>
        <p className={styles.note}>
          No standard deviation or confidence interval is shown — that would be bootstrap uncertainty quantification, which
          Statistical Inference already owns for the console's one canonical policy-evaluation demonstration. Extending it to every
          experiment run is future work, not something this screen fabricates.
        </p>
      </Section>

      <Section
        id="trace"
        index="04"
        title="Result trace"
        description="World seed → observed metric, the one comparison the real backend shape actually supports."
      >
        <ExperimentTrace runsBySeed={runsBySeed} />
      </Section>

      <Section id="detail" index="05" title="Run detail &amp; reproducibility">
        <div className={styles.provenance}>
          <MetricReadout label="Run" value={selectedRun.runId} />
          <MetricReadout label="World seed" value={selectedRun.worldSeed} />
          <MetricReadout label="World id" value={selectedRun.worldId} detail="sha256(world_seed, world_config, taxonomy, zones)[:16]" />
          <MetricReadout label="Model config" value={selectedRun.modelConfigName} />
          <MetricReadout label="Model type" value={selectedRun.modelType.toUpperCase()} />
          <MetricReadout label="Feature set" value={selectedRun.featureSet} />
          <MetricReadout label="Model seed" value={selectedRun.modelSeed} detail="no effect on b0/b1 output this milestone" />
          <MetricReadout
            label="Split candidates (train/val/test)"
            value={`${selectedRun.trainCandidateCount} / ${selectedRun.valCandidateCount} / ${selectedRun.testCandidateCount}`}
          />
        </div>
        <p className={styles.provenanceNote}>
          Same (world_seed, world_config, model_config) always produces the same world — worlds are content-addressed and cached by
          world_id, never regenerated. This is a research console over synthetic, fixture-scale data: six-task and thirty-task worlds
          used across this console are separate demonstration fixtures, not a claim of production-scale experimentation.
        </p>
      </Section>
    </>
  )
}
