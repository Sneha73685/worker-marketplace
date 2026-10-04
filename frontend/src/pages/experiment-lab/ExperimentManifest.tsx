import { StatusMarker } from '../../components/instrument/StatusMarker'
import type { ExperimentConfiguration } from '../../lib/types'
import styles from './ExperimentManifest.module.css'

interface ExperimentManifestProps {
  configuration: ExperimentConfiguration
  runCount: number
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className={styles.row}>
      <span className={styles.label}>{label}</span>
      <span className={`${styles.value} mono`}>{value}</span>
    </div>
  )
}

/**
 * A frozen, reproducible experiment specification — never a form. Every
 * field is either a real `simulator.config_loader.resolve_experiment_config`
 * output field or a real `validate_world_config`/`validate_model_config`
 * requirement (see lib/mock-data/experimentLab.ts). SWEEP and ABLATION are
 * shown as explicit "not built" sections, matching the same
 * implemented/not-built honesty `StatusMarker` already uses across the
 * console (Overview's model roster) — never a fabricated result.
 */
export function ExperimentManifest({ configuration, runCount }: ExperimentManifestProps) {
  const { worldConfig, modelConfigs } = configuration

  return (
    <div className={styles.manifest}>
      <section className={styles.section}>
        <h3 className={styles.sectionLabel}>Experiment</h3>
        <Row label="experiment_config" value={configuration.experimentConfigName} />
        <Row label="split_strategy" value={configuration.splitStrategy} />
        <Row label="seeds" value={`[${configuration.seeds.join(', ')}]`} />
        <Row label="runs" value={`${runCount} (${configuration.seeds.length} seeds × ${modelConfigs.length} model configs)`} />
      </section>

      <section className={styles.section}>
        <h3 className={styles.sectionLabel}>World</h3>
        <Row label="world_config" value={worldConfig.worldConfigName} />
        <Row label="world_seed (config default)" value={String(worldConfig.worldSeed)} />
        <Row label="n_workers" value={String(worldConfig.nWorkers)} />
        <Row label="n_customers" value={String(worldConfig.nCustomers)} />
        <Row label="n_tasks" value={String(worldConfig.nTasks)} />
        <Row label="window_days" value={String(worldConfig.windowDays)} />
        <Row label="detour_factor" value={worldConfig.detourFactor.toFixed(2)} />
        <Row label="exposure_top_n" value={String(worldConfig.exposureTopN)} />
        <Row label="baseline_policy_epsilon" value={worldConfig.baselinePolicyEpsilon.toFixed(2)} />
        <div className={styles.subRow}>
          <span className={styles.label}>sensitivity_parameters</span>
          <div className={styles.sensitivityGrid}>
            {worldConfig.sensitivityParameters.map((p) => (
              <span key={p.parameter} className={`${styles.sensitivityItem} mono`}>
                {p.parameter}={p.level}
              </span>
            ))}
          </div>
        </div>
      </section>

      <section className={styles.section}>
        <h3 className={styles.sectionLabel}>Model configs</h3>
        {modelConfigs.map((m) => (
          <div key={m.modelConfigName} className={styles.modelBlock}>
            <Row label="model_config" value={m.modelConfigName} />
            <Row label="model_type" value={m.modelType} />
            <Row label="feature_set" value={m.featureSet} />
            <Row label="model_seed" value={String(m.modelSeed)} />
          </div>
        ))}
        <p className={styles.note}>
          model_seed has no effect on b0/b1 output this milestone — both `fit()` implementations are documented no-ops (zero learned
          parameters, weights fixed by config). It will matter once a genuinely stochastic model (M3) is implemented.
        </p>
      </section>

      <section className={styles.section}>
        <div className={styles.sectionHeading}>
          <h3 className={styles.sectionLabel}>Sweep</h3>
          <StatusMarker status="not_built" implementedLabel="Implemented" notBuiltLabel="Not built" />
        </div>
        <p className={styles.note}>
          experiments/run_sweep.py is an unimplemented stub (M9). The planned OFAT sweep would vary one sensitivity parameter above at a
          time — worker_density, interaction_sparsity, position_bias_strength, cold_start_proportion, profile_noise,
          task_description_ambiguity, customer_behavior_heterogeneity — holding the other six at baseline. No sweep has been executed;
          none is shown here.
        </p>
      </section>

      <section className={styles.section}>
        <div className={styles.sectionHeading}>
          <h3 className={styles.sectionLabel}>Ablation</h3>
          <StatusMarker status="not_built" implementedLabel="Implemented" notBuiltLabel="Not built" />
        </div>
        <p className={styles.note}>
          experiments/run_ablation.py is an unimplemented stub (M9). The two planned ablations (M3-no-text, M3-no-price) additionally
          depend on M3 (LightGBM), which is itself not built. No ablation has been executed; none is shown here.
        </p>
      </section>
    </div>
  )
}
