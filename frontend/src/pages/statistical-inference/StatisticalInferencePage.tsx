import { useState } from 'react'
import { PageHeader } from '../../components/page-header/PageHeader'
import { Section } from '../../components/section/Section'
import { MetricReadout } from '../../components/metric-readout/MetricReadout'
import { BootstrapDistribution } from '../../components/instrument/BootstrapDistribution'
import { PolicyComparisonHeader } from './PolicyComparisonHeader'
import { EstimatorStrip } from './EstimatorStrip'
import { TaskComparisonTable } from './TaskComparisonTable'
import {
  getPolicyComparison,
  getIpsTaskRows,
  getDrTaskRows,
  getSnipsTaskRows,
  getPolicySupportContext,
  SIGNIFICANCE_LOGGING_POLICY_ID,
  SIGNIFICANCE_REWARD_KIND,
} from '../../lib/api'
import type { ComparisonEstimator, RankingModelId } from '../../lib/types'
import styles from './StatisticalInferencePage.module.css'

const ESTIMATOR_LABEL: Record<ComparisonEstimator, string> = { ips: 'IPS', snips: 'SNIPS', dr: 'DR' }

export function StatisticalInferencePage() {
  const [swapped, setSwapped] = useState(false)
  const [estimator, setEstimator] = useState<ComparisonEstimator>('ips')

  const comparisons = {
    ips: getPolicyComparison('ips', swapped),
    snips: getPolicyComparison('snips', swapped),
    dr: getPolicyComparison('dr', swapped),
  }
  const selected = comparisons[estimator]
  const sig = selected.significance

  const policyAModelId: RankingModelId = swapped ? 'b0' : 'b1'
  const policyBModelId: RankingModelId = swapped ? 'b1' : 'b0'
  const supportA = getPolicySupportContext(estimator, policyAModelId)
  const supportB = getPolicySupportContext(estimator, policyBModelId)

  const ipsDrTaskRows = estimator === 'dr' ? getDrTaskRows(swapped) : getIpsTaskRows(swapped)
  const snipsTaskRows = getSnipsTaskRows(swapped)
  const excludedCount =
    estimator === 'snips' ? snipsTaskRows.filter((r) => !r.included).length : ipsDrTaskRows.filter((r) => !r.included).length
  const taskCount = estimator === 'snips' ? snipsTaskRows.length : ipsDrTaskRows.length

  const rewardLabel = SIGNIFICANCE_REWARD_KIND.charAt(0).toUpperCase() + SIGNIFICANCE_REWARD_KIND.slice(1)

  return (
    <>
      <title>Statistical Inference — Worker Marketplace Research Console</title>

      <PageHeader
        title="Statistical Inference"
        questionLabel="Question this screen answers"
        question="When two ranking policies appear to differ in estimated value, how much evidence do we actually have that the difference is stable?"
      >
        <p className={styles.dataNote}>
          Synthetic, fixture-scale data — six logged tasks. This screen demonstrates the paired-bootstrap methodology and its limits, not
          production-scale marketplace evidence.
        </p>
      </PageHeader>

      <Section
        id="comparison"
        index="01"
        title="Policy comparison"
        description="Two target policies evaluated from the SAME logged data. The logging policy did not change — it generated the observations both target policies are scored against."
      >
        <PolicyComparisonHeader
          policyAName={selected.policyAName}
          policyBName={selected.policyBName}
          loggingPolicyId={SIGNIFICANCE_LOGGING_POLICY_ID}
          rewardLabel={rewardLabel}
          onSwap={() => setSwapped((s) => !s)}
        />
      </Section>

      <Section
        id="estimator"
        index="02"
        title="Estimator"
        description="IPS, SNIPS and DR answer the same comparison three different ways — each has its own uncertainty, never a shared one."
      >
        <EstimatorStrip selected={estimator} onSelect={setEstimator} comparisons={comparisons} />
      </Section>

      <Section
        id="bootstrap"
        index="03"
        title="Bootstrap distribution"
        description="A large point estimate is not automatically large evidence, and a small one is not automatically noise — the distribution below is what actually backs the number above."
      >
        <div className={styles.bootstrapBlock}>
          <BootstrapDistribution
            replicates={selected.replicates}
            estimate={sig.estimate}
            ciLow={sig.confidenceIntervalLow}
            ciHigh={sig.confidenceIntervalHigh}
            confidenceLevel={sig.confidenceLevel}
            nBootstrap={sig.nBootstrap}
            nanReplicateCount={sig.nanReplicateCount}
            metricLabel={ESTIMATOR_LABEL[estimator]}
            policyALabel={selected.policyAName}
            policyBLabel={selected.policyBName}
          />

          <div className={styles.diagnosticsRow}>
            <MetricReadout label="Bootstrap resamples" value={sig.nBootstrap.toLocaleString()} />
            <MetricReadout label="Seed" value={sig.seed} />
            <MetricReadout label="Valid replicates" value={(sig.nBootstrap - sig.nanReplicateCount).toLocaleString()} />
            <MetricReadout label="NaN replicates" value={sig.nanReplicateCount.toLocaleString()} />
            <MetricReadout label="CI" value={`${Math.round(sig.confidenceLevel * 100)}%`} detail="percentile bootstrap" />
            <MetricReadout label="Tasks compared" value={sig.nTasks} detail="aligned, paired population" />
            <MetricReadout label="Excluded from pairing" value={sig.excludedTaskCount} />
          </div>
        </div>
      </Section>

      <Section
        id="evidence"
        index="04"
        title="Available evidence"
        description="The uncertainty above depends entirely on how much logged evidence each policy actually has — shown here per policy, before pairing."
      >
        <div className={styles.evidenceGrid}>
          {[
            { label: 'Policy A', support: supportA },
            { label: 'Policy B', support: supportB },
          ].map(({ label, support }) => (
            <div key={label} className={styles.evidenceColumn}>
              <span className={styles.evidenceLabel}>
                {label} — <span className="mono">{support.modelName}</span>
              </span>
              <div className={styles.evidenceMetrics}>
                <MetricReadout label="Tasks evaluated" value={support.evaluatedCount} />
                <MetricReadout label="Target supported" value={support.supportedCount} />
                <MetricReadout
                  label="Effective sample size"
                  value={Number.isFinite(support.effectiveSampleSize) ? support.effectiveSampleSize.toFixed(2) : '—'}
                  detail="under inverse-propensity weighting"
                />
                <MetricReadout
                  label="Lowest supported propensity"
                  value={support.lowestSupportedPropensity !== null ? support.lowestSupportedPropensity.toFixed(3) : '—'}
                />
              </div>
            </div>
          ))}
        </div>
      </Section>

      <Section
        id="task-detail"
        index="05"
        title="Task-level comparison"
        description={
          excludedCount > 0
            ? `${excludedCount} of ${taskCount} tasks excluded from the paired comparison (undefined contribution on at least one side) — never shown as a zero difference.`
            : 'Every aligned task contributed a paired observation for this estimator.'
        }
      >
        {estimator === 'snips' ? (
          <TaskComparisonTable estimator="snips" rows={snipsTaskRows} policyALabel={selected.policyAName} policyBLabel={selected.policyBName} />
        ) : (
          <TaskComparisonTable estimator={estimator} rows={ipsDrTaskRows} policyALabel={selected.policyAName} policyBLabel={selected.policyBName} />
        )}
      </Section>

      <Section id="notes" index="06" title="Notes &amp; limitations">
        <ul className={styles.notes}>
          <li>No p-value, significance star, or "statistically significant" claim is made anywhere on this screen — the backend computes none.</li>
          <li>No hypothesis test is performed. "CI spans zero" is a description of the interval, not a formal test result.</li>
          <li>DR is available for booking reward only (models/reward_booking.py is fit for booking only) — this screen covers booking only this milestone; IPS/SNIPS could extend to completion/rating in a future milestone without a rebuild.</li>
          <li>The bootstrap treats the TASK as the unit of resampling, never a candidate row — a task with many exposed candidates is still exactly one paired observation.</li>
          <li>Across-task independence is assumed by the bootstrap (as by any i.i.d. resampling method) and is not separately verified here.</li>
          <li>These are six synthetic fixture tasks — a demonstration of the methodology, not production-scale statistical evidence.</li>
        </ul>
      </Section>
    </>
  )
}
