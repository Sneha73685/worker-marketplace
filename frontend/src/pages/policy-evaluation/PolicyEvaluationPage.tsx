import { useState } from 'react'
import { PageHeader } from '../../components/page-header/PageHeader'
import { Section } from '../../components/section/Section'
import { ReadoutStrip } from '../../components/instrument/ReadoutStrip'
import type { ReadoutField } from '../../components/instrument/ReadoutStrip'
import { SegmentedControl } from '../../components/instrument/SegmentedControl'
import { SupportStrip } from '../../components/instrument/SupportStrip'
import { PropensityStrip } from '../../components/instrument/PropensityStrip'
import { EstimatorReadout } from '../../components/instrument/EstimatorReadout'
import { EstimateScale } from '../../components/instrument/EstimateScale'
import { TargetPolicyLane } from './TargetPolicyLane'
import { TaskSupportMatrix } from './TaskSupportMatrix'
import { getPolicyEvaluationResult, getPooledBehaviorMetrics, getRankingModelOptions, REWARD_KIND_LABEL } from '../../lib/api'
import type { RankingModelId, RewardKind } from '../../lib/types'
import styles from './PolicyEvaluationPage.module.css'

const REWARD_OPTIONS: { value: RewardKind; label: string }[] = [
  { value: 'booking', label: 'Booking' },
  { value: 'completion', label: 'Completion' },
  { value: 'rating', label: 'Rating' },
]

function quantiles(values: number[]): { p01: number; p50: number; p99: number } {
  if (values.length === 0) return { p01: NaN, p50: NaN, p99: NaN }
  const sorted = [...values].sort((a, b) => a - b)
  return {
    p01: sorted[0],
    p50: sorted[Math.floor((sorted.length - 1) / 2)],
    p99: sorted[sorted.length - 1],
  }
}

export function PolicyEvaluationPage() {
  const modelOptions = getRankingModelOptions()
  const [selectedModelId, setSelectedModelId] = useState<RankingModelId>('b1')
  const [rewardKind, setRewardKind] = useState<RewardKind>('booking')

  const result = getPolicyEvaluationResult(selectedModelId, rewardKind)
  const behavior = getPooledBehaviorMetrics(selectedModelId)

  const supportedPropensities = result.ips.taskEstimates
    .filter((t) => t.supported && t.propensity !== null)
    .map((t) => t.propensity as number)
  const propensityQuantiles = quantiles(supportedPropensities)

  const observedComparison =
    rewardKind === 'booking'
      ? { label: 'Observed booking rate', value: behavior.rates.bookingRateOverExposed }
      : rewardKind === 'completion'
        ? { label: 'Observed completion rate', value: behavior.rates.completionRateOverExposed }
        : { label: 'Observed mean rating', value: behavior.rates.meanRating }

  const configFields: ReadoutField[] = [
    { label: 'Target policy', value: result.targetPolicyName },
    { label: 'Logging policy', value: result.loggingPolicyIds.join(', ') },
    { label: 'Reward', value: REWARD_KIND_LABEL[rewardKind] },
    { label: 'Tasks', value: String(result.taskCount) },
  ]

  return (
    <>
      <title>Policy Evaluation — Worker Marketplace Research Console</title>

      <PageHeader
        title="Policy Evaluation"
        questionLabel="Question this screen answers"
        question="Given the behavior actually logged under the exposure policy, what can we estimate about the value of a different target ranking policy?"
      />

      <Section
        id="policy"
        index="01"
        title="Target &amp; logging policy"
        description="These are not interchangeable. The target policy is the one we want to know the value of; the logging policy is the one that actually generated the data below."
      >
        <div className={styles.configuration}>
          <div className={styles.controls}>
            <SegmentedControl ariaLabel="Target model" options={modelOptions} value={selectedModelId} onChange={setSelectedModelId} />
            <SegmentedControl ariaLabel="Reward" options={REWARD_OPTIONS} value={rewardKind} onChange={setRewardKind} />
          </div>
          <ReadoutStrip fields={configFields} aria-label="Policy evaluation configuration" />
          <TargetPolicyLane
            targetPolicyName={result.targetPolicyName}
            loggingPolicyId={result.loggingPolicyIds.join(', ')}
            rewardLabel={REWARD_KIND_LABEL[rewardKind]}
            supportedCount={result.ips.supportedCount}
            evaluatedCount={result.ips.evaluatedCount}
          />
        </div>
      </Section>

      <Section
        id="support"
        index="02"
        title="Observation support"
        description="How much evidence do we actually have for the target policy? This belongs before any estimate, not after."
      >
        <div className={styles.supportBlock}>
          <SupportStrip
            evaluatedCount={result.ips.evaluatedCount}
            supportedCount={result.ips.supportedCount}
            unsupportedCount={result.ips.unsupportedCount}
            rewardUndefinedCount={result.ips.rewardUndefinedCount}
            effectiveSampleSize={result.ips.effectiveSampleSize}
            maximumWeight={result.ips.maximumWeight}
          />
          <PropensityStrip
            p01={propensityQuantiles.p01}
            p50={propensityQuantiles.p50}
            p99={propensityQuantiles.p99}
            populationLabel={`${supportedPropensities.length} supported target action${supportedPropensities.length === 1 ? '' : 's'} — the only observations any estimator below can use`}
          />
        </div>
      </Section>

      <Section
        id="estimators"
        index="03"
        title="Estimators"
        description="IPS, SNIPS and DR answer the identical question three different ways — not interchangeable, and not a ranking of which is 'best.'"
      >
        <div className={styles.estimatorPanel}>
          <EstimatorReadout
            name="IPS"
            estimandLabel={`${REWARD_KIND_LABEL[rewardKind]} value`}
            description="Reweights supported logged outcomes by inverse exposure propensity."
            fraction={{ numerator: 'Σ I·r/π', denominator: 'N' }}
            estimate={result.ips.estimate}
            normalizationLabel="population-normalized"
            supportFraction={`${result.ips.supportedCount} / ${result.ips.evaluatedCount} tasks`}
          />
          <EstimatorReadout
            name="SNIPS"
            estimandLabel={`${REWARD_KIND_LABEL[rewardKind]} value`}
            description="Normalizes inverse-propensity weights across supported observations."
            fraction={{ numerator: 'Σ I·r/π', denominator: 'Σ I/π' }}
            estimate={result.snips.estimate}
            normalizationLabel="self-normalized"
            supportFraction={`${result.snips.supportedCount} / ${result.snips.evaluatedCount} tasks`}
          />
          <EstimatorReadout
            name="DR"
            estimandLabel="Booking value"
            description="Combines a reward model with inverse-propensity correction."
            formula="r̂ + I/π (r − r̂)"
            estimate={result.dr?.estimate ?? null}
            normalizationLabel="doubly robust"
            supportFraction={result.dr ? `${result.dr.supportedCount} / ${result.dr.evaluatedCount} tasks` : ''}
            note={
              result.dr
                ? `Reward model: booking propensity model (point-in-time features, task-posted cutoff). Mean predicted reward across evaluated tasks: ${result.dr.rewardModelPredictionMean.toFixed(3)}.`
                : undefined
            }
            unavailableReason={
              result.dr
                ? undefined
                : `The fitted reward model (models/reward_booking.py) is trained for booking only — DR is not available for ${REWARD_KIND_LABEL[rewardKind].toLowerCase()}.`
            }
            isLast
          />
        </div>

        <div className={styles.scaleBlock}>
          <h3 className={styles.scaleHeading}>Estimates on a shared scale</h3>
          <EstimateScale
            markers={[
              { label: 'IPS', value: result.ips.estimate },
              { label: 'SNIPS', value: result.snips.estimate },
              { label: 'DR', value: result.dr?.estimate ?? null },
            ]}
            naturalRange={rewardKind === 'rating' ? [1, 5] : [0, 1]}
          />
        </div>
      </Section>

      <Section
        id="observed-vs-estimated"
        index="04"
        title="Observed vs. estimated"
        description="Different questions. Observed is realized logged behavior under baseline_v1; IPS/SNIPS/DR estimate what the target policy's value would be — never the same number by construction, and not causally identical."
      >
        <div className={styles.comparisonRow}>
          <div className={styles.comparisonItem}>
            <span className={styles.comparisonLabel}>{observedComparison.label}</span>
            <span className={`${styles.comparisonValue} mono tabular-nums`}>
              {Number.isNaN(observedComparison.value) ? '—' : observedComparison.value.toFixed(3)}
            </span>
            <span className={styles.comparisonNote}>realized logged behavior, pooled across exposed candidates</span>
          </div>
          <div className={styles.comparisonItem}>
            <span className={styles.comparisonLabel}>IPS / SNIPS / DR</span>
            <span className={`${styles.comparisonValue} mono tabular-nums`}>
              {result.ips.estimate.toFixed(3)} / {result.snips.estimate.toFixed(3)} / {result.dr ? result.dr.estimate.toFixed(3) : '—'}
            </span>
            <span className={styles.comparisonNote}>estimated target-policy value, not an observed rate</span>
          </div>
        </div>
      </Section>

      <Section
        id="task-detail"
        index="05"
        title="Task-level support detail"
        description="Which tasks actually provide the evidence above."
      >
        <TaskSupportMatrix taskEstimates={result.ips.taskEstimates} />
      </Section>

      <Section id="notes" index="06" title="Notes &amp; limitations">
        <ul className={styles.notes}>
          <li>No confidence interval, bootstrap, or significance claim is made here — point estimates only. That belongs to Statistical Inference.</li>
          <li>No oracle (true suitability) value is available or compared here — this evaluation input carries no hidden-state access.</li>
          <li>DR's reward model is fit on exposure-selected observational data; its unsupported-task fallback has no propensity-based safety net.</li>
          <li>These are mock/demo fixture tasks — six tasks, not a statistically meaningful population on their own.</li>
        </ul>
      </Section>
    </>
  )
}
