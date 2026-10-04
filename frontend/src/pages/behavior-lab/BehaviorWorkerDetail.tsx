import type { BehaviorCandidate } from '../../lib/types'
import { MetricReadout } from '../../components/metric-readout/MetricReadout'
import { BehaviorJourney } from '../../components/instrument/BehaviorJourney'
import { pad } from '../../components/instrument/ExposureLadder'
import styles from './BehaviorWorkerDetail.module.css'

interface BehaviorWorkerDetailProps {
  candidate: BehaviorCandidate | null
}

function finalStageLabel(candidate: BehaviorCandidate): string {
  const interaction = candidate.interaction
  if (!interaction) return 'No observed interaction'
  switch (interaction.funnelDepth) {
    case 4:
      return interaction.rating !== null ? `Completed, rated ${interaction.rating}` : 'Completed, no rating'
    case 3:
      return interaction.bookingOutcome === 'not_completed' ? 'Booked, not completed' : 'Booked'
    case 2:
      return 'Contacted'
    case 1:
      return 'Viewed'
    default:
      return 'Impression only'
  }
}

/**
 * Connects Phase 3 to Phase 4 with a compact micro-narrative — never the
 * full Exposure Observatory ladder repeated here. "Observed path," never
 * "predicted path": this is a realized trajectory, not an estimate.
 */
export function BehaviorWorkerDetail({ candidate }: BehaviorWorkerDetailProps) {
  if (!candidate) {
    return (
      <div className={styles.empty}>
        <p>Select a candidate from the exposed population to inspect its observed journey.</p>
      </div>
    )
  }

  return (
    <div className={styles.detail}>
      <div className={styles.workerHead}>
        <span className={styles.workerLabel}>Selected candidate</span>
        <span className={`${styles.workerId} mono`}>{candidate.workerId}</span>
      </div>

      <div className={styles.narrative}>
        <span className={styles.narrativeStep}>Model #{pad(candidate.modelRank)}</span>
        <span className={styles.arrow} aria-hidden="true">
          →
        </span>
        <span className={styles.narrativeStep}>Exposed #{pad(candidate.exposureRank)}</span>
        <span className={styles.arrow} aria-hidden="true">
          →
        </span>
        <span className={`${styles.narrativeStep} ${styles.narrativeFinal}`}>{finalStageLabel(candidate)}</span>
      </div>

      <div className={styles.scoreRow}>
        <MetricReadout label="Model rank" value={pad(candidate.modelRank)} />
        <MetricReadout label="Model shown" value={candidate.modelShown ? 'Yes' : 'No'} />
        <MetricReadout label="Exposure rank" value={pad(candidate.exposureRank)} />
        <MetricReadout label="Propensity" value={candidate.propensity.toFixed(3)} />
      </div>

      <section className={styles.section} aria-labelledby="observed-path-heading">
        <h3 className={styles.sectionLabel} id="observed-path-heading">
          Observed path
        </h3>
        <BehaviorJourney candidate={candidate} />
      </section>
    </div>
  )
}
