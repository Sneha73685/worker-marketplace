import type { ExposureCandidate, PropensityQuantiles } from '../../lib/types'

type PropensityAnchors = Pick<PropensityQuantiles, 'p01' | 'p50' | 'p99'>
import { EXPOSURE_STATE_LABEL, exposureState } from '../../lib/api'
import { MetricReadout } from '../../components/metric-readout/MetricReadout'
import { ExposureMarker, pad } from '../../components/instrument/ExposureLadder'
import { PropensityStrip } from '../../components/instrument/PropensityStrip'
import styles from './ExposureWorkerDetail.module.css'

interface ExposureWorkerDetailProps {
  candidate: ExposureCandidate | null
  taskPropensityQuantiles: PropensityAnchors | null
  exposedCountThisTask: number
}

/**
 * "What happened to this candidate" — the per-task analytical answer.
 * Rank displacement is |model rank − exposure rank|, undefined (never
 * fabricated) for a candidate the policy didn't expose. Propensity comes
 * straight from the logged exposure record; nothing here recomputes it.
 */
export function ExposureWorkerDetail({ candidate, taskPropensityQuantiles, exposedCountThisTask }: ExposureWorkerDetailProps) {
  if (!candidate) {
    return (
      <div className={styles.empty}>
        <p>Select a candidate from either column to inspect what actually happened to it.</p>
      </div>
    )
  }

  const state = exposureState(candidate)
  const displacement =
    candidate.exposed && candidate.exposureRank !== null ? Math.abs(candidate.modelRank - candidate.exposureRank) : null

  return (
    <div className={styles.detail}>
      <div className={styles.workerHead}>
        <span className={styles.workerLabel}>Selected candidate</span>
        <span className={`${styles.workerId} mono`}>{candidate.workerId}</span>
        <span className={styles.stateBadge} data-state={state}>
          <ExposureMarker state={state} />
          {EXPOSURE_STATE_LABEL[state]}
        </span>
      </div>

      <div className={styles.scoreRow}>
        <MetricReadout label="Model rank" value={pad(candidate.modelRank)} />
        <MetricReadout label="Model shown" value={candidate.modelShown ? 'Yes' : 'No'} />
        <MetricReadout label="Exposure rank" value={candidate.exposureRank !== null ? pad(candidate.exposureRank) : '—'} />
        <MetricReadout label="Exposed" value={candidate.exposed ? 'Yes' : 'No'} />
        <MetricReadout
          label="Rank displacement"
          value={displacement !== null ? String(displacement) : '—'}
          detail="|model rank − exposure rank|"
        />
      </div>

      <section className={styles.section} aria-labelledby="exposure-propensity-heading">
        <h3 className={styles.sectionLabel} id="exposure-propensity-heading">
          Propensity
        </h3>
        {candidate.exposed && candidate.propensity !== null && taskPropensityQuantiles ? (
          <PropensityStrip
            p01={taskPropensityQuantiles.p01}
            p50={taskPropensityQuantiles.p50}
            p99={taskPropensityQuantiles.p99}
            highlightedValue={candidate.propensity}
            highlightedLabel={candidate.workerId}
            populationLabel={`${exposedCountThisTask} exposed candidate${exposedCountThisTask === 1 ? '' : 's'}, this task`}
          />
        ) : (
          <p className={styles.noPropensity}>
            Not exposed — no logged propensity to show. Propensity is only defined for candidates the exposure policy
            actually exposed.
          </p>
        )}
      </section>
    </div>
  )
}
