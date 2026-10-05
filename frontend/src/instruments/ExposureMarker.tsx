import type { ExposureState } from '../lib/types'
import { EXPOSURE_STATES } from './helpers'
import styles from './ExposureMarker.module.css'


/**
 * The four-way partition (evaluation/exposure_metrics.py) as a shape —
 * never color alone: filled disc (aligned), hollow ring (model wanted it,
 * not exposed), ring + dot (exposed outside model intent), faint dot
 * (neither). Aligned uses signal (the model's intent realized); both
 * divergence states use bias; neither is structural. Never green/red.
 */
export function ExposureMarker({ state, size = 12 }: { state: ExposureState; size?: number }) {
  return (
    <svg className={styles.marker} data-state={state} viewBox="0 0 12 12" width={size} height={size} aria-hidden="true">
      {state === 'model_shown_and_exposed' ? <circle cx="6" cy="6" r="3.6" /> : null}
      {state === 'model_shown_not_exposed' ? <circle cx="6" cy="6" r="3.2" fill="none" strokeWidth="1.4" /> : null}
      {state === 'exposed_outside_model_shown' ? (
        <>
          <circle cx="6" cy="6" r="4.6" fill="none" strokeWidth="1.3" />
          <circle cx="6" cy="6" r="1.9" />
        </>
      ) : null}
      {state === 'neither' ? <circle cx="6" cy="6" r="1.6" /> : null}
    </svg>
  )
}

export function ExposureLegend({ labels }: { labels: Record<ExposureState, string> }) {
  return (
    <ul className={styles.legend} aria-label="Exposure state legend">
      {EXPOSURE_STATES.map((s) => (
        <li key={s} className={styles.legendItem}>
          <ExposureMarker state={s} />
          {labels[s]}
        </li>
      ))}
    </ul>
  )
}
