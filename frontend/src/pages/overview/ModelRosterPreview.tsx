import type { ModelInfo } from '../../lib/types'
import { StatusMarker } from '../../components/instrument/StatusMarker'
import styles from './ModelRosterPreview.module.css'

interface ModelRosterPreviewProps {
  models: ModelInfo[]
}

/**
 * A roster of the model ladder — not a leaderboard, and not a grid of
 * cards. One hairline-bordered container, rows divided by hairlines only
 * (no per-row border/radius/background), matching the same instrument
 * pattern StatusList uses. There is no accuracy/quality metric here on
 * purpose: evaluation/ isn't wired to a real run yet, and Ranking Lab is
 * where per-task comparison will eventually live.
 */
export function ModelRosterPreview({ models }: ModelRosterPreviewProps) {
  return (
    <div>
      <ul className={styles.roster}>
        {models.map((model) => (
          <li className={styles.row} data-status={model.status} key={model.modelId}>
            <span className={`${styles.shortLabel} mono`}>{model.shortLabel}</span>
            <span className={styles.name}>
              <strong>{model.name}</strong>
              <span>{model.featureSummary}</span>
            </span>
            <span className={`${styles.featureCount} mono tabular-nums`}>
              {model.featureCount} {model.featureCount === 1 ? 'feature' : 'features'}
            </span>
            <StatusMarker status={model.status} notBuiltLabel="Not built" />
          </li>
        ))}
      </ul>
      <p className={styles.previewNote}>
        Preview only — per-task ranking comparison lives in Ranking Lab, not here.
      </p>
    </div>
  )
}
