import type { PipelineStageStatus } from '../../lib/types'
import styles from './StatusMarker.module.css'

interface StatusMarkerProps {
  status: PipelineStageStatus
  implementedLabel?: string
  notBuiltLabel?: string
}

/**
 * The one shared status glyph+label pair used everywhere this app states
 * whether something is implemented — StatusList, ModelRosterPreview,
 * StructuralFlow. Status is never color alone: a filled square plus text
 * for "implemented," a hollow square plus different text for "not built,"
 * so the distinction survives without color vision or a grayscale screen.
 */
export function StatusMarker({
  status,
  implementedLabel = 'Implemented',
  notBuiltLabel = 'Not built',
}: StatusMarkerProps) {
  const implemented = status === 'implemented'
  return (
    <span className={styles.marker} data-state={status}>
      <svg viewBox="0 0 10 10" width="8" height="8" aria-hidden="true" className={styles.glyph}>
        {implemented ? (
          <rect x="0.5" y="0.5" width="9" height="9" />
        ) : (
          <rect x="1" y="1" width="8" height="8" fill="none" strokeWidth="1.4" strokeDasharray="2 1.6" />
        )}
      </svg>
      {implemented ? implementedLabel : notBuiltLabel}
    </span>
  )
}
