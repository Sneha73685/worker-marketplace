import type { Lifecycle } from '../lib/types'
import styles from './StatusMarker.module.css'

interface StatusMarkerProps {
  status: Lifecycle
  label?: string
}

const DEFAULT_LABEL: Record<Lifecycle, string> = {
  implemented: 'Implemented',
  superseded: 'Superseded stub',
  stub: 'Stub',
}

/**
 * The shared lifecycle glyph + label: a filled square for implemented, a
 * struck-through square for superseded, a dashed outline for stub. Status
 * is never color alone — shape and text carry it.
 */
export function StatusMarker({ status, label }: StatusMarkerProps) {
  return (
    <span className={styles.marker} data-state={status}>
      <svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true" className={styles.glyph}>
        {status === 'implemented' ? <rect x="0.5" y="0.5" width="9" height="9" /> : null}
        {status === 'superseded' ? (
          <>
            <rect x="1" y="1" width="8" height="8" fill="none" strokeWidth="1.2" />
            <line x1="1" y1="9" x2="9" y2="1" strokeWidth="1.2" />
          </>
        ) : null}
        {status === 'stub' ? <rect x="1" y="1" width="8" height="8" fill="none" strokeWidth="1.4" strokeDasharray="2 1.6" /> : null}
      </svg>
      {label ?? DEFAULT_LABEL[status]}
    </span>
  )
}
