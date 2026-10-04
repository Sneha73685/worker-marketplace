import styles from './EstimateScale.module.css'

interface ScaleMarker {
  label: string
  value: number | null
}

interface EstimateScaleProps {
  markers: ScaleMarker[]
  /** The estimand's natural range (e.g. [0,1] for a booking-rate-shaped
   * reward), shaded distinctly. A marker landing outside it is shown at
   * its true position, never clipped or rescaled to hide it — that
   * excursion is itself the finding (module docstring: an unstable,
   * low-propensity-dominated estimate can legitimately fall outside
   * [0,1] for a binary reward). */
  naturalRange: [number, number]
}

/**
 * Three estimators on one shared number line — comparison without
 * ranking. No baseline is assumed at 0 if the data doesn't live near it;
 * the domain is computed from the actual values plus the natural range,
 * never a fixed, potentially misleading [0,1] window.
 */
export function EstimateScale({ markers, naturalRange }: EstimateScaleProps) {
  const values = markers.map((m) => m.value).filter((v): v is number => v !== null && !Number.isNaN(v))
  if (values.length === 0) {
    return <p className={styles.empty}>No estimates available to compare.</p>
  }

  const [rangeLo, rangeHi] = naturalRange
  const dataMin = Math.min(rangeLo, ...values)
  const dataMax = Math.max(rangeHi, ...values)
  const span = dataMax - dataMin || 1
  const pad = span * 0.08
  const domainMin = dataMin - pad
  const domainMax = dataMax + pad
  const domainSpan = domainMax - domainMin

  const toPct = (v: number) => ((v - domainMin) / domainSpan) * 100

  return (
    <div className={styles.wrap}>
      <div className={styles.track}>
        <div
          className={styles.naturalBand}
          style={{ left: `${toPct(rangeLo)}%`, width: `${toPct(rangeHi) - toPct(rangeLo)}%` }}
          aria-hidden="true"
        />
        {markers.map((marker) =>
          marker.value !== null && !Number.isNaN(marker.value) ? (
            <div key={marker.label} className={styles.marker} style={{ left: `${toPct(marker.value)}%` }}>
              <span className={styles.dot} aria-hidden="true" />
              <span className={styles.markerLabel}>{marker.label}</span>
              <span className={`${styles.markerValue} mono tabular-nums`}>{marker.value.toFixed(3)}</span>
            </div>
          ) : null,
        )}
      </div>
      <div className={styles.axis} aria-hidden="true">
        <span className="mono">{domainMin.toFixed(2)}</span>
        <span className={styles.axisLabel}>
          shaded band = natural range [{rangeLo}, {rangeHi}]
        </span>
        <span className="mono">{domainMax.toFixed(2)}</span>
      </div>
    </div>
  )
}
