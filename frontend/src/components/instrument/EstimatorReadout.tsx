import type { ReactNode } from 'react'
import styles from './EstimatorReadout.module.css'

interface FractionNotation {
  numerator: string
  denominator: string
}

interface EstimatorReadoutProps {
  name: string
  estimandLabel: string
  description: string
  /** A short numerator/denominator pair rendered as a fraction (IPS,
   * SNIPS), or omit and use `formula` for an additive expression (DR). */
  fraction?: FractionNotation
  formula?: string
  estimate: number | null
  normalizationLabel: string
  supportFraction: string
  note?: ReactNode
  /** When set, the estimate is not shown — a plain explanation replaces
   * it (DR for a non-booking reward). Never a fabricated 0 or blank. */
  unavailableReason?: string
  /** Suppresses the row's own bottom hairline — the panel wrapping three
   * of these controls its own edge, not a CSS :last-child guess across
   * component boundaries. */
  isLast?: boolean
}

/**
 * One estimator's row within the shared Estimators panel — never an
 * isolated card. Notation is compact research shorthand, not the
 * dominant visual: the estimate itself, in mono, carries the weight.
 */
export function EstimatorReadout({
  name,
  estimandLabel,
  description,
  fraction,
  formula,
  estimate,
  normalizationLabel,
  supportFraction,
  note,
  unavailableReason,
  isLast,
}: EstimatorReadoutProps) {
  return (
    <div className={styles.row} data-last={isLast}>
      <div className={styles.identity}>
        <span className={styles.name}>{name}</span>
        <span className={styles.estimand}>{estimandLabel}</span>
        <p className={styles.description}>{description}</p>
        {fraction ? (
          <div className={styles.notation} aria-hidden="true">
            <span className={styles.numerator}>{fraction.numerator}</span>
            <span className={styles.denominator}>{fraction.denominator}</span>
          </div>
        ) : formula ? (
          <div className={`${styles.formula} mono`} aria-hidden="true">
            {formula}
          </div>
        ) : null}
      </div>

      <div className={styles.result}>
        {unavailableReason ? (
          <>
            <span className={styles.unavailable}>Not available</span>
            <p className={styles.unavailableNote}>{unavailableReason}</p>
          </>
        ) : (
          <>
            <span className={`${styles.estimate} mono tabular-nums`}>
              {estimate !== null && !Number.isNaN(estimate) ? estimate.toFixed(3) : '—'}
            </span>
            <span className={styles.normalization}>{normalizationLabel}</span>
            <span className={styles.support}>
              supported target actions <span className="mono tabular-nums">{supportFraction}</span>
            </span>
            {note ? <p className={styles.note}>{note}</p> : null}
          </>
        )}
      </div>
    </div>
  )
}
