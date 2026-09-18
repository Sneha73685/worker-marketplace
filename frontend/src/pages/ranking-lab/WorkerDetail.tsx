import type { ObservableFeatures, RankingCandidate } from '../../lib/types'
import { MetricReadout } from '../../components/metric-readout/MetricReadout'
import { B1_WEIGHTS } from '../../lib/api'
import styles from './WorkerDetail.module.css'

interface WorkerDetailProps {
  candidate: RankingCandidate | null
}

type B1FeatureKey = Exclude<keyof ObservableFeatures, 'completionRate' | 'contactBookingConversion'>
type LiveOnlyFeatureKey = 'completionRate' | 'contactBookingConversion'

const FEATURE_ROWS: Array<{ key: B1FeatureKey; label: string }> = [
  { key: 'distanceRatio', label: 'distance_ratio' },
  { key: 'categoryMatch', label: 'category_match' },
  { key: 'lexicalOverlap', label: 'lexical_overlap' },
  { key: 'yearsExperience', label: 'years_experience' },
  { key: 'priceFit', label: 'price_fit' },
  { key: 'verificationFlag', label: 'verification_flag' },
  { key: 'smoothedReputation', label: 'smoothed_reputation' },
]

/** M10_HISTORY's two additions over B1 (models/m10_history_lgbm_ranker.py)
 * — only ever present (non-undefined) on a live candidate. */
const LIVE_ONLY_FEATURE_ROWS: Array<{ key: LiveOnlyFeatureKey; label: string }> = [
  { key: 'completionRate', label: 'completion_rate' },
  { key: 'contactBookingConversion', label: 'contact_booking_conversion' },
]

function formatFeatureValue(key: B1FeatureKey | LiveOnlyFeatureKey, value: number | null | undefined): string {
  if (value === undefined) return '—'
  if (key === 'categoryMatch') {
    return value === null ? 'n/a — task category not declared' : value.toFixed(3)
  }
  if (key === 'verificationFlag') {
    return `${value} (${value === 1 ? 'verified' : 'unverified'})`
  }
  if (key === 'yearsExperience' && typeof value === 'number') {
    const rawYears = Math.round(Math.expm1(value))
    return `${value.toFixed(3)} (${rawYears} yr${rawYears === 1 ? '' : 's'}, log1p)`
  }
  return typeof value === 'number' ? value.toFixed(3) : '—'
}

interface Contribution {
  signedValue: number
  weight: number
  contribution: number
  note?: string
}

function computeContribution(key: B1FeatureKey, features: ObservableFeatures): Contribution {
  const weight = B1_WEIGHTS[key]
  if (key === 'distanceRatio') {
    const signedValue = -features.distanceRatio
    return { signedValue, weight, contribution: weight * signedValue, note: 'shown as −distance_ratio: further away contributes negatively' }
  }
  if (key === 'categoryMatch') {
    const filled = features.categoryMatch ?? 0
    return {
      signedValue: filled,
      weight,
      contribution: weight * filled,
      note: features.categoryMatch === null ? 'folded to 0 — task category not declared' : undefined,
    }
  }
  const raw = features[key] as number
  return { signedValue: raw, weight, contribution: weight * raw }
}

function formatSigned(value: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(3)}`
}

/**
 * Feature profile and B0/B1 comparison for the selected candidate — the
 * answer to "why did this observable feature vector lead the models to
 * place this worker where they did." Every number here is either a
 * canonical observable feature (§15) or arithmetic derived from one; none
 * of it is confidence, probability, or hidden state.
 */
export function WorkerDetail({ candidate }: WorkerDetailProps) {
  if (!candidate) {
    return (
      <div className={styles.empty}>
        <p>Select a candidate from either ladder to inspect its observable feature vector and model scores.</p>
      </div>
    )
  }

  const isLive = candidate.b1 === null

  // Live candidates have a `primary` (M10HistoryLGBM) result instead of a
  // `b1` one — both are guaranteed non-null exactly when the other is null
  // (lib/api/ranking.ts's own construction), so this branch never reads a
  // null field.
  const secondaryResult = isLive ? candidate.primary! : candidate.b1!
  const secondaryLabel = isLive ? 'M10HistoryLGBM' : 'B1'

  const displacement = secondaryResult.rank - candidate.b0.rank
  const displacementGlyph = displacement === 0 ? '—' : displacement > 0 ? '▼' : '▲'
  const displacementText = displacement === 0 ? 'unchanged' : `${displacement > 0 ? '+' : ''}${displacement}`

  // The linear weight × feature contribution breakdown below is ONLY valid
  // for B1's fixed linear combination (models/b1_weighted.py) — LightGBM
  // (models/m10_history_lgbm_ranker.py) is a nonlinear gradient-boosted
  // ensemble with no per-feature linear weight at all, so this table (and
  // its "= B1 score" sum) is never computed or shown for a live candidate.
  // Fabricating one would misrepresent how the live model actually scores.
  const contributions = isLive
    ? []
    : FEATURE_ROWS.map((row) => ({
        ...row,
        ...computeContribution(row.key, candidate.features),
      }))
  const contributionSum = contributions.reduce((sum, row) => sum + row.contribution, 0)

  return (
    <div className={styles.detail}>
      <div className={styles.workerHead}>
        <span className={styles.workerLabel}>Selected candidate</span>
        <span className={`${styles.workerId} mono`}>{candidate.workerId}</span>
        <span className={`${styles.workerMeta} mono`}>
          {candidate.zoneId} · {candidate.declaredCategory ?? 'no declared category'}
        </span>
      </div>

      <div className={styles.scoreRow}>
        <MetricReadout label="B0 rank" value={String(candidate.b0.rank).padStart(2, '0')} />
        <MetricReadout label="B0 score" value={candidate.b0.score.toFixed(3)} />
        <MetricReadout label={`${secondaryLabel} rank`} value={String(secondaryResult.rank).padStart(2, '0')} />
        <MetricReadout label={`${secondaryLabel} score`} value={secondaryResult.score.toFixed(3)} />
        <MetricReadout
          label="Displacement"
          value={`${displacementGlyph} ${displacementText}`}
          detail={`${secondaryLabel} rank − B0 rank`}
        />
      </div>

      <section className={styles.section} aria-labelledby="feature-vector-heading">
        <h3 className={styles.sectionLabel} id="feature-vector-heading">
          Observable feature vector
        </h3>
        <ul className={styles.featureList}>
          {FEATURE_ROWS.map((row) => (
            <li key={row.key} className={styles.featureRow}>
              <span className={`${styles.featureName} mono`}>{row.label}</span>
              <span className={`${styles.featureValue} mono tabular-nums`}>
                {formatFeatureValue(row.key, candidate.features[row.key])}
              </span>
            </li>
          ))}
          {isLive
            ? LIVE_ONLY_FEATURE_ROWS.map((row) => (
                <li key={row.key} className={styles.featureRow}>
                  <span className={`${styles.featureName} mono`}>{row.label}</span>
                  <span className={`${styles.featureValue} mono tabular-nums`}>
                    {formatFeatureValue(row.key, candidate.features[row.key])}
                  </span>
                </li>
              ))
            : null}
        </ul>
      </section>

      {isLive ? (
        <section className={styles.section} aria-labelledby="contribution-heading">
          <h3 className={styles.sectionLabel} id="contribution-heading">
            M10HistoryLGBM scoring
          </h3>
          <p className={styles.scoreCaveat}>
            M10HistoryLGBM (models/m10_history_lgbm_ranker.py) is a nonlinear gradient-boosted ensemble
            (LightGBM) over all 9 observable features above, scored as P(booking=1) — it has no fixed
            per-feature weight and therefore no linear contribution breakdown to show, unlike B1.
          </p>
        </section>
      ) : (
        <section className={styles.section} aria-labelledby="contribution-heading">
          <h3 className={styles.sectionLabel} id="contribution-heading">
            B1 contribution breakdown
          </h3>
          <div className={styles.tableWrap}>
            <table className={styles.contributionTable}>
              <thead>
                <tr>
                  <th scope="col">Feature</th>
                  <th scope="col" className={styles.num}>
                    Value
                  </th>
                  <th scope="col" className={styles.num}>
                    Weight
                  </th>
                  <th scope="col" className={styles.num}>
                    Contribution
                  </th>
                </tr>
              </thead>
              <tbody>
                {contributions.map((row) => (
                  <tr key={row.key}>
                    <td className="mono">
                      {row.label}
                      {row.note ? <span className={styles.note}> — {row.note}</span> : null}
                    </td>
                    <td className={`${styles.num} mono tabular-nums`}>{row.signedValue.toFixed(3)}</td>
                    <td className={`${styles.num} mono tabular-nums`}>{row.weight.toFixed(2)}</td>
                    <td className={`${styles.num} mono tabular-nums`}>{formatSigned(row.contribution)}</td>
                  </tr>
                ))}
              </tbody>
              <tfoot>
                <tr>
                  <td colSpan={3}>Sum (= B1 score)</td>
                  <td className={`${styles.num} mono tabular-nums`}>{formatSigned(contributionSum)}</td>
                </tr>
              </tfoot>
            </table>
          </div>
          <p className={styles.scoreCaveat}>
            Scores are a fixed linear combination of observable features — not a probability or a confidence estimate.
          </p>
        </section>
      )}
    </div>
  )
}
