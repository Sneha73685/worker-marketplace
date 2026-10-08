import { Link } from 'react-router-dom'
import { StateTag } from '../ui/StateTag'
import { FeatureVector } from '../stages/shared/FeatureVector'
import { categoryLabel, zoneName } from '../lib/derive'
import { fixed, rupees } from '../lib/format'
import { FEATURE_KEY_TO_NAME } from '../lib/format/features'
import type { FeatureKey } from '../lib/format/features'
import type { LiveRankedCandidate } from '../lib/derive/ranking'
import type { Category, Zone } from '../lib/types'
import { signalsFor, tagLabel, workerDisplayName } from './signals'
import { Details } from './Details'
import styles from './Marketplace.module.css'

const VISIBLE_TAGS = 3

interface WorkerCardProps {
  candidate: LiveRankedCandidate
  taskId: string
  /** |W(q)| — the eligible pool M10 ranked this worker within. */
  poolSize: number
  budgetStated: boolean
  zones: Zone[]
  categories: Category[]
}

/**
 * One recommended worker as a customer would read it. Customer layer
 * first (open by default): rank, ID, verification, declared category and
 * zone, experience, price, service radius, bio, sub-skills. Research layer
 * behind "Model details" (collapsed): the observable inputs M10 scored,
 * its score, B0's rank and all nine inputs — moved, not removed. Every
 * value is the served value.
 */
export function WorkerCard({ candidate, taskId, poolSize, budgetStated, zones, categories }: WorkerCardProps) {
  const worker = candidate.worker
  const rank = candidate.primary.rank
  const headingId = `worker-${candidate.workerId}`
  const name = workerDisplayName(candidate.workerId)
  const tags = worker?.declaredSubskillTags ?? []
  const signals = signalsFor(candidate.features, budgetStated)
  const featureEntries = (Object.keys(FEATURE_KEY_TO_NAME) as FeatureKey[]).map(
    (key) => [FEATURE_KEY_TO_NAME[key], candidate.features[key]] as [string, number | boolean | null | undefined],
  )
  const rankingHref = `/ranking?task=${encodeURIComponent(taskId)}&worker=${encodeURIComponent(candidate.workerId)}`

  return (
    <article className={styles.card} data-top={rank === 1} aria-labelledby={headingId}>
      <header className={styles.cardHead}>
        <span className={styles.rank}>
          <span className="visually-hidden">M10 rank </span>
          <span className={styles.rankHash} aria-hidden="true">
            #
          </span>
          {rank}
        </span>
        <div className={styles.who}>
          <h3 className={styles.workerName} id={headingId}>
            {name}
          </h3>
          <span className={styles.workerId}>{candidate.workerId}</span>
        </div>
        {worker ? <StateTag state={worker.verificationFlag ? 'included' : 'neutral'} label={worker.verificationFlag ? 'Verified' : 'Not verified'} /> : null}
      </header>

      {worker ? (
        <>
          <p className={styles.trade}>
            {categoryLabel(categories, worker.declaredCategory) ?? 'No declared category'} <span aria-hidden="true">·</span> {zoneName(zones, worker.zoneId)}
          </p>
          <dl className={styles.facts}>
            <div>
              <dt>Experience</dt>
              <dd className="num">
                {worker.yearsExperience} {worker.yearsExperience === 1 ? 'yr' : 'yrs'}
              </dd>
            </div>
            <div>
              <dt>Declared price</dt>
              <dd className="num">{rupees(worker.declaredPrice)}</dd>
            </div>
            <div>
              <dt>Service radius</dt>
              <dd className="num">{worker.serviceRadiusKm.toFixed(1)} km</dd>
            </div>
          </dl>
          <p className={styles.bio}>{worker.bioText}</p>
          {tags.length > 0 ? (
            <ul className={styles.tags} aria-label="Declared sub-skills">
              {tags.slice(0, VISIBLE_TAGS).map((t) => (
                <li key={t}>{tagLabel(t)}</li>
              ))}
              {tags.length > VISIBLE_TAGS ? <li className={styles.tagMore}>+{tags.length - VISIBLE_TAGS} more</li> : null}
            </ul>
          ) : null}
        </>
      ) : null}

      <section className={styles.why} aria-labelledby={`${headingId}-why`}>
        <h4 className={styles.whyTitle} id={`${headingId}-why`}>
          Why this recommendation?
        </h4>
        <p className={styles.whyText}>
          Ranked <span className="num">#{rank}</span> of {poolSize} eligible workers by M10, the marketplace’s recommender.
        </p>
        <Details summary="Model details" context={`for ${name}`}>
          <p className={styles.detailsNote}>
            M10 does not expose per-feature explanations. The values below are the observable inputs served to the model, not explanations of its decision.
            Track records are smoothed toward the market average, so a worker with little history reads close to it.
          </p>
          <h5 className={styles.signalsTitle}>What M10 scored</h5>
          <dl className={styles.signalList}>
            {signals.map((s) => (
              <div key={s.id} className={styles.signal}>
                <dt>{s.label}</dt>
                <dd>{s.text}</dd>
                {s.value !== undefined ? <dd className={styles.signalValue}>{s.value}</dd> : null}
              </div>
            ))}
          </dl>
          <p className={styles.scoreLine}>
            <span>
              M10 score <span className="num">{fixed(candidate.primary.score)}</span>
            </span>
            <span>
              Nearest-first B0 <span className="num">#{candidate.b0.rank}</span>
            </span>
          </p>
          <h5 className={styles.signalsTitle}>All nine model inputs</h5>
          <div className={styles.inputs}>
            <FeatureVector entries={featureEntries} label={`M10_HISTORY inputs for ${candidate.workerId}`} />
          </div>
        </Details>
      </section>

      <footer className={styles.cardFoot}>
        <Link to={rankingHref} className={styles.inspect}>
          Inspect in Ranking<span className="visually-hidden">: {name}</span> <span aria-hidden="true">→</span>
        </Link>
      </footer>
    </article>
  )
}
