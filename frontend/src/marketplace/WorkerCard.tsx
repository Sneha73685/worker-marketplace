import { Link } from 'react-router-dom'
import { StateTag } from '../ui/StateTag'
import { Disclosure } from '../ui/Disclosure'
import { FeatureVector } from '../stages/shared/FeatureVector'
import { categoryLabel, zoneName } from '../lib/derive'
import { fixed, rupees } from '../lib/format'
import { FEATURE_KEY_TO_NAME } from '../lib/format/features'
import type { FeatureKey } from '../lib/format/features'
import type { LiveRankedCandidate } from '../lib/derive/ranking'
import type { Category, Zone } from '../lib/types'
import { signalsFor, tagLabel, workerDisplayName } from './signals'
import styles from './Marketplace.module.css'

const VISIBLE_TAGS = 3

interface WorkerCardProps {
  candidate: LiveRankedCandidate
  taskId: string
  budgetStated: boolean
  zones: Zone[]
  categories: Category[]
}

/**
 * One recommended worker as a customer would read it: who (observable
 * profile only — ID, declared category, zone, experience, price,
 * verification, bio, sub-skills), where M10 placed them, and the
 * observable inputs M10 scored. Every value is the served value.
 */
export function WorkerCard({ candidate, taskId, budgetStated, zones, categories }: WorkerCardProps) {
  const worker = candidate.worker
  const rank = candidate.primary.rank
  const headingId = `worker-${candidate.workerId}`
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
            {workerDisplayName(candidate.workerId)}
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

      <section className={styles.signals} aria-label={`What M10 scored for ${workerDisplayName(candidate.workerId)}`}>
        <h4 className={styles.signalsTitle}>What M10 scored</h4>
        <dl className={styles.signalList}>
          {signals.map((s) => (
            <div key={s.id} className={styles.signal}>
              <dt>{s.label}</dt>
              <dd>{s.text}</dd>
              {s.value !== undefined ? (
                <dd className={styles.signalValue}>{s.value}</dd>
              ) : null}
            </div>
          ))}
        </dl>
      </section>

      <footer className={styles.cardFoot}>
        <p className={styles.scoreLine}>
          <span>
            M10 score <span className="num">{fixed(candidate.primary.score)}</span>
          </span>
          <span>
            Nearest-first B0 <span className="num">#{candidate.b0.rank}</span>
          </span>
        </p>
        <Link to={rankingHref} className={styles.inspect}>
          Inspect in Ranking <span aria-hidden="true">→</span>
        </Link>
      </footer>

      <Disclosure summary="All nine model inputs">
        <FeatureVector entries={featureEntries} label={`M10_HISTORY inputs for ${candidate.workerId}`} />
      </Disclosure>
    </article>
  )
}
