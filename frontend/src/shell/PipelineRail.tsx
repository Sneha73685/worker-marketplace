import { NavLink } from 'react-router-dom'
import { ALL_STAGES } from '../app/stages'
import type { StageInfo } from '../lib/types'
import { SourceMarker } from '../ui/Provenance'
import { ThemeToggle } from './ThemeToggle'
import { useStageHref } from '../state/useStageHref'
import styles from './PipelineRail.module.css'

export function StageSourceMarkers({ stage }: { stage: StageInfo }) {
  if (stage.source === 'mixed') {
    return (
      <span className={styles.markers}>
        <SourceMarker kind="live" />
        <SourceMarker kind="fixture" />
      </span>
    )
  }
  return (
    <span className={styles.markers}>
      <SourceMarker kind={stage.source} />
    </span>
  )
}

const SOURCE_TEXT: Record<StageInfo['source'], string> = { live: 'live data', fixture: 'fixture data', mixed: 'live and fixture data' }

/**
 * The pipeline rail: the canonical chain in order, each stage with its
 * index and data source. ≥1200px full; 900–1199px compact (index + source
 * marker, label shown on hover/focus); <900px replaced by the top stepper.
 */
export function PipelineRail() {
  const hrefFor = useStageHref()
  return (
    <header className={styles.rail}>
      <div className={styles.brand}>
        <span className={styles.brandName}>Worker Marketplace</span>
        <span className={styles.brandKind}>The Signal Deck</span>
      </div>
      <nav aria-label="Research pipeline" className={styles.nav}>
        <ol className={styles.list}>
          {ALL_STAGES.map((stage) => (
            <li key={stage.id} className={styles.item} data-brief={stage.id === 'brief'}>
              <NavLink to={hrefFor(stage)} className={styles.link} aria-label={`${stage.index} ${stage.label}, ${SOURCE_TEXT[stage.source]}`}>
                <span className={styles.index}>{stage.index}</span>
                <span className={styles.label}>{stage.label}</span>
                <StageSourceMarkers stage={stage} />
              </NavLink>
            </li>
          ))}
        </ol>
      </nav>
      <div className={styles.legend} aria-hidden="true">
        <span>
          <SourceMarker kind="live" /> live
        </span>
        <span>
          <SourceMarker kind="fixture" /> fixture
        </span>
      </div>
      <div className={styles.footer}>
        <ThemeToggle />
      </div>
    </header>
  )
}
