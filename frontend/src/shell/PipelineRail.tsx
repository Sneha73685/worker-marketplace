import { NavLink } from 'react-router-dom'
import { ALL_STAGES, MARKETPLACE } from '../app/stages'
import type { StageInfo } from '../lib/types'
import { SourceMarker } from '../ui/Provenance'
import { ThemeToggle } from './ThemeToggle'
import { MarketplaceGlyph } from './MarketplaceGlyph'
import { useStageHref } from '../state/useStageHref'
import { useMarketplaceHref } from '../state/useMarketplaceHref'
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
 * The pipeline rail: the customer-facing Marketplace view, then the
 * research workbench — the canonical chain in order, each stage with its
 * index and data source. ≥1200px full; 900–1199px compact (index + source
 * marker, label shown on hover/focus); <900px replaced by the top stepper.
 */
export function PipelineRail() {
  const hrefFor = useStageHref()
  const marketplaceHref = useMarketplaceHref()
  return (
    <header className={styles.rail}>
      <div className={styles.brand}>
        <span className={styles.brandName}>Worker Marketplace</span>
        <span className={styles.brandKind}>The Signal Deck</span>
      </div>
      <nav aria-label="Primary" className={styles.nav}>
        <p className={styles.groupLabel} id="rail-group-marketplace">
          Customer view
        </p>
        <ul className={styles.surface} aria-labelledby="rail-group-marketplace">
          <li>
            <NavLink to={marketplaceHref} className={styles.link} aria-label={`${MARKETPLACE.label}, ${SOURCE_TEXT.live}`}>
              <span className={styles.index} data-glyph="true">
                <MarketplaceGlyph />
              </span>
              <span className={styles.label}>{MARKETPLACE.label}</span>
              <span className={styles.markers}>
                <SourceMarker kind="live" />
              </span>
            </NavLink>
          </li>
        </ul>
        <p className={styles.groupLabel} id="rail-group-research">
          Research workbench
        </p>
        <ol className={styles.list} aria-labelledby="rail-group-research">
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
