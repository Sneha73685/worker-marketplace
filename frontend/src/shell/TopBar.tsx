import { useLayoutEffect, useRef, useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { ALL_STAGES, MARKETPLACE } from '../app/stages'
import { StageSourceMarkers } from './PipelineRail'
import { StageStepper } from './StageStepper'
import { ThemeToggle } from './ThemeToggle'
import { MarketplaceGlyph } from './MarketplaceGlyph'
import { useStageHref } from '../state/useStageHref'
import { useMarketplaceHref } from '../state/useMarketplaceHref'
import styles from './TopBar.module.css'

/**
 * <900px replacement for the rail: the current stage (or the Marketplace
 * view), previous/next stepping along the chain, and a menu listing the
 * Marketplace and the whole chain with data sources.
 */
export function TopBar() {
  const location = useLocation()
  const onMarketplace = location.pathname.startsWith(MARKETPLACE.path)
  const current = ALL_STAGES.find((s) => location.pathname.startsWith(s.path)) ?? ALL_STAGES[0]
  const [open, setOpen] = useState(false)
  const hrefFor = useStageHref()
  const marketplaceHref = useMarketplaceHref()
  const barRef = useRef<HTMLElement>(null)

  // Publish the bar's real height (0 when hidden at ≥900px) as --topbar-h:
  // the sticky context bar and inspector offset by it.
  useLayoutEffect(() => {
    const el = barRef.current
    if (!el) return
    const root = document.documentElement
    const publish = () => root.style.setProperty('--topbar-h', `${Math.ceil(el.getBoundingClientRect().height)}px`)
    publish()
    const ro = new ResizeObserver(publish)
    ro.observe(el)
    window.addEventListener('resize', publish)
    return () => {
      ro.disconnect()
      window.removeEventListener('resize', publish)
    }
  }, [])
  const buttonRef = useRef<HTMLButtonElement>(null)

  const [seenPath, setSeenPath] = useState(location.pathname)
  if (seenPath !== location.pathname) {
    setSeenPath(location.pathname)
    setOpen(false)
  }

  return (
    <header className={styles.bar} ref={barRef}>
      <div className={styles.row}>
        <button
          ref={buttonRef}
          type="button"
          className={styles.menuButton}
          aria-expanded={open}
          aria-controls="stage-menu"
          onClick={() => setOpen((o) => !o)}
        >
          {onMarketplace ? (
            <>
              <span className={styles.index}>
                <MarketplaceGlyph />
              </span>
              <span className={styles.current}>{MARKETPLACE.label}</span>
            </>
          ) : (
            <>
              <span className={styles.index}>{current.index}</span>
              <span className={styles.current}>{current.label}</span>
              <StageSourceMarkers stage={current} />
            </>
          )}
          <span className="visually-hidden">— open navigation</span>
          <svg viewBox="0 0 10 6" width="10" height="6" aria-hidden="true" data-open={open} className={styles.chevron}>
            <path d="M1 1l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.4" />
          </svg>
        </button>
        {onMarketplace ? null : <StageStepper stageId={current.id} compact />}
        <ThemeToggle />
      </div>
      <nav
        id="stage-menu"
        aria-label="Primary"
        hidden={!open}
        className={styles.menu}
        onKeyDown={(event) => {
          if (event.key === 'Escape') {
            setOpen(false)
            buttonRef.current?.focus()
          }
        }}
      >
        <p className={styles.menuGroup}>Customer view</p>
        <ul className={styles.menuList}>
          <li>
            <NavLink to={marketplaceHref} className={styles.menuLink}>
              <span className={styles.index}>
                <MarketplaceGlyph />
              </span>
              <span>{MARKETPLACE.label}</span>
            </NavLink>
          </li>
        </ul>
        <p className={styles.menuGroup}>Research workbench</p>
        <ol className={styles.menuList}>
          {ALL_STAGES.map((stage) => (
            <li key={stage.id}>
              <NavLink to={hrefFor(stage)} className={styles.menuLink}>
                <span className={styles.index}>{stage.index}</span>
                <span>{stage.label}</span>
                <StageSourceMarkers stage={stage} />
              </NavLink>
            </li>
          ))}
        </ol>
      </nav>
    </header>
  )
}
