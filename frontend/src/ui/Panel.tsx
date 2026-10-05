import { useId } from 'react'
import type { ReactNode } from 'react'
import { SourceMarker } from './Provenance'
import type { ProvenanceKind } from './Provenance'
import styles from './Panel.module.css'

interface PanelProps {
  title: ReactNode
  /** One sentence: what this panel shows. Not a caveat paragraph. */
  description?: ReactNode
  /** Per-panel data source, when it differs from (or needs restating against) the stage's. */
  source?: ProvenanceKind
  actions?: ReactNode
  children: ReactNode
  /** 'primary' = the stage's main instrument (stronger frame). */
  emphasis?: 'primary' | 'default'
  headingLevel?: 2 | 3
  id?: string
  /** Body without padding — for a single full-bleed table (its frame becomes the panel's edge). */
  flush?: boolean
}

/** A hairline-framed region with a title and optional actions — the unit
 * every workbench is composed from. Replaces the old numbered Section. */
export function Panel({ title, description, source, actions, children, emphasis = 'default', headingLevel = 2, id, flush = false }: PanelProps) {
  const autoId = useId()
  const headingId = `${id ?? autoId}-heading`
  const Heading = headingLevel === 2 ? 'h2' : 'h3'
  return (
    <section className={styles.panel} data-emphasis={emphasis} aria-labelledby={headingId} id={id}>
      <header className={styles.header}>
        <div className={styles.titles}>
          <Heading className={styles.title} id={headingId}>
            {source ? <SourceMarker kind={source} label={`${source} data`} /> : null}
            {title}
          </Heading>
          {description ? <p className={styles.description}>{description}</p> : null}
        </div>
        {actions ? <div className={styles.actions}>{actions}</div> : null}
      </header>
      <div className={styles.body} data-flush={flush}>
        {children}
      </div>
    </section>
  )
}
