import type { ReactNode } from 'react'
import styles from './Section.module.css'

interface SectionProps {
  id: string
  index: string
  title: string
  description?: string
  children: ReactNode
}

/**
 * Consistent section scaffolding used to assemble a page out of
 * self-contained panels (provenance, snapshot, model roster, ...). The
 * numeric index isn't decorative — it mirrors the §-numbering the
 * project's own architecture document uses, so a section's position in
 * the page is a stable, referenceable thing.
 */
export function Section({ id, index, title, description, children }: SectionProps) {
  const headingId = `${id}-heading`
  return (
    <section className={styles.section} aria-labelledby={headingId}>
      <div className={styles.inner}>
        <div className={styles.heading}>
          <span className={styles.index} aria-hidden="true">
            {index}
          </span>
          <h2 className={styles.title} id={headingId}>
            {title}
          </h2>
        </div>
        {description ? <p className={styles.description}>{description}</p> : null}
        {children}
      </div>
    </section>
  )
}
