import { Link } from 'react-router-dom'
import type { ResearchFlowStage } from '../../lib/types'
import styles from './StructuralFlow.module.css'

interface StructuralFlowProps {
  stages: ResearchFlowStage[]
}

/**
 * The causal flow this whole project studies, rendered as an actual
 * instrument rather than a plain <ol> of arrow-joined boxes: a structural
 * line runs through every stage's marker (horizontal on wide viewports,
 * vertical on narrow ones — pure CSS, no JS measurement). The marker's
 * shape, not its color alone, carries implemented/not-built status: a
 * filled square for implemented, a dashed outline for not built — see the
 * legend line below the diagram. Order is real (§29 of
 * canonical-architecture.md), so this is a semantic <ol>, not a <ul>.
 */
export function StructuralFlow({ stages }: StructuralFlowProps) {
  return (
    <div className={styles.wrap}>
      <nav aria-label="Research flow, world through inference" className={styles.scroll}>
        <ol className={styles.flow}>
          {stages.map((stage) => {
            const inner = (
              <>
                <svg
                  className={styles.marker}
                  data-status={stage.status}
                  viewBox="0 0 10 10"
                  width="10"
                  height="10"
                  aria-hidden="true"
                >
                  <title>{stage.status === 'implemented' ? 'Backend implemented' : 'Not yet built'}</title>
                  {stage.status === 'implemented' ? (
                    <rect x="0.5" y="0.5" width="9" height="9" />
                  ) : (
                    <rect x="1" y="1" width="8" height="8" fill="none" strokeWidth="1.4" strokeDasharray="2 1.6" />
                  )}
                </svg>
                <span className={styles.label}>{stage.label}</span>
                <span className={styles.detail}>{stage.detail}</span>
                <span className={`${styles.ref} mono`}>{stage.backendRef}</span>
                {stage.href ? <span className={styles.go}>Explore →</span> : null}
              </>
            )
            return (
              <li className={styles.stage} key={stage.id}>
                {stage.href ? (
                  <Link to={stage.href} className={styles.node}>
                    {inner}
                  </Link>
                ) : (
                  <div className={styles.node} data-static="true">
                    {inner}
                  </div>
                )}
              </li>
            )
          })}
        </ol>
      </nav>
      <p className={styles.legend}>
        <span className={styles.legendGlyph} data-kind="implemented" aria-hidden="true" /> backend implemented
        <span className={styles.legendGlyph} data-kind="not_built" aria-hidden="true" /> not yet built
        <span className={styles.legendNote}>
          — every stage below has working code behind it, backed by fixture data rather than a live generation run.
        </span>
      </p>
    </div>
  )
}
