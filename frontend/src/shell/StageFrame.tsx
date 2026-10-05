import { useEffect, useLayoutEffect, useRef } from 'react'
import type { ReactNode } from 'react'
import { useLocation } from 'react-router-dom'
import { stageById } from '../app/stages'
import { ProvenanceChip, ScopeNote } from '../ui/Provenance'
import type { ProvenanceField, ProvenanceKind } from '../ui/Provenance'
import { useStageContext } from '../state/StageContext'
import { taskKey } from '../state/taskKey'
import { StageStepper } from './StageStepper'
import styles from './StageFrame.module.css'

export interface StageProvenance {
  kind: ProvenanceKind
  source?: string
  fields?: ProvenanceField[]
  note?: string
}

interface StageFrameProps {
  stageId: string
  /** One provenance chip per stage (two only where a stage genuinely mixes sources). */
  provenance: StageProvenance[]
  /** B0/B1-only fixture stages render the one standard scope note. */
  scopeNote?: boolean
  /** Persistent, sticky context controls (task / model / view …). */
  context?: ReactNode
  children: ReactNode
}

/**
 * Stage header (index, title, research question, provenance) + sticky
 * context bar + the stage's workbench. Every stage renders through this,
 * so the family resemblance is structural, not by convention.
 *
 * It also (a) records this stage's query string for the rail/stepper, so
 * returning restores it, and (b) publishes the context bar's real height
 * as --context-h, which the sticky inspector offsets by.
 */
export function StageFrame({ stageId, provenance, scopeNote = false, context, children }: StageFrameProps) {
  const stage = stageById(stageId)
  const { search } = useLocation()
  const { task, recordVisit } = useStageContext()
  const carriedKey = taskKey(task)
  const contextRef = useRef<HTMLDivElement>(null)
  const hasContext = Boolean(context)

  useEffect(() => {
    recordVisit(stageId, { search, carriedKey })
  }, [stageId, search, carriedKey, recordVisit])

  useLayoutEffect(() => {
    const root = document.documentElement
    const el = contextRef.current
    if (!el) {
      root.style.setProperty('--context-h', '0px')
      return
    }
    const publish = () => root.style.setProperty('--context-h', `${Math.ceil(el.getBoundingClientRect().height)}px`)
    publish()
    const ro = new ResizeObserver(publish)
    ro.observe(el)
    return () => ro.disconnect()
  }, [hasContext])

  return (
    <>
      <title>{`${stage.index} ${stage.label} — The Signal Deck`}</title>
      <header className={styles.header}>
        <div className={styles.headRow}>
          <h1 className={styles.title}>
            <span className={styles.index}>{stage.index}</span>
            {stage.label}
          </h1>
          <div className={styles.stepper}>
            <StageStepper stageId={stageId} />
          </div>
        </div>
        <p className={styles.question}>{stage.question}</p>
        <div className={styles.meta}>
          {provenance.map((p, i) => (
            <ProvenanceChip key={i} kind={p.kind} source={p.source} fields={p.fields} note={p.note} />
          ))}
          {scopeNote ? <ScopeNote /> : null}
        </div>
      </header>
      {context ? (
        <div className={styles.context} role="region" aria-label={`${stage.label} context`} ref={contextRef}>
          <div className={styles.contextInner}>{context}</div>
        </div>
      ) : null}
      <div className={styles.body}>{children}</div>
    </>
  )
}
