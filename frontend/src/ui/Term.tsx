import { useEffect, useId, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { GLOSSARY } from './glossary'
import type { GlossaryTerm } from './glossary'
import styles from './Term.module.css'

/** Inline notation with its definition on demand (click/Enter; Escape
 * closes). Keyboard- and touch-reachable — never hover-only. */
export function Term({ term, children }: { term: GlossaryTerm; children?: ReactNode }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const ref = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    if (!open) return
    function onDown(event: PointerEvent) {
      if (ref.current && !ref.current.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', onDown)
    return () => document.removeEventListener('pointerdown', onDown)
  }, [open])

  return (
    <span className={styles.wrap} ref={ref}>
      <button
        type="button"
        className={styles.term}
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={(event) => {
          if (event.key === 'Escape') setOpen(false)
        }}
      >
        {children ?? term}
      </button>
      <span id={id} role="note" className={styles.popover} hidden={!open}>
        <strong className={styles.popTerm}>{term}</strong> {GLOSSARY[term]}
      </span>
    </span>
  )
}
