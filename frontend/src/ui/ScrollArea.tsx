import type { ReactNode } from 'react'
import { useOverflowFocusable } from '../lib/hooks/useOverflowFocusable'

/** A scroll wrapper that becomes a focusable, labeled region only while it overflows. */
export function ScrollArea({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  const { ref, tabIndex } = useOverflowFocusable<HTMLDivElement>()
  return (
    <div ref={ref} className={className} tabIndex={tabIndex} role={tabIndex === 0 ? 'region' : undefined} aria-label={tabIndex === 0 ? `${label} (scrollable)` : undefined}>
      {children}
    </div>
  )
}
