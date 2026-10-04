import type { ReactNode } from 'react'
import { MockBadge } from '../mock-badge/MockBadge'
import styles from './PageHeader.module.css'

interface PageHeaderProps {
  title: string
  questionLabel: string
  question: string
  /** Overview's own statement runs one step larger — it's the project's
   * question, not one screen's — everything else uses the default size. */
  size?: 'default' | 'lg'
  /** Overview shows MockBadge once already, attached to ProvenanceBar
   * directly below this header — a second badge there would be
   * redundant. Every other screen has no equivalent identity strip, so
   * the badge belongs here instead. */
  showMockBadge?: boolean
  /** Page-specific metadata/controls that belong directly under the
   * research question — a ReadoutStrip, a data-provenance note. Kept as
   * a slot rather than a fixed shape, since what belongs here genuinely
   * differs per screen. */
  children?: ReactNode
}

/**
 * The one title+research-question header shape shared by every screen —
 * previously ~30 identical lines of CSS copy-pasted into eight page
 * modules (a genuine drift risk, not intentional per-page variation).
 * Extracted here so the family resemblance the Signal Deck depends on is
 * enforced structurally, not by convention. Still just chrome: every
 * page keeps its own section composition below this.
 */
export function PageHeader({ title, questionLabel, question, size = 'default', showMockBadge = true, children }: PageHeaderProps) {
  return (
    <header className={styles.header}>
      <div className={styles.titleRow}>
        <h1 className={styles.title}>{title}</h1>
        {showMockBadge ? <MockBadge /> : null}
      </div>
      <blockquote className={styles.focus} data-size={size}>
        <span className={styles.focusLabel}>{questionLabel}</span>
        <p className={styles.focusText}>{question}</p>
      </blockquote>
      {children}
    </header>
  )
}
