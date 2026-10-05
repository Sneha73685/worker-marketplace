import { useTheme } from '../app/theme'
import styles from './ThemeToggle.module.css'

const LABEL = { system: 'System', light: 'Light', dark: 'Dark' } as const
const NEXT = { system: 'light', light: 'dark', dark: 'system' } as const

/** Cycles System → Light → Dark. The accessible name states both the
 * current theme and what the next press does, so the result is predictable. */
export function ThemeToggle() {
  const { preference, cyclePreference } = useTheme()
  return (
    <button
      type="button"
      className={styles.toggle}
      onClick={cyclePreference}
      aria-label={`Theme: ${LABEL[preference]}. Activate to switch to ${LABEL[NEXT[preference]]}.`}
    >
      <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true" className={styles.glyph}>
        <circle cx="6" cy="6" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.2" />
        <path d="M6 1.5a4.5 4.5 0 0 1 0 9z" fill="currentColor" />
      </svg>
      <span className={styles.text}>{LABEL[preference]}</span>
    </button>
  )
}
