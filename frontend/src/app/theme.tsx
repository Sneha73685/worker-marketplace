import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import type { ReactNode } from 'react'

type ThemePreference = 'system' | 'light' | 'dark'

interface ThemeContextValue {
  preference: ThemePreference
  setPreference: (preference: ThemePreference) => void
  cyclePreference: () => void
}

const STORAGE_KEY = 'worker-marketplace.theme-preference'
const ORDER: ThemePreference[] = ['system', 'light', 'dark']

/** Dark is the product default: a first-time visitor sees the instrument-
 *  panel register regardless of OS preference. "System" remains available
 *  as an explicit choice for anyone who wants their OS setting honored. */
const DEFAULT_PREFERENCE: ThemePreference = 'dark'

const DARK_THEME_COLOR = '#1b1f22'
const LIGHT_THEME_COLOR = '#ffffff'

const ThemeContext = createContext<ThemeContextValue | null>(null)

function readStoredPreference(): ThemePreference {
  if (typeof window === 'undefined') return DEFAULT_PREFERENCE
  const stored = window.localStorage.getItem(STORAGE_KEY)
  return stored === 'light' || stored === 'dark' || stored === 'system' ? stored : DEFAULT_PREFERENCE
}

function resolvesToLight(preference: ThemePreference): boolean {
  if (preference === 'light') return true
  if (preference === 'dark') return false
  if (typeof window === 'undefined') return false
  return window.matchMedia('(prefers-color-scheme: light)').matches
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [preference, setPreferenceState] = useState<ThemePreference>(readStoredPreference)

  useEffect(() => {
    const root = document.documentElement
    if (preference === 'system') {
      root.removeAttribute('data-theme')
    } else {
      root.setAttribute('data-theme', preference)
    }
    window.localStorage.setItem(STORAGE_KEY, preference)

    const meta = document.getElementById('theme-color-meta')
    const applyMetaColor = () =>
      meta?.setAttribute('content', resolvesToLight(preference) ? LIGHT_THEME_COLOR : DARK_THEME_COLOR)
    applyMetaColor()

    if (preference !== 'system') return
    const media = window.matchMedia('(prefers-color-scheme: light)')
    media.addEventListener('change', applyMetaColor)
    return () => media.removeEventListener('change', applyMetaColor)
  }, [preference])

  const setPreference = useCallback((next: ThemePreference) => {
    setPreferenceState(next)
  }, [])

  const cyclePreference = useCallback(() => {
    setPreferenceState((current) => {
      const index = ORDER.indexOf(current)
      return ORDER[(index + 1) % ORDER.length]
    })
  }, [])

  const value = useMemo(
    () => ({ preference, setPreference, cyclePreference }),
    [preference, setPreference, cyclePreference],
  )

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext)
  if (!ctx) throw new Error('useTheme must be used within ThemeProvider')
  return ctx
}
