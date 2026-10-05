import { useSyncExternalStore } from 'react'

/** Subscribes to a media query. Used only where the ARIA structure itself
 * must change with the layout (e.g. a ladder pair becoming tabs). */
export function useMediaQuery(query: string): boolean {
  return useSyncExternalStore(
    (onChange) => {
      const mql = window.matchMedia(query)
      mql.addEventListener('change', onChange)
      return () => mql.removeEventListener('change', onChange)
    },
    () => window.matchMedia(query).matches,
    () => false,
  )
}
