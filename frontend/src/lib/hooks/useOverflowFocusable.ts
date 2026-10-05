import { useLayoutEffect, useRef, useState } from 'react'

/**
 * A horizontally/vertically scrolling container must be keyboard-reachable
 * (WCAG scrollable-region-focusable) — but only while it actually
 * overflows, so non-scrolling charts and tables add no extra tab stop.
 */
export function useOverflowFocusable<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [overflowing, setOverflowing] = useState(false)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const check = () => setOverflowing(el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1)
    check()
    const ro = new ResizeObserver(check)
    ro.observe(el)
    if (el.firstElementChild) ro.observe(el.firstElementChild)
    return () => ro.disconnect()
  }, [])
  return { ref, tabIndex: overflowing ? 0 : undefined }
}
