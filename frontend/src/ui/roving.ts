import type { KeyboardEvent } from 'react'

export type Orientation = 'horizontal' | 'vertical' | 'both'

/**
 * Index arithmetic for APG roving-tabindex collections (tabs, radio groups,
 * listboxes, selectable rows). Returns the next index for a navigation
 * key, or null when the key isn't a navigation key for this orientation.
 */
export function nextRovingIndex(event: KeyboardEvent, current: number, count: number, orientation: Orientation): number | null {
  if (count === 0) return null
  const prevKeys = orientation === 'horizontal' ? ['ArrowLeft'] : orientation === 'vertical' ? ['ArrowUp'] : ['ArrowLeft', 'ArrowUp']
  const nextKeys = orientation === 'horizontal' ? ['ArrowRight'] : orientation === 'vertical' ? ['ArrowDown'] : ['ArrowRight', 'ArrowDown']
  if (nextKeys.includes(event.key)) return (current + 1) % count
  if (prevKeys.includes(event.key)) return (current - 1 + count) % count
  if (event.key === 'Home') return 0
  if (event.key === 'End') return count - 1
  return null
}

/** Move DOM focus to the element with this id on the next frame (after the
 * roving tabindex re-render has landed). */
export function focusById(id: string) {
  requestAnimationFrame(() => document.getElementById(id)?.focus())
}
