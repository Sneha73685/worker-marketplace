import { useState } from 'react'
import type { ReactNode } from 'react'
import { focusById, nextRovingIndex } from './roving'
import styles from './SelectableList.module.css'

interface SelectableListProps<T> {
  /** Accessible name of the collection. */
  label: string
  items: T[]
  getId: (item: T) => string
  /** DOM id for an item's option element (lets callers measure rows, e.g. ladder connectors). */
  getDomId: (item: T) => string
  selectedId: string | null
  onSelect: (id: string | null) => void
  renderItem: (item: T, state: { selected: boolean }) => ReactNode
  /** Optional non-interactive separator rendered BEFORE an item (e.g. a top-N boundary). */
  renderBefore?: (item: T, index: number) => ReactNode
  getItemLabel: (item: T) => string
  /** Escape clears the selection (default true). */
  clearable?: boolean
  dense?: boolean
}

/**
 * A single-select collection with ONE tab stop (APG listbox, roving
 * tabindex): ↑/↓ move focus, Home/End jump, Enter/Space select, Escape
 * clears. Replaces "every row is its own button in the tab order".
 */
export function SelectableList<T>({
  label,
  items,
  getId,
  getDomId,
  selectedId,
  onSelect,
  renderItem,
  renderBefore,
  getItemLabel,
  clearable = true,
  dense = false,
}: SelectableListProps<T>) {
  const selectedIndex = items.findIndex((item) => getId(item) === selectedId)
  const [activeIndex, setActiveIndex] = useState(selectedIndex >= 0 ? selectedIndex : 0)
  // The tab stop follows an externally-made selection (e.g. picked in a
  // chart) — adjusted during render, React's pattern for derived state.
  const [seenSelected, setSeenSelected] = useState(selectedIndex)
  if (selectedIndex !== seenSelected) {
    setSeenSelected(selectedIndex)
    if (selectedIndex >= 0) setActiveIndex(selectedIndex)
  }
  const active = Math.min(Math.max(0, activeIndex), Math.max(0, items.length - 1))
  const tabStop = active

  return (
    <ul
      className={styles.list}
      data-dense={dense}
      role="listbox"
      aria-label={label}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          const item = items[active]
          if (item) onSelect(getId(item))
          return
        }
        if (event.key === 'Escape' && clearable && selectedId) {
          event.preventDefault()
          onSelect(null)
          return
        }
        const next = nextRovingIndex(event, active, items.length, 'vertical')
        if (next === null) return
        event.preventDefault()
        setActiveIndex(next)
        focusById(getDomId(items[next]))
      }}
    >
      {items.map((item, index) => {
        const id = getId(item)
        const selected = id === selectedId
        return (
          <li key={id} role="presentation" className={styles.slot}>
            {renderBefore ? renderBefore(item, index) : null}
            <div
              id={getDomId(item)}
              role="option"
              aria-selected={selected}
              aria-label={getItemLabel(item)}
              tabIndex={index === tabStop ? 0 : -1}
              className={styles.option}
              onFocus={() => setActiveIndex(index)}
              onClick={() => {
                setActiveIndex(index)
                onSelect(id)
              }}
            >
              {renderItem(item, { selected })}
            </div>
          </li>
        )
      })}
    </ul>
  )
}
