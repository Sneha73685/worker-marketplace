import { useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { focusById, nextRovingIndex } from './roving'
import { useOverflowFocusable } from '../lib/hooks/useOverflowFocusable'
import styles from './DataTable.module.css'

export interface Column<T> {
  key: string
  header: ReactNode
  /** Plain-text header for sort announcements (defaults to header when it is a string). */
  headerText?: string
  render: (row: T) => ReactNode
  /** 'num' = right-aligned mono tabular figures. */
  align?: 'text' | 'num'
  mono?: boolean
  /** Providing a sort value makes the column sortable. */
  sortValue?: (row: T) => number | string | null
  /** The entity/ID column: row header, sticky while scrolling sideways. */
  entity?: boolean
  /** Let a long header wrap (e.g. snake_case feature names at underscores). */
  wrapHeader?: boolean
}

export type RowState = 'default' | 'excluded' | 'undefined'

const AUTO_CAP_ROWS = 12
const AUTO_CAP_HEIGHT = 480

interface DataTableProps<T> {
  /** Visible caption — what the table contains and its scope. */
  caption: ReactNode
  captionHidden?: boolean
  columns: Column<T>[]
  rows: T[]
  getRowId: (row: T) => string
  /** Row selection linked to an Inspector. Omit for read-only tables. */
  selectedId?: string | null
  onSelect?: (id: string | null) => void
  rowState?: (row: T) => RowState
  initialSort?: { key: string; direction: 'ascending' | 'descending' }
  /** Cap the scroll height (sticky header stays visible). Tables longer
   * than AUTO_CAP_ROWS get a default cap so the sticky header has a scroll
   * context; shorter tables keep their natural height. */
  maxHeight?: number
  /** 'compact' = --space-2 cell padding (wide matrices). */
  density?: 'default' | 'compact'
  emptyMessage?: string
  idBase: string
  footer?: ReactNode
}

/**
 * The one table primitive. Native table semantics (caption, scoped column
 * headers, an entity row header), right-aligned tabular numerics, sortable
 * headers with aria-sort, sticky header, sticky entity column on narrow
 * screens. With `onSelect`, rows form ONE tab stop: ↑/↓ move, Enter
 * selects, Escape clears; the selected row carries aria-current.
 * Excluded/undefined rows keep their own visible state — callers put the
 * reason in a visible cell, never in an aria-label on the row.
 */
export function DataTable<T>({
  caption,
  captionHidden = false,
  columns,
  rows,
  getRowId,
  selectedId = null,
  onSelect,
  rowState,
  initialSort,
  maxHeight,
  emptyMessage = 'No rows.',
  idBase,
  footer,
  density = 'default',
}: DataTableProps<T>) {
  const cap = maxHeight ?? (rows.length > AUTO_CAP_ROWS ? AUTO_CAP_HEIGHT : undefined)
  const [sort, setSort] = useState(initialSort ?? null)
  const { ref: scrollRef, tabIndex: scrollTabIndex } = useOverflowFocusable<HTMLDivElement>()
  const [activeIndex, setActiveIndex] = useState(0)

  const sorted = useMemo(() => {
    if (!sort) return rows
    const column = columns.find((c) => c.key === sort.key)
    if (!column?.sortValue) return rows
    const factor = sort.direction === 'ascending' ? 1 : -1
    return [...rows].sort((a, b) => {
      const va = column.sortValue!(a)
      const vb = column.sortValue!(b)
      if (va === null && vb === null) return 0
      if (va === null) return 1 // nulls last, either direction
      if (vb === null) return -1
      if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * factor
      return String(va).localeCompare(String(vb)) * factor
    })
  }, [rows, columns, sort])

  const selectable = Boolean(onSelect)
  const selectedIndex = sorted.findIndex((r) => getRowId(r) === selectedId)
  // The tab stop follows an externally-made selection (chart click, URL),
  // adjusted during render rather than in an effect.
  const [seenSelected, setSeenSelected] = useState(selectedIndex)
  if (selectedIndex !== seenSelected) {
    setSeenSelected(selectedIndex)
    if (selectedIndex >= 0) setActiveIndex(selectedIndex)
  }
  const tabStop = Math.min(Math.max(0, activeIndex), Math.max(0, sorted.length - 1))
  const rowDomId = (row: T) => `${idBase}-row-${getRowId(row)}`

  function toggleSort(column: Column<T>) {
    setSort((prev) =>
      prev?.key === column.key
        ? { key: column.key, direction: prev.direction === 'ascending' ? 'descending' : 'ascending' }
        : { key: column.key, direction: column.align === 'num' ? 'descending' : 'ascending' },
    )
  }

  // The real <caption> stays for assistive tech; its visible twin sits
  // above the scroll area so a wide table can't scroll it out of view.
  return (
    <div className={styles.frame}>
      {captionHidden ? null : (
        <p className={styles.caption} aria-hidden="true">
          {caption}
        </p>
      )}
    <div
      ref={scrollRef}
      className={styles.scroll}
      style={cap ? { maxHeight: cap } : undefined}
      tabIndex={scrollTabIndex}
      role={scrollTabIndex === 0 ? 'region' : undefined}
      aria-labelledby={scrollTabIndex === 0 ? `${idBase}-caption` : undefined}
    >
      <table className={styles.table} data-selectable={selectable} data-density={density}>
        <caption id={`${idBase}-caption`} className="visually-hidden">
          {caption}
          {selectable ? <span className="visually-hidden"> Use the arrow keys to move between rows and Enter to inspect one.</span> : null}
        </caption>
        <thead>
          <tr>
            {columns.map((column) => {
              const active = sort?.key === column.key
              return (
                <th
                  key={column.key}
                  scope="col"
                  className={styles.th}
                  data-align={column.align ?? 'text'}
                  data-entity={column.entity}
                  data-wrap={column.wrapHeader}
                  aria-sort={column.sortValue ? (active ? sort!.direction : 'none') : undefined}
                >
                  {column.sortValue ? (
                    <button type="button" className={styles.sortButton} onClick={() => toggleSort(column)}>
                      {column.header}
                      <svg viewBox="0 0 8 10" width="8" height="10" aria-hidden="true" className={styles.sortGlyph} data-dir={active ? sort!.direction : 'none'}>
                        <path d="M4 1 7 4H1z" className={styles.up} />
                        <path d="M4 9 1 6h6z" className={styles.down} />
                      </svg>
                    </button>
                  ) : (
                    column.header
                  )}
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody
          onKeyDown={
            selectable
              ? (event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    const row = sorted[tabStop]
                    if (!row) return
                    event.preventDefault()
                    onSelect!(getRowId(row))
                    return
                  }
                  if (event.key === 'Escape' && selectedId) {
                    event.preventDefault()
                    onSelect!(null)
                    return
                  }
                  const next = nextRovingIndex(event, tabStop, sorted.length, 'vertical')
                  if (next === null) return
                  event.preventDefault()
                  setActiveIndex(next)
                  focusById(rowDomId(sorted[next]))
                }
              : undefined
          }
        >
          {sorted.length === 0 ? (
            <tr>
              <td colSpan={columns.length} className={styles.empty}>
                {emptyMessage}
              </td>
            </tr>
          ) : null}
          {sorted.map((row, index) => {
            const id = getRowId(row)
            const selected = id === selectedId
            const state = rowState?.(row) ?? 'default'
            return (
              <tr
                key={id}
                id={rowDomId(row)}
                className={styles.tr}
                data-state={state}
                data-selected={selected}
                aria-current={selected ? 'true' : undefined}
                tabIndex={selectable ? (index === tabStop ? 0 : -1) : undefined}
                onFocus={selectable ? () => setActiveIndex(index) : undefined}
                onClick={
                  selectable
                    ? () => {
                        setActiveIndex(index)
                        onSelect!(id)
                      }
                    : undefined
                }
              >
                {columns.map((column) => {
                  const Cell = column.entity ? 'th' : 'td'
                  return (
                    <Cell
                      key={column.key}
                      scope={column.entity ? 'row' : undefined}
                      className={styles.td}
                      data-align={column.align ?? 'text'}
                      data-mono={column.mono || column.align === 'num'}
                      data-entity={column.entity}
                    >
                      {column.render(row)}
                      {column.entity && selected ? <span className="visually-hidden"> (selected)</span> : null}
                    </Cell>
                  )
                })}
              </tr>
            )
          })}
        </tbody>
        {footer ? <tfoot>{footer}</tfoot> : null}
      </table>
    </div>
    </div>
  )
}
