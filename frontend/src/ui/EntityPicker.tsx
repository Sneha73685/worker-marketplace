import { useEffect, useId, useMemo, useRef, useState } from 'react'
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from 'react'
import type { DataSourceKind } from '../lib/api'
import { SourceMarker } from './Provenance'
import styles from './EntityPicker.module.css'

export interface PickerOption {
  id: string
  /** Primary text (usually the mono ID). */
  label: string
  /** Secondary text: category · zone · urgency. */
  meta?: string
  /** Right-aligned quantity, e.g. "20 candidates". */
  aside?: string
  /** Extra text matched by the filter but not shown. */
  keywords?: string
}

export interface PickerGroup {
  id: string
  label: string
  source: DataSourceKind
  options: PickerOption[]
  /** Group-level status for a live list that is loading or failed. */
  status?: 'loading' | 'ready' | 'error'
  error?: string
  onRetry?: () => void
}

interface EntityPickerProps {
  /** Visible label, e.g. "Task". */
  label: string
  groups: PickerGroup[]
  value: string | null
  onChange: (id: string) => void
  placeholder?: string
  /** Rendered in the trigger when value doesn't match any option (e.g. a carried task). */
  valueFallback?: ReactNode
  /** Option labels are words (e.g. "Plumbing · Jayanagar"), not mono IDs. */
  plainLabels?: boolean
  /** Popup filter placeholder. */
  filterPlaceholder?: string
}

/**
 * APG combobox (filterable, list popup). The trigger is a button showing
 * the current selection; opening moves focus to a text input
 * (role="combobox") that filters a role="listbox" of role="option" rows
 * via aria-activedescendant. ↑/↓/Home/End move, Enter selects, Escape
 * closes and returns focus to the trigger. Options are grouped by data
 * source, so live and fixture entities are never mixed unlabeled.
 */
export function EntityPicker({
  label,
  groups,
  value,
  onChange,
  placeholder = 'Select…',
  valueFallback,
  plainLabels = false,
  filterPlaceholder = 'Filter by id, category, zone…',
}: EntityPickerProps) {
  const id = useId()
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [activeId, setActiveId] = useState<string | null>(null)
  const rootRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const selected = useMemo(() => {
    for (const g of groups) {
      const o = g.options.find((opt) => opt.id === value)
      if (o) return { option: o, group: g }
    }
    return null
  }, [groups, value])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return groups.map((g) => ({
      ...g,
      options: q ? g.options.filter((o) => `${o.label} ${o.meta ?? ''} ${o.keywords ?? ''}`.toLowerCase().includes(q)) : g.options,
    }))
  }, [groups, query])

  const flat = useMemo(() => filtered.flatMap((g) => g.options), [filtered])
  const optionDomId = (optionId: string) => `${id}-opt-${optionId}`

  useEffect(() => {
    if (!open) return
    function onDown(event: PointerEvent) {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', onDown)
    return () => document.removeEventListener('pointerdown', onDown)
  }, [open])

  useEffect(() => {
    if (open) {
      setActiveId(value && flat.some((o) => o.id === value) ? value : (flat[0]?.id ?? null))
      requestAnimationFrame(() => inputRef.current?.focus())
    }
    // only on open
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  // Filtering moves the active option to the first match.
  useEffect(() => {
    if (open && query) setActiveId(flat[0]?.id ?? null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query])

  useEffect(() => {
    if (activeId) document.getElementById(optionDomId(activeId))?.scrollIntoView({ block: 'nearest' })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeId])

  function close(restoreFocus: boolean) {
    setOpen(false)
    setQuery('')
    if (restoreFocus) requestAnimationFrame(() => triggerRef.current?.focus())
  }

  function choose(optionId: string) {
    onChange(optionId)
    close(true)
  }

  function onInputKeyDown(event: ReactKeyboardEvent<HTMLInputElement>) {
    const index = flat.findIndex((o) => o.id === activeId)
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setActiveId(flat[Math.min(flat.length - 1, index + 1)]?.id ?? null)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setActiveId(flat[Math.max(0, index - 1)]?.id ?? null)
    } else if (event.key === 'Home' && event.ctrlKey) {
      event.preventDefault()
      setActiveId(flat[0]?.id ?? null)
    } else if (event.key === 'End' && event.ctrlKey) {
      event.preventDefault()
      setActiveId(flat[flat.length - 1]?.id ?? null)
    } else if (event.key === 'Enter') {
      event.preventDefault()
      if (activeId) choose(activeId)
    } else if (event.key === 'Escape') {
      event.preventDefault()
      close(true)
    } else if (event.key === 'Tab') {
      close(false)
    }
  }

  const listId = `${id}-list`
  const resultCount = flat.length

  return (
    <div className={styles.wrap} ref={rootRef} data-plain={plainLabels}>
      <span className={styles.label} id={`${id}-label`}>
        {label}
      </span>
      <button
        ref={triggerRef}
        type="button"
        className={styles.trigger}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-labelledby={`${id}-label ${id}-value`}
        onClick={() => (open ? close(false) : setOpen(true))}
        onKeyDown={(event) => {
          if (event.key === 'ArrowDown' && !open) {
            event.preventDefault()
            setOpen(true)
          }
        }}
      >
        <span id={`${id}-value`} className={styles.value}>
          {selected ? (
            <>
              <SourceMarker kind={selected.group.source} label={selected.group.label} />
              <span className={styles.valueId}>{selected.option.label}</span>
              {selected.option.meta ? <span className={styles.valueMeta}>{selected.option.meta}</span> : null}
            </>
          ) : (
            (valueFallback ?? <span className={styles.placeholder}>{placeholder}</span>)
          )}
        </span>
        <svg className={styles.chevron} data-open={open} viewBox="0 0 10 6" width="10" height="6" aria-hidden="true">
          <path d="M1 1l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.4" />
        </svg>
      </button>

      {open ? (
        <div className={styles.popup}>
          <input
            ref={inputRef}
            className={styles.input}
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-controls={listId}
            aria-autocomplete="list"
            aria-activedescendant={activeId ? optionDomId(activeId) : undefined}
            aria-label={`Filter ${label.toLowerCase()} list`}
            placeholder={filterPlaceholder}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={onInputKeyDown}
          />
          <p className="visually-hidden" role="status" aria-live="polite">
            {resultCount} {resultCount === 1 ? 'result' : 'results'}
          </p>
          <div className={styles.scroller}>
            <div role="listbox" id={listId} aria-label={label} className={styles.listbox}>
              {filtered.map((group) => (
                <div role="group" aria-labelledby={`${id}-g-${group.id}`} key={group.id} className={styles.group}>
                  <div id={`${id}-g-${group.id}`} className={styles.groupLabel}>
                    <SourceMarker kind={group.source} />
                    <span>{group.label}</span>
                    <span className={styles.groupCount}>{group.status === 'ready' || !group.status ? group.options.length : ''}</span>
                  </div>
                  {group.options.map((option) => (
                    <div
                      key={option.id}
                      id={optionDomId(option.id)}
                      role="option"
                      aria-selected={option.id === value}
                      data-active={option.id === activeId}
                      className={styles.option}
                      onPointerMove={() => setActiveId(option.id)}
                      onClick={() => choose(option.id)}
                    >
                      <span className={styles.optionId}>{option.label}</span>
                      {option.meta ? <span className={styles.optionMeta}>{option.meta}</span> : null}
                      {option.aside ? <span className={styles.optionAside}>{option.aside}</span> : null}
                    </div>
                  ))}
                  {group.status === 'ready' && group.options.length === 0 ? <div className={styles.groupNote}>No matches.</div> : null}
                </div>
              ))}
            </div>
            {groups.map((group) =>
              group.status === 'loading' ? (
                <p key={`${group.id}-s`} className={styles.groupNote}>
                  Loading {group.label.toLowerCase()}…
                </p>
              ) : group.status === 'error' ? (
                <div key={`${group.id}-s`} className={styles.groupError}>
                  <span>
                    {group.label}: {group.error ?? 'could not load.'}
                  </span>
                  {group.onRetry ? (
                    <button type="button" className={styles.retry} onClick={group.onRetry}>
                      Retry
                    </button>
                  ) : null}
                </div>
              ) : null,
            )}
          </div>
        </div>
      ) : null}
    </div>
  )
}
