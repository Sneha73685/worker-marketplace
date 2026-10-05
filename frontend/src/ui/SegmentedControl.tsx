import { useId } from 'react'
import { focusById, nextRovingIndex } from './roving'
import styles from './SegmentedControl.module.css'

export interface SegmentedOption<T extends string> {
  value: T
  label: string
}

interface SegmentedControlProps<T extends string> {
  options: SegmentedOption<T>[]
  value: T
  onChange: (value: T) => void
  /** Visible label rendered before the group (also its accessible name). */
  label: string
  hideLabel?: boolean
}

/**
 * APG radio group: one tab stop, arrow keys move AND select, Home/End jump.
 * Visible label by default — a control in a context bar should say what it
 * controls.
 */
export function SegmentedControl<T extends string>({ options, value, onChange, label, hideLabel = false }: SegmentedControlProps<T>) {
  const id = useId()
  const labelId = `${id}-label`
  const current = Math.max(0, options.findIndex((o) => o.value === value))
  return (
    <div className={styles.wrap}>
      <span id={labelId} className={hideLabel ? 'visually-hidden' : styles.label}>
        {label}
      </span>
      <div
        className={styles.group}
        role="radiogroup"
        aria-labelledby={labelId}
        onKeyDown={(event) => {
          const next = nextRovingIndex(event, current, options.length, 'both')
          if (next === null) return
          event.preventDefault()
          onChange(options[next].value)
          focusById(`${id}-${options[next].value}`)
        }}
      >
        {options.map((option) => {
          const checked = option.value === value
          return (
            <button
              key={option.value}
              id={`${id}-${option.value}`}
              type="button"
              role="radio"
              aria-checked={checked}
              tabIndex={checked ? 0 : -1}
              className={styles.option}
              onClick={() => onChange(option.value)}
            >
              {option.label}
            </button>
          )
        })}
      </div>
    </div>
  )
}
