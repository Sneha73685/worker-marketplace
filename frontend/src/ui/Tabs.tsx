import type { ReactNode } from 'react'
import { focusById, nextRovingIndex } from './roving'
import { tabId, tabPanelId } from './tabIds'
import styles from './Tabs.module.css'

export interface TabDef<T extends string> {
  value: T
  label: ReactNode
  /** Optional second line (e.g. an estimate) rendered under the label. */
  detail?: ReactNode
}

interface TabsProps<T extends string> {
  idBase: string
  label: string
  tabs: TabDef<T>[]
  value: T
  onChange: (value: T) => void
  /** 'strip' = compact underline tabs; 'cards' = taller tabs carrying a detail line. */
  variant?: 'strip' | 'cards'
}


/**
 * APG Tabs (automatic activation): one tab stop, ←/→ move and select,
 * Home/End jump, each tab `aria-controls` its TabPanel. Use with
 * <TabPanel idBase value> rendered once per tab (inactive ones hidden).
 */
export function Tabs<T extends string>({ idBase, label, tabs, value, onChange, variant = 'strip' }: TabsProps<T>) {
  const current = Math.max(0, tabs.findIndex((t) => t.value === value))
  return (
    <div
      className={styles.tablist}
      data-variant={variant}
      role="tablist"
      aria-label={label}
      onKeyDown={(event) => {
        const next = nextRovingIndex(event, current, tabs.length, 'horizontal')
        if (next === null) return
        event.preventDefault()
        onChange(tabs[next].value)
        focusById(tabId(idBase, tabs[next].value))
      }}
    >
      {tabs.map((tab) => {
        const selected = tab.value === value
        return (
          <button
            key={tab.value}
            id={tabId(idBase, tab.value)}
            type="button"
            role="tab"
            aria-selected={selected}
            aria-controls={tabPanelId(idBase, tab.value)}
            tabIndex={selected ? 0 : -1}
            className={styles.tab}
            onClick={() => onChange(tab.value)}
          >
            <span className={styles.label}>{tab.label}</span>
            {tab.detail ? <span className={styles.detail}>{tab.detail}</span> : null}
          </button>
        )
      })}
    </div>
  )
}

interface TabPanelProps {
  idBase: string
  value: string
  active: boolean
  children: ReactNode
}

export function TabPanel({ idBase, value, active, children }: TabPanelProps) {
  return (
    <div
      role="tabpanel"
      id={tabPanelId(idBase, value)}
      aria-labelledby={tabId(idBase, value)}
      hidden={!active}
      tabIndex={0}
      className={styles.panel}
    >
      {active ? children : null}
    </div>
  )
}
