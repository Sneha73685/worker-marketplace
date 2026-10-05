import { useState } from 'react'
import type { ReactNode } from 'react'
import { SegmentedControl } from './SegmentedControl'
import styles from './ChartTableToggle.module.css'

type View = 'chart' | 'table'

/**
 * Every instrument gets a table view. The chart remains the default; the
 * table is the accessible, exact-value representation of the same data.
 */
export function ChartTableToggle({ label, chart, table, chartLabel = 'Chart' }: { label: string; chart: ReactNode; table: ReactNode; chartLabel?: string }) {
  const [view, setView] = useState<View>('chart')
  return (
    <div className={styles.wrap}>
      <div className={styles.bar}>
        <SegmentedControl
          label={`${label} view`}
          hideLabel
          options={[
            { value: 'chart', label: chartLabel },
            { value: 'table', label: 'Table' },
          ]}
          value={view}
          onChange={setView}
        />
      </div>
      {view === 'chart' ? chart : table}
    </div>
  )
}
