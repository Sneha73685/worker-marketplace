import type { ReactNode } from 'react'
import { Tabs, TabPanel } from '../../ui/Tabs'
import { SOURCES } from './useSourceTab'
import type { DataSourceTab } from './useSourceTab'

const LIVE_LABEL = 'Live · M10 vs B0'
const FIXTURE_LABEL = 'Fixture · B0 vs B1'

export function SourceTabs({ idBase, stageLabel, value, onChange }: { idBase: string; stageLabel: string; value: DataSourceTab; onChange: (next: DataSourceTab) => void }) {
  return (
    <Tabs
      idBase={idBase}
      label={`${stageLabel} data source`}
      tabs={[
        { value: 'live', label: LIVE_LABEL },
        { value: 'fixture', label: FIXTURE_LABEL },
      ]}
      value={value}
      onChange={onChange}
    />
  )
}

/** Both tab panels, so every tab's aria-controls resolves; only the active one renders. */
export function SourcePanels({ idBase, value, children }: { idBase: string; value: DataSourceTab; children: ReactNode }) {
  return (
    <>
      {SOURCES.map((s) => (
        <TabPanel key={s} idBase={idBase} value={s} active={s === value}>
          {s === value ? children : null}
        </TabPanel>
      ))}
    </>
  )
}
