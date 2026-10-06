import { SourceTabs } from '../shared/SourceTabs'
import { useSourceTab } from '../shared/useSourceTab'
import { LiveExposure } from './LiveExposure'
import { FixtureExposure } from './FixtureExposure'

const TABS_ID = 'exposure-source'

/**
 * 04 Exposure — Live by default: the live seed-301 world's actual logged
 * baseline_v1 exposure beside M10's (or B0's) counterfactual ranking of the
 * same task. The six-task B0/B1 fixture is a clearly labeled secondary tab,
 * shown only when chosen (or opened by a pre-milestone fixture-task link).
 */
export function ExposureStage() {
  const [source, setSource] = useSourceTab()
  const tabs = <SourceTabs idBase={TABS_ID} stageLabel="Exposure" value={source} onChange={setSource} />
  return source === 'live' ? <LiveExposure tabs={tabs} tabsId={TABS_ID} /> : <FixtureExposure tabs={tabs} tabsId={TABS_ID} />
}
