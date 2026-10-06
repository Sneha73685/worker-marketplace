import { SourceTabs } from '../shared/SourceTabs'
import { useSourceTab } from '../shared/useSourceTab'
import { LiveBehavior } from './LiveBehavior'
import { FixtureBehavior } from './FixtureBehavior'

const TABS_ID = 'behavior-source'

/**
 * 05 Behavior — Live by default: the observed outcomes the live seed-301
 * world logged for the workers baseline_v1 actually exposed on one task
 * (the same record Exposure shows). The six-task B0/B1 fixture is a clearly
 * labeled secondary tab, shown only when chosen.
 */
export function BehaviorStage() {
  const [source, setSource] = useSourceTab()
  const tabs = <SourceTabs idBase={TABS_ID} stageLabel="Behavior" value={source} onChange={setSource} />
  return source === 'live' ? <LiveBehavior tabs={tabs} tabsId={TABS_ID} /> : <FixtureBehavior tabs={tabs} tabsId={TABS_ID} />
}
