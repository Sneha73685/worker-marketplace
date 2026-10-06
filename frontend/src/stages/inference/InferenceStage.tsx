import { SourceTabs } from '../shared/SourceTabs'
import { useSourceTab } from '../shared/useSourceTab'
import { LiveInference } from './LiveInference'
import { FixtureInference } from './FixtureInference'

const TABS_ID = 'inference-source'

/**
 * 07 Inference — Live by default: the paired task-level bootstrap
 * comparison M10 − B0 of the live rank-1 evaluation, computed by
 * evaluation/significance.py (GET /api/inference), without a histogram. The
 * six-task B0/B1 fixture, with its bootstrap distribution, is a clearly
 * labeled secondary tab, shown only when chosen (or when a fixture task is
 * carried in).
 */
export function InferenceStage() {
  const [source, setSource] = useSourceTab()
  const tabs = <SourceTabs idBase={TABS_ID} stageLabel="Inference" value={source} onChange={setSource} />
  return source === 'live' ? <LiveInference tabs={tabs} tabsId={TABS_ID} /> : <FixtureInference tabs={tabs} tabsId={TABS_ID} />
}
