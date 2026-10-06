import { SourceTabs } from '../shared/SourceTabs'
import { useSourceTab } from '../shared/useSourceTab'
import { LiveEvaluation } from './LiveEvaluation'
import { FixtureEvaluation } from './FixtureEvaluation'

const TABS_ID = 'evaluation-source'

/**
 * 06 Evaluation — Live by default: M10 and B0 evaluated as deterministic
 * rank-1 target policies over the live seed-301 world's test split by the
 * Python evaluator (GET /api/evaluation). The six-task B0/B1 fixture is a
 * clearly labeled secondary tab, shown only when chosen (or when a fixture
 * task is carried in).
 */
export function EvaluationStage() {
  const [source, setSource] = useSourceTab()
  const tabs = <SourceTabs idBase={TABS_ID} stageLabel="Evaluation" value={source} onChange={setSource} />
  return source === 'live' ? <LiveEvaluation tabs={tabs} tabsId={TABS_ID} /> : <FixtureEvaluation tabs={tabs} tabsId={TABS_ID} />
}
