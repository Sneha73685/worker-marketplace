import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './Layout'
import { OverviewPage } from '../pages/overview/OverviewPage'
import { WorldPage } from '../pages/world/WorldPage'
import { RankingLabPage } from '../pages/ranking-lab/RankingLabPage'
import { ExposureObservatoryPage } from '../pages/exposure-observatory/ExposureObservatoryPage'
import { BehaviorLabPage } from '../pages/behavior-lab/BehaviorLabPage'
import { PolicyEvaluationPage } from '../pages/policy-evaluation/PolicyEvaluationPage'
import { StatisticalInferencePage } from '../pages/statistical-inference/StatisticalInferencePage'
import { ExperimentLabPage } from '../pages/experiment-lab/ExperimentLabPage'

export function AppRouter() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Navigate to="/overview" replace />} />
        <Route path="overview" element={<OverviewPage />} />
        <Route path="world" element={<WorldPage />} />
        <Route path="ranking-lab" element={<RankingLabPage />} />
        <Route path="exposure-observatory" element={<ExposureObservatoryPage />} />
        <Route path="behavior-lab" element={<BehaviorLabPage />} />
        <Route path="policy-evaluation" element={<PolicyEvaluationPage />} />
        <Route path="statistical-inference" element={<StatisticalInferencePage />} />
        <Route path="experiment-lab" element={<ExperimentLabPage />} />
        <Route path="*" element={<Navigate to="/overview" replace />} />
      </Route>
    </Routes>
  )
}
