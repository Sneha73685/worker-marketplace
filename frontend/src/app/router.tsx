import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { AppShell } from '../shell/AppShell'
import { ALL_STAGES, MARKETPLACE, WORKER_INBOX } from './stages'
import { MarketplaceView } from '../marketplace/MarketplaceView'
import { WorkerInboxView } from '../marketplace/WorkerInboxView'
import { BriefStage } from '../stages/brief/BriefStage'
import { WorldStage } from '../stages/world/WorldStage'
import { RankingStage } from '../stages/ranking/RankingStage'
import { CandidatesStage } from '../stages/candidates/CandidatesStage'
import { ExposureStage } from '../stages/exposure/ExposureStage'
import { BehaviorStage } from '../stages/behavior/BehaviorStage'
import { EvaluationStage } from '../stages/evaluation/EvaluationStage'
import { InferenceStage } from '../stages/inference/InferenceStage'
import { ExperimentsStage } from '../stages/experiments/ExperimentsStage'

/** Redirect that keeps the query string, so old shared links keep their selections. */
function LegacyRedirect({ to }: { to: string }) {
  const { search } = useLocation()
  return <Navigate to={`${to}${search}`} replace />
}

const STAGE_ELEMENT: Record<string, React.ReactElement> = {
  brief: <BriefStage />,
  world: <WorldStage />,
  candidates: <CandidatesStage />,
  ranking: <RankingStage />,
  exposure: <ExposureStage />,
  behavior: <BehaviorStage />,
  evaluation: <EvaluationStage />,
  inference: <InferenceStage />,
  experiments: <ExperimentsStage />,
}

export function AppRouter() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<LegacyRedirect to={MARKETPLACE.path} />} />
        <Route path={MARKETPLACE.path.slice(1)} element={<MarketplaceView />} />
        <Route path={WORKER_INBOX.path.slice(1)} element={<WorkerInboxView />} />
        {ALL_STAGES.map((stage) => (
          <Route key={stage.id} path={stage.path.slice(1)} element={STAGE_ELEMENT[stage.id]} />
        ))}
        {ALL_STAGES.flatMap((stage) =>
          stage.legacyPaths.map((legacy) => <Route key={legacy} path={legacy.slice(1)} element={<LegacyRedirect to={stage.path} />} />),
        )}
        <Route path="*" element={<Navigate to="/brief" replace />} />
      </Route>
    </Routes>
  )
}
