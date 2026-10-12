import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { AppShell } from '../shell/AppShell'
import { ALL_STAGES, CUSTOMER_REQUESTS, MARKETPLACE, WORKER_INBOX, WORKER_PROFILE } from './stages'
import { MarketplaceView } from '../marketplace/MarketplaceView'
import { CustomerRequestsView } from '../marketplace/CustomerRequestsView'
import { WorkerInboxView } from '../marketplace/WorkerInboxView'
import { WorkerProfileView } from '../marketplace/WorkerProfileView'
import { RequireRole } from '../marketplace/RequireRole'
import { SignInView } from '../marketplace/SignInView'
import { SIGN_IN_PATH } from '../marketplace/access'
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
        {/* Role guards choose what the browser shows and hand each page the
            signed-in account; they do not secure the marketplace API, whose
            business endpoints enforce the session themselves. Keyed by account, so a
            different account always gets a fresh page (no state carries over). */}
        <Route
          path={MARKETPLACE.path.slice(1)}
          element={
            <RequireRole role="customer" title="Worker Marketplace">
              {(account) => <MarketplaceView key={account.account.id} account={account} />}
            </RequireRole>
          }
        />
        <Route
          path={CUSTOMER_REQUESTS.path.slice(1)}
          element={
            <RequireRole role="customer" title="Your requests">
              {(account) => <CustomerRequestsView key={account.account.id} account={account} />}
            </RequireRole>
          }
        />
        <Route
          path={WORKER_INBOX.path.slice(1)}
          element={
            <RequireRole role="worker" title="Worker inbox">
              {(account) => <WorkerInboxView key={account.account.id} account={account} />}
            </RequireRole>
          }
        />
        <Route
          path={WORKER_PROFILE.path.slice(1)}
          element={
            <RequireRole role="worker" title="Your profile">
              {(account) => <WorkerProfileView key={account.account.id} account={account} />}
            </RequireRole>
          }
        />
        <Route path={SIGN_IN_PATH.slice(1)} element={<SignInView />} />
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
