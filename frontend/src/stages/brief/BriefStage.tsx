import { Link } from 'react-router-dom'
import { StageFrame } from '../../shell/StageFrame'
import type { StageProvenance } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { STAGES } from '../../app/stages'
import { Panel } from '../../ui/Panel'
import { KeyValueList } from '../../ui/KeyValueList'
import { SourceMarker } from '../../ui/Provenance'
import { ErrorState, LoadingState } from '../../ui/StateViews'
import { StatusMarker } from '../../ui/StatusMarker'
import { useResource } from '../../lib/hooks/useResource'
import { loadLiveWorld, loadModelLineage, loadResearchRecord, M10_HISTORY_FEATURES, PRIMARY_MODEL } from '../../lib/api'
import { liveProvenance } from '../../lib/derive/provenance'
import { useMarketplaceHref } from '../../state/useMarketplaceHref'
import styles from './Brief.module.css'

const SOURCE_TEXT = { live: 'Live · demo/app.py', fixture: 'Fixture · B0/B1', mixed: 'Live + fixture' } as const

/**
 * 00 Brief — orients a reviewer: what the system investigates, the causal
 * chain as an index, the primary recommender, the live world, the model
 * lineage and the (static, README-derived) research record. It does not
 * repeat the navigation or carry a status checklist.
 */
export function BriefStage() {
  const world = useResource(loadLiveWorld, [])
  const marketplaceHref = useMarketplaceHref()
  // Static, synchronous fixtures (README-derived) — read directly.
  const lineage = loadModelLineage().data ?? { lineage: [], superseded: [] }
  const record = loadResearchRecord().data ?? { entries: [], status: [] }
  const features = world.data?.featureNames ?? [...M10_HISTORY_FEATURES]

  const provenance: StageProvenance[] = [
    {
      kind: liveProvenance(world.status),
      source: 'demo/app.py',
      fields: world.data ? [{ key: 'World', value: world.data.worldId }, { key: 'Seed', value: String(world.data.worldSeed) }] : [],
      note: world.status === 'error' ? 'live world unavailable' : undefined,
    },
    { kind: 'fixture', source: 'README.md', note: 'lineage and research record, restated' },
  ]

  return (
    <StageFrame
      stageId="brief"
      provenance={provenance}
      context={
        <ContextGroup>
          <ContextFact label="Primary recommender" value={PRIMARY_MODEL.name} />
          <ContextFact label="Live stages" value={STAGES.filter((s) => s.source === 'live').map((s) => s.label).join(', ')} mono={false} />
          <ContextFact label="Fixture stages (B0/B1)" value={STAGES.filter((s) => s.source === 'fixture').map((s) => s.label).join(', ')} mono={false} />
        </ContextGroup>
      }
    >
      <Workbench
        instrument={
          <Panel
            emphasis="primary"
            title="The research chain"
            description="A ranking decision becomes exposure; exposure meets stochastic customer behavior; logged behavior is what evaluation and inference can work with."
          >
            <ol className={styles.chain}>
              {STAGES.map((stage) => (
                <li key={stage.id} className={styles.step}>
                  <Link to={stage.path} className={styles.link}>
                    <span className={styles.index}>{stage.index}</span>
                    <span className={styles.body}>
                      <span className={styles.label}>{stage.label}</span>
                      <span className={styles.question}>{stage.question}</span>
                      <span className={styles.instrument}>{stage.instrument}</span>
                    </span>
                    <span className={styles.meta}>
                      <span className={styles.source}>
                        <SourceMarker kind={stage.source === 'mixed' ? 'live' : stage.source} />
                        {SOURCE_TEXT[stage.source]}
                      </span>
                      <span className={styles.ref}>{stage.backendRef}</span>
                    </span>
                  </Link>
                </li>
              ))}
            </ol>
          </Panel>
        }
        inspector={
          <aside className={styles.side} aria-label="Primary recommender">
            <Panel title="See it as a customer">
              <p className={styles.modelSummary}>
                The Marketplace is the customer view: a customer describes the job they need done, the request is matched to the closest simulated request, and the
                live recommendations appear as worker cards. Each card links back here to inspect the recommendation.
              </p>
              <Link className="context-link" to={marketplaceHref}>
                Open the Marketplace →
              </Link>
            </Panel>
            <Panel title="Primary recommender">
              <p className={styles.modelName}>{PRIMARY_MODEL.name}</p>
              <p className={styles.modelSummary}>
                {PRIMARY_MODEL.featureSummary}. <span className="num">{PRIMARY_MODEL.sourceRef}</span>
              </p>
              <h3 className={styles.h3}>
                Features ({features.length}){world.data ? ` · ${world.data.featureSet}` : ''}
              </h3>
              <ol className={styles.features}>
                {features.map((f) => (
                  <li key={f}>{f}</li>
                ))}
              </ol>
              <p className={styles.caveat}>A statement about implementation progression and evaluation history — not a claim that it is universally optimal (README).</p>
              <Link className="context-link" to="/ranking">
                See it rank a live pool → Ranking
              </Link>
            </Panel>
            <Panel title="Live world" source={liveProvenance(world.status)}>
              {world.status === 'loading' ? (
                <LoadingState label="Loading GET /api/world…" minHeight={120} />
              ) : world.status === 'error' ? (
                <ErrorState title="The live world is unavailable." message={world.error} onRetry={world.retry} minHeight={120} />
              ) : world.data ? (
                <KeyValueList
                  items={[
                    { key: 'world_id', value: world.data.worldId, mono: true },
                    { key: 'world_seed', value: String(world.data.worldSeed), mono: true },
                    { key: 'workers / customers / tasks', value: `${world.data.nWorkers} / ${world.data.nCustomers} / ${world.data.nTasks}`, mono: true },
                    { key: 'window_days', value: String(world.data.windowDays), mono: true },
                    { key: 'exposure_top_n', value: String(world.data.exposureTopN), mono: true },
                    { key: 'capacity_enabled', value: String(world.data.capacityEnabled), mono: true },
                  ]}
                />
              ) : null}
            </Panel>
          </aside>
        }
      >
        <Span cols={6}>
          <Panel title="Model lineage">
            <ol className={styles.lineage}>
              {lineage.lineage.map((m) => (
                <li key={m.modelId} className={styles.lineageStep} data-primary={m.role === 'primary'}>
                  <div className={styles.lineageHead}>
                    <span className={styles.lineageName}>{m.name}</span>
                    <StatusMarker status={m.lifecycle} label={m.role === 'primary' ? 'Implemented · primary' : m.role === 'baseline' ? 'Implemented · baseline' : undefined} />
                  </div>
                  <p className={styles.lineageText}>
                    {m.featureCount ? <span className="num">{m.featureCount} features · </span> : null}
                    {m.featureSummary}
                  </p>
                  <span className={styles.ref}>{m.sourceRef}</span>
                </li>
              ))}
            </ol>
            <div className={styles.superseded}>
              <StatusMarker status="superseded" />
              <p className={styles.lineageText}>
                {lineage.superseded.map((m) => m.sourceRef).join(', ')} — deferred stubs for canonical-architecture.md’s original M2/M3/M4 ladder, which the project’s actual progression (M8–M24) superseded rather than pursued.
              </p>
            </div>
          </Panel>
        </Span>
        <Span cols={6}>
          <Panel title="Research record" source="fixture" description="Static restatement of the README. The evidence lives in runs/; nothing here is loaded from report files.">
            <ol className={styles.record}>
              {record.entries.map((e) => (
                <li key={e.id} className={styles.recordItem}>
                  <div className={styles.lineageHead}>
                    <span className={styles.recordMilestone}>{e.milestones}</span>
                    <span className={styles.lineageName}>{e.title}</span>
                    <span className={styles.recordStatus}>
                      {e.kind} · {e.status}
                    </span>
                  </div>
                  <p className={styles.lineageText}>{e.summary}</p>
                  <p className={styles.limits}>{e.limits}</p>
                  <span className={styles.ref}>{e.artifacts}</span>
                </li>
              ))}
            </ol>
            <h3 className={styles.h3}>Project status (README)</h3>
            <ul className={styles.status}>
              {record.status.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </Panel>
        </Span>
      </Workbench>
    </StageFrame>
  )
}
