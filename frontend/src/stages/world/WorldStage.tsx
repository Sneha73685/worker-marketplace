import { useId, useMemo } from 'react'
import { Link } from 'react-router-dom'
import { StageFrame } from '../../shell/StageFrame'
import type { StageProvenance } from '../../shell/StageFrame'
import { Workbench, Span } from '../../shell/Workbench'
import { ContextFact, ContextGroup } from '../../shell/ContextControls'
import { Panel } from '../../ui/Panel'
import { Inspector, InspectorSection } from '../../ui/Inspector'
import { KeyValueList } from '../../ui/KeyValueList'
import { DataTable } from '../../ui/DataTable'
import type { Column } from '../../ui/DataTable'
import { ChartTableToggle } from '../../ui/ChartTableToggle'
import { ErrorState, LoadingState } from '../../ui/StateViews'
import { Term } from '../../ui/Term'
import { CountBars } from '../../instruments/CountBars'
import type { CountRow } from '../../instruments/CountBars'
import { useResource } from '../../lib/hooks/useResource'
import { loadLiveWorkers, loadLiveWorld } from '../../lib/api'
import { dateTime, fixed, rupees, shortDate } from '../../lib/format'
import { categoryLabel, zoneName } from '../../lib/derive'
import type { LiveWorker } from '../../lib/types'
import { useStageParams, stringParam } from '../../state/useStageParams'
import { useReference } from '../shared/useReference'
import { liveProvenance } from '../../lib/derive/provenance'
import styles from './World.module.css'

const PARAMS = { worker: stringParam, q: stringParam, zone: stringParam, category: stringParam }

/**
 * 01 World — the live demo world's identity and its full observable worker
 * population (GET /api/world, GET /api/workers). No hidden state, no map:
 * zones are hand-picked centroids compared by haversine distance.
 */
export function WorldStage() {
  const [params, setParams] = useStageParams(PARAMS)
  const { zones, categories } = useReference()
  const world = useResource(loadLiveWorld, [])
  const workers = useResource(loadLiveWorkers, [])
  const searchId = useId()

  const all = useMemo(() => workers.data ?? [], [workers.data])
  const q = (params.q ?? '').trim().toLowerCase()
  const filtered = useMemo(
    () =>
      all.filter(
        (w) =>
          (!params.zone || w.zoneId === params.zone) &&
          (!params.category || w.declaredCategory === params.category) &&
          (!q || w.workerId.includes(q) || w.declaredSubskillTags.some((t) => t.includes(q))),
      ),
    [all, params.zone, params.category, q],
  )
  const selected = all.find((w) => w.workerId === params.worker) ?? null

  const zoneRows: CountRow[] = useMemo(() => {
    const ids = [...new Set(all.map((w) => w.zoneId))]
    return ids
      .map((id) => ({ id, label: zoneName(zones, id), meta: zones.find((z) => z.zoneId === id)?.densityTier, count: all.filter((w) => w.zoneId === id).length }))
      .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label))
  }, [all, zones])
  const categoryRows: CountRow[] = useMemo(
    () =>
      categories
        .map((c) => ({ id: c.categoryId, label: c.label, count: all.filter((w) => w.declaredCategory === c.categoryId).length }))
        .sort((a, b) => b.count - a.count),
    [all, categories],
  )

  const columns: Column<LiveWorker>[] = [
    { key: 'worker', header: 'Worker', entity: true, render: (w) => w.workerId, sortValue: (w) => w.workerId },
    { key: 'zone', header: 'Zone', render: (w) => zoneName(zones, w.zoneId), sortValue: (w) => w.zoneId },
    { key: 'category', header: 'Declared category', render: (w) => categoryLabel(categories, w.declaredCategory) ?? '—', sortValue: (w) => w.declaredCategory ?? '' },
    { key: 'years', header: 'Experience (yrs)', align: 'num', render: (w) => w.yearsExperience, sortValue: (w) => w.yearsExperience },
    { key: 'price', header: 'Declared price', align: 'num', render: (w) => rupees(w.declaredPrice), sortValue: (w) => w.declaredPrice },
    { key: 'radius', header: 'Radius (km)', align: 'num', render: (w) => fixed(w.serviceRadiusKm, 1), sortValue: (w) => w.serviceRadiusKm },
    { key: 'verified', header: 'Verified', render: (w) => (w.verificationFlag ? 'yes' : 'no'), sortValue: (w) => (w.verificationFlag ? 1 : 0) },
    { key: 'joined', header: 'Joined', mono: true, render: (w) => shortDate(w.joinedAt), sortValue: (w) => w.joinedAt },
  ]

  const provenance: StageProvenance[] = [
    {
      kind: liveProvenance(world.status),
      source: 'demo/app.py',
      fields: world.data ? [{ key: 'World', value: world.data.worldId }, { key: 'Seed', value: String(world.data.worldSeed) }] : [],
      note: world.status === 'error' ? world.error : undefined,
    },
  ]

  const w = world.data
  const identity = w
    ? [
        { key: 'world_id', value: w.worldId, mono: true, hint: 'content-addressed: sha256 of seed, world config, taxonomy and zones' },
        { key: 'world_seed', value: String(w.worldSeed), mono: true, hint: 'first of the project’s canonical seeds 301–320' },
        { key: 'n_workers', value: String(w.nWorkers), mono: true },
        { key: 'n_customers', value: String(w.nCustomers), mono: true },
        { key: 'n_tasks', value: String(w.nTasks), mono: true },
        { key: 'window_days', value: String(w.windowDays), mono: true },
        { key: 'detour_factor', value: String(w.detourFactor), mono: true },
        { key: 'exposure_top_n', value: String(w.exposureTopN), mono: true },
        { key: 'baseline_policy_epsilon', value: String(w.baselinePolicyEpsilon), mono: true, hint: <><Term term="ε" /> of the baseline_v1 logging policy</> },
        { key: 'capacity_enabled', value: String(w.capacityEnabled), mono: true, hint: 'control world config — worker capacity disabled' },
        { key: 'model_type', value: w.modelType, mono: true },
        { key: 'feature_set', value: `${w.featureSet} (${w.featureNames.length} features)`, mono: true },
      ]
    : []

  return (
    <StageFrame
      stageId="world"
      provenance={provenance}
      context={
        <ContextGroup>
          {w ? (
            <>
              <ContextFact label="Workers" value={w.nWorkers} />
              <ContextFact label="Customers" value={w.nCustomers} />
              <ContextFact label="Tasks" value={w.nTasks} />
              <ContextFact label="Window" value={`${w.windowDays} d`} />
            </>
          ) : null}
          <Link className="context-link" to="/candidates">
            Which workers are eligible for each task? → Candidates
          </Link>
        </ContextGroup>
      }
    >
      <Workbench
        instrument={
          <>
            <Panel emphasis="primary" title="World identity">
              {world.status === 'loading' ? (
                <LoadingState label="Loading the live world identity…" minHeight={200} />
              ) : world.status === 'error' ? (
                <ErrorState title="The live world could not be loaded." message={world.error} onRetry={world.retry} minHeight={200} />
              ) : (
                <KeyValueList columns={2} label="World identity" items={identity} />
              )}
            </Panel>
            <Panel
              title={`Workers (${filtered.length}${filtered.length !== all.length ? ` of ${all.length}` : ''})`}
              description="Declared, observable fields only — never hidden competence or reliability."
            >
              <div className={styles.filters} role="search" aria-label="Filter workers">
                <label className={styles.field} htmlFor={searchId}>
                  <span>Search</span>
                  <input
                    id={searchId}
                    type="search"
                    className={styles.input}
                    placeholder="worker id or sub-skill tag"
                    value={params.q ?? ''}
                    onChange={(e) => setParams({ q: e.target.value || null }, { replace: true })}
                  />
                </label>
                <label className={styles.field}>
                  <span>Zone</span>
                  <select className={styles.input} value={params.zone ?? ''} onChange={(e) => setParams({ zone: e.target.value || null }, { replace: true })}>
                    <option value="">All zones</option>
                    {zoneRows.map((z) => (
                      <option key={z.id} value={z.id}>
                        {z.label} ({z.count})
                      </option>
                    ))}
                  </select>
                </label>
                <label className={styles.field}>
                  <span>Category</span>
                  <select className={styles.input} value={params.category ?? ''} onChange={(e) => setParams({ category: e.target.value || null }, { replace: true })}>
                    <option value="">All categories</option>
                    {categoryRows.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.label} ({c.count})
                      </option>
                    ))}
                  </select>
                </label>
                <p className="visually-hidden" role="status" aria-live="polite">
                  {workers.status === 'ready' ? `${filtered.length} workers shown` : ''}
                </p>
              </div>
              {workers.status === 'loading' ? (
                <LoadingState label="Loading the worker population…" />
              ) : workers.status === 'error' ? (
                <ErrorState title="The worker population could not be loaded." message={workers.error} onRetry={workers.retry} />
              ) : (
                <DataTable
                  idBase="workers"
                  caption="Live workers with their declared, observable attributes."
                  captionHidden
                  columns={columns}
                  rows={filtered}
                  getRowId={(x) => x.workerId}
                  selectedId={params.worker}
                  onSelect={(worker) => setParams({ worker }, { replace: true })}
                  initialSort={{ key: 'worker', direction: 'ascending' }}
                  maxHeight={560}
                  emptyMessage="No worker matches these filters."
                />
              )}
            </Panel>
          </>
        }
        inspector={
          <Inspector
            label="Worker inspector"
            open={selected !== null}
            onClose={() => setParams({ worker: null }, { replace: true })}
            selectionKey={selected?.workerId}
            title={selected?.workerId}
            subtitle={selected ? `${zoneName(zones, selected.zoneId)} · ${categoryLabel(categories, selected.declaredCategory) ?? 'no declared category'}` : undefined}
            announcement={selected ? `Inspecting ${selected.workerId}` : undefined}
            empty={<p>Select a worker in the table to see its full declared profile.</p>}
          >
            {selected ? (
              <>
                <InspectorSection title="Declared profile">
                  <KeyValueList
                    items={[
                      { key: 'Zone', value: `${zoneName(zones, selected.zoneId)} (${selected.zoneId})` },
                      { key: 'Density tier', value: zones.find((z) => z.zoneId === selected.zoneId)?.densityTier ?? '—', hint: 'from config/zones.yaml' },
                      { key: 'Service radius', value: `${fixed(selected.serviceRadiusKm, 2)} km`, mono: true },
                      { key: 'Years experience', value: String(selected.yearsExperience), mono: true },
                      { key: 'Declared price', value: rupees(selected.declaredPrice) },
                      { key: 'Verified', value: selected.verificationFlag ? 'yes' : 'no' },
                      { key: 'Joined', value: dateTime(selected.joinedAt), mono: true },
                    ]}
                  />
                </InspectorSection>
                <InspectorSection title={`Declared sub-skill tags (${selected.declaredSubskillTags.length})`}>
                  <ul className={styles.tags}>
                    {selected.declaredSubskillTags.map((t) => (
                      <li key={t}>{t}</li>
                    ))}
                  </ul>
                </InspectorSection>
                <InspectorSection title="Bio text">
                  <p className={styles.bio}>{selected.bioText}</p>
                </InspectorSection>
              </>
            ) : null}
          </Inspector>
        }
      >
        <Span cols={6}>
          <Panel title="Workers by zone" description="Density tier from config/zones.yaml.">
            <ChartTableToggle
              label="Workers by zone"
              chartLabel="Bars"
              chart={<CountBars rows={zoneRows} label="Workers by zone" total={all.length} />}
              table={
                <DataTable
                  idBase="zone-counts"
                  caption="Workers per zone."
                  columns={[
                    { key: 'zone', header: 'Zone', entity: true, render: (r: CountRow) => r.label, sortValue: (r: CountRow) => r.label },
                    { key: 'tier', header: 'Density tier', render: (r: CountRow) => r.meta ?? '—' },
                    { key: 'count', header: 'Workers', align: 'num', render: (r: CountRow) => r.count, sortValue: (r: CountRow) => r.count },
                  ]}
                  rows={zoneRows}
                  getRowId={(r) => r.id}
                />
              }
            />
          </Panel>
        </Span>
        <Span cols={6}>
          <Panel title="Workers by declared category">
            <ChartTableToggle
              label="Workers by category"
              chartLabel="Bars"
              chart={<CountBars rows={categoryRows} label="Workers by declared category" total={all.length} />}
              table={
                <DataTable
                  idBase="category-counts"
                  caption="Workers per declared category."
                  columns={[
                    { key: 'category', header: 'Category', entity: true, render: (r: CountRow) => r.label, sortValue: (r: CountRow) => r.label },
                    { key: 'id', header: 'category_id', mono: true, render: (r: CountRow) => r.id },
                    { key: 'count', header: 'Workers', align: 'num', render: (r: CountRow) => r.count, sortValue: (r: CountRow) => r.count },
                  ]}
                  rows={categoryRows}
                  getRowId={(r) => r.id}
                />
              }
            />
          </Panel>
        </Span>
      </Workbench>
    </StageFrame>
  )
}
