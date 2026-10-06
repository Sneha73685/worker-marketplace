# `lib/api`

The **only** boundary between UI code (`stages/`, `ui/`, `instruments/`,
`shell/`) and data. UI code imports from `lib/api` (the index) only —
never from `lib/mock-data/` and never from a sibling module here.

## One envelope for live and fixture data

Every loader returns a `Resource<T>`:

```ts
{ data, source: 'live' | 'fixture' | 'unavailable', meta: { worldId?, seed?, endpoint?, note? }, status, error? }
```

- **Fixture loaders** (`fixtures.ts`, `loadFixtureRanking*`) resolve
  synchronously and label where the fixture was authored.
- **Live loaders** (`live.ts`, `loadLiveRankingTask`) call `demo/app.py`
  through `resource.ts`'s `liveGet`. A failure becomes a failed Resource
  carrying the backend's own message; **fixture data is never substituted
  for live data.** Successful live reads are cached for the session (the
  backend is read-only over one fixed world); failures are never cached.
- `lib/hooks/useResource` renders both through one path, with
  cancellation (AbortController per run) and `retry()`.

## Live routes used (no others exist)

| Route | Loader |
|---|---|
| `GET /health` | `loadHealth` |
| `GET /api/world` | `loadLiveWorld` |
| `GET /api/workers` | `loadLiveWorkers` |
| `GET /api/tasks` | `loadLiveTasks` |
| `GET /api/ranking/<task_id>` | `loadLiveRankingTask` |
| `GET /api/exposure/<task_id>` | `loadLiveExposureTask` (+ `liveExposureTask` / `liveBehaviorTask` reshape it into the Exposure/Behavior shapes) |
| `GET /api/evaluation?reward=…` | `loadLiveEvaluation` (field mapping only — every IPS/SNIPS value is the Python evaluator's; no estimator arithmetic here) |
| `GET /api/inference?reward=…` | `loadLiveInference` (field mapping only — every Δ, interval, SE and pairing value is evaluation/significance.py's; no bootstrap arithmetic or negation here). Both live readers share `liveShape.ts`'s validators |

The base URL is `import.meta.env.VITE_DEMO_API_BASE` (see `frontend/.env`);
it is never hard-coded in a module.

## Fixtures

`lib/mock-data/` holds the authored B0/B1 fixtures (each file's docstring
states exactly what is real and what is illustrative), static copies of
committed config (`zones.ts` ← `config/zones.yaml`, `taxonomy.ts`), the
model lineage (`models.ts`, from the README) and the static,
README-derived research record (`researchRecord.ts`). Pure derivations
exported here (`computeExposureDiagnostics`, `computeFunnelDiagnostics`,
…) only aggregate already-loaded records; they never re-derive a
propensity or re-run a policy.
