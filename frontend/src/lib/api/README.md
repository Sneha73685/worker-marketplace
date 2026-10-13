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

## Real marketplace routes (`marketplace.ts`)

The customer Marketplace (`/marketplace`) works on real records in
`marketplace.db`, not the simulated world. These calls are plain async
functions (not `Resource` loaders — they create records) and throw
`MarketplaceApiError` carrying the backend's own `message` and `error` code.

| Route | Function |
|---|---|
| `POST /api/marketplace/service-requests` | `createServiceRequest` (idempotent; new keys are version-4 UUIDs from `crypto.randomUUID`) |
| `GET /api/marketplace/service-requests/<id>` | `getServiceRequest` |
| `POST /api/marketplace/service-requests/<id>/recommendations` | `generateRecommendations` (stores a new set) |
| `GET /api/marketplace/service-requests/<id>/recommendations` | `getLatestRecommendations` (never re-ranks) |
| `POST /api/marketplace/service-requests/<id>/request-worker` | `requestWorker` (409 `worker_not_requestable` for a worker who cannot sign in; 429 `worker_request_cooldown` / `daily_worker_request_limit`) |
| `POST /api/marketplace/service-requests/<id>/cancel` | `cancelServiceRequest` (OPEN, REQUESTED or ACCEPTED; otherwise 409 `request_not_cancellable`) |
| `GET /api/marketplace/customers/<id>/service-requests` | `listCustomerServiceRequests` (the signed-in customer's own requests, newest first; a response for another customer is refused) |
| `GET /api/marketplace/workers/<id>` | `getWorkerProfile` (the signed-in worker's own full profile, phone included; exactly the backend's fields) |
| `PATCH /api/marketplace/workers/<id>` | `updateWorkerProfile` (only `WorkerProfileChanges` fields — never `skills`, `id`, `created_at` or `verification_status`; a `phone` change is the profile's, not the login phone) |
| `GET /api/marketplace/workers/<id>/service-requests` | `getWorkerInbox` (REQUESTED + ACCEPTED only) |
| `POST /api/marketplace/service-requests/<id>/accept` | `acceptServiceRequest` (REQUESTED → ACCEPTED; a required `shareContact` answer, sent as `share_contact`) |
| `GET /api/marketplace/service-requests/<id>/assignment` | `getServiceRequestAssignment` (the customer's assigned worker; contact phone only when shared) |
| `GET /api/marketplace/workers/<id>/service-requests/<request_id>/customer` | `getAcceptedJobCustomer` (the customer's name for the worker's own accepted, consented job) |
| `GET /api/marketplace/workers/<id>/jobs` | `getWorkerJobHistory` (completed, and cancelled-while-assigned, jobs; no customer fields) |
| `POST /api/marketplace/service-requests/<id>/decline` | `declineServiceRequest` (REQUESTED → OPEN) |
| `POST /api/marketplace/service-requests/<id>/complete` | `completeServiceRequest` (ACCEPTED → COMPLETED) |
| `POST /api/marketplace/auth/signup` | `signUp` (a new customer or worker account and its profile, signed in) |
| `POST /api/marketplace/auth/login` | `signIn` (401 `invalid_credentials` for any failed sign-in) |
| `POST /api/marketplace/auth/logout` | `signOut` (`{}` in, `{"signed_out": true}` out; idempotent) |
| `GET /api/marketplace/auth/me` | `getCurrentAccount` (`null` only for 401 `not_authenticated`; any other failure throws) |

The worker endpoints need the signed-in worker's session. The worker
actions send `{"worker_id": …}`, which must be the session's own worker
profile ID (else 403 `worker_mismatch`); a request not assigned to the
signed-in worker is 404 `service_request_not_found` (whatever its status),
and an assigned request in the wrong state is 409 `invalid_request_state`.
Another worker's inbox is 404 `worker_not_found`. The Worker Inbox page
(`/marketplace/worker-inbox`) sends only the signed-in worker's own profile
ID (`marketplace/workerInbox.ts`) and, after a refused action, only reloads
its inbox: it never reads a single request (that endpoint is the
customer's).

They are **same-origin** (`/api/marketplace/…`): `vite.config.ts` proxies
that prefix to `VITE_DEMO_API_BASE` for `npm run dev` and `npm run
preview`. The backend sends no CORS headers for `/api/marketplace`, and
the dev and preview servers run with Vite's CORS disabled (`cors: false`),
so pages on other origins — other localhost ports included — cannot read
marketplace responses. Cancel and recommendation generation also refuse
non-JSON browser requests (415; see `docs/marketplace.md`). None of this
is authentication: the backend authorizes the customer and worker
endpoints itself (each account's own records only). Request bodies are
never logged, here or by the backend.

There is no client for `POST /api/marketplace/customers`: it is a
development-only backend route (404 unless `MARKETPLACE_DEV_ENDPOINTS=1`),
and customers are created by `signUp`. Quotas and rate limits answer 409
`too_many_open_requests` or 429 (`daily_request_limit`,
`recommendation_cooldown`, `daily_recommendation_limit`,
`too_many_attempts`, …) with a `Retry-After` header, and an exhausted
password-hashing capacity 503 `server_busy`; each arrives as a
`MarketplaceApiError` with the backend's message (`docs/marketplace.md`,
"Abuse controls").

**Accounts.** The session is the backend's `mp_session` cookie, set
HttpOnly by `signUp`/`signIn` and cleared by `signOut`: JavaScript never
sees, stores or passes the token. Every marketplace request is sent with
`credentials: 'same-origin'`, so the cookie only ever goes to the
same-origin `/api/marketplace` proxy. The four account functions return
`SignedInAccount` — `{ role, account: {id, role, phoneVerified, createdAt},
profile }`, the profile's shape decided by the role — and refuse any
response that is not exactly the documented shape (an unknown role, a
missing or extra field such as a phone), so nothing unexpected reaches
session state. The customer and worker business routes above need the
signed-in account's session of the matching role and act only on that
account's own records.

## Fixtures

`lib/mock-data/` holds the authored B0/B1 fixtures (each file's docstring
states exactly what is real and what is illustrative), static copies of
committed config (`zones.ts` ← `config/zones.yaml`, `taxonomy.ts`), the
model lineage (`models.ts`, from the README) and the static,
README-derived research record (`researchRecord.ts`). Pure derivations
exported here (`computeExposureDiagnostics`, `computeFunnelDiagnostics`,
…) only aggregate already-loaded records; they never re-derive a
propensity or re-run a policy.
