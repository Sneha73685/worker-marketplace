# Worker Marketplace product layer

Worker Marketplace is the product: workers from informal-sector trades list
their services, customers request a service, see recommended workers, and
request one. The `marketplace/` package holds that product's real state. It
sits **alongside** the research system (`simulator/`, `features/`,
`models/`, `evaluation/`, `experiments/`), which stays unchanged and frozen.

## Persistence

- SQLite via Python's built-in `sqlite3`, at `instance/marketplace.db`
  (gitignored; override with `MARKETPLACE_DB_PATH`). The schema is created
  by `marketplace.db.init_db()` (idempotent), which every endpoint except
  `/api/marketplace/health` calls before touching the database.
- Schema: `marketplace/schema.sql` — `customer`, `worker`, `worker_skill`,
  `service_request`, `service_request_idempotency`, `recommendation_set`,
  `recommendation`. IDs are UUID strings, never simulator IDs such as
  `worker_000017` or `task_*`. Every statement is `CREATE … IF NOT EXISTS`,
  so `init_db()` also upgrades an existing database by adding any table it
  lacks (existing rows are untouched).
- Transactions: `db.transaction()` is one connection and one transaction,
  owned by whoever opens it (the functions in `db.py` only nest savepoints
  inside it). `transaction(immediate=True)` begins with `BEGIN IMMEDIATE`,
  taking the write lock before the first read; a connection waits up to
  `db.BUSY_TIMEOUT_SECONDS` (5 s) for a lock, then fails with
  `database is locked` (→ 500 `internal_error`) having written nothing.
- Field rules live in `marketplace/validation.py`; categories, skills and
  zones are validated against `config/taxonomy.yaml` and
  `config/zones.yaml`. A worker's skills may be taxonomy `sub_skills` or
  `bridge_skills` (bridge skills are how a worker qualifies for categories
  beyond their primary `category_id`).

SQLite is used because this is a lightweight local product foundation. It
does **not** mean the research system now has a database:
`canonical-architecture.md` §34 ("no database") still governs the
simulator, whose worlds remain Parquet under `data/`.

## Separation from research data

- Marketplace records are separate from simulator Parquet data. Real
  marketplace state is never written to `data/` (observable, ground truth,
  cache) or `runs/`; `marketplace.db` refuses database paths there.
- No research package imports `marketplace/`. Within `marketplace/`, only
  `recommender.py` imports research code, and only
  `simulator.candidate_filter`, `features.feature_sets` and
  `evaluation.harness`; `db.py`, `validation.py` and `lifecycle.py` load
  none (`tests/test_marketplace_isolation.py`,
  `tests/test_no_leakage_imports.py`). `demo/app.py` registers the
  marketplace routes and hands them its trained ranker.
- HTTP: marketplace routes live under `/api/marketplace` (blueprint in
  `marketplace/routes.py`, registered by `demo/app.py`). That is the only
  namespace that will accept writes; research routes stay GET-only.

## No authentication or authorization yet

Every endpoint below is an **unauthenticated development endpoint**. The
client supplies `customer_id` itself when creating a request, and nothing
checks that a caller owns the customer, worker or request it reads or
edits — anyone with an id can read or change that record.
Authentication and per-record authorization arrive together with identity
(e.g. phone OTP); until then these endpoints are for local development only.

## Worker API

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/workers` | create a profile → 201 + the worker |
| GET | `/api/marketplace/workers/<id>` | read a profile (skills sorted) |
| PATCH | `/api/marketplace/workers/<id>` | update any of name, phone, zone_id, service_radius_km, category_id, years_experience, price, bio, skills, availability |

Required on create: name, phone, zone_id, service_radius_km, category_id,
years_experience, price. Defaults: `skills = []`, `availability =
"available"`, `verification_status = "unverified"`. `verification_status`
is system-controlled: clients cannot set it to `verified` or PATCH it.
`name` is at most 100 characters and `bio` at most 1000 (or null).
`service_radius_km` is a number above 0 and at most 50 (the farthest pair
of zones is about 38 km by the candidate filter's distance),
`years_experience` an integer from 0 to 60, and `price` an integer from 1
to 100,000 rupees per visit (≥ 1: see Recommendations). `skills` in a PATCH
replaces the whole set (`[]` clears it); the update is all-or-nothing. `phone` follows the same rule as a customer's (below).

## Errors

All marketplace endpoints return `{"error", "message"}`: 400
(`malformed_request`, `missing_fields`, `invalid_field`, `unknown_field`,
`read_only_field`, `empty_update`, `unknown_customer`,
`invalid_idempotency_key`, `missing_idempotency_key`), 404
(`worker_not_found`, `customer_not_found`, `service_request_not_found`,
`recommendation_not_found`, `idempotency_key_not_found`),
405 (`method_not_allowed`, with an `Allow` header), 409
(`request_not_open`, `invalid_transition`, `idempotency_key_reused`), 500
(`internal_error`, never SQLite's own text), 413 (`request_too_large`),
415 (`unsupported_media_type`, below), 503 (`recommender_unavailable`).

**Request size.** Marketplace request bodies are capped at 16 KiB
(`MAX_REQUEST_BYTES` in `marketplace/routes.py`); a larger body is 413
`request_too_large` and nothing is written. The cap is set per marketplace
request, so research routes are unaffected. Text lengths are counted in
characters, the body cap in bytes.

**Browser access.** The Flask backend sends no CORS headers on
`/api/marketplace` responses (research routes keep their
`Access-Control-Allow-Origin: *`). The frontend reaches the marketplace
same-origin through the Vite proxy, and the Vite dev and preview servers
run with CORS disabled (`cors: false` in `frontend/vite.config.ts`), so a
page served from any other origin — including another localhost port —
cannot read marketplace responses, through the proxy or directly.

The two body-less actions (`…/cancel`, `POST …/recommendations`) also
refuse what another site's page could send without a CORS preflight (a
form post, or a no-cors fetch with no body): a declared Content-Type must
be `application/json`, and a request with an `Origin` header (browsers send
one on every POST) must declare it — otherwise 415
`unsupported_media_type`. The other marketplace writes already require a
JSON body. A non-browser client may still POST to these actions with no
body and no headers.

These measures only stop *other websites* from using a visitor's browser
against the API. They are not authentication or authorization: the
endpoints remain unauthenticated, and any client that can reach the server
directly (curl, a script, another service) can read and change records by
ID.

## Customer API

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/customers` | create → 201 + the customer, `Location` header |
| GET | `/api/marketplace/customers/<id>` | read one customer, or 404 `customer_not_found` |
| GET | `/api/marketplace/customers/<id>/service-requests` | **that customer's** requests only, newest first: `{customer_id, count, service_requests}` |

Required: `name` (non-empty, at most 100 characters), `phone` (10–15 digits, optional leading `+`,
spaces/hyphens allowed), `zone_id` (from `zones.yaml`). `id` and
`created_at` are server-set; unknown fields are rejected. There is
deliberately no endpoint that lists every customer's requests.

## Service-request API

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/service-requests` | create an **OPEN** request → 201, `Location` header; idempotent with an `Idempotency-Key` header (below) |
| GET | `/api/marketplace/service-request-by-key` | the request created under the `Idempotency-Key` header's key |
| GET | `/api/marketplace/service-requests/<id>` | read one request (any caller with the id, for now) |
| PATCH | `/api/marketplace/service-requests/<id>` | edit an OPEN request |
| POST | `/api/marketplace/service-requests/<id>/cancel` | OPEN → CANCELLED (no body, or `{}`) |

- **Create.** Required: `customer_id` (an existing marketplace customer —
  otherwise 400 `unknown_customer`), `description` (non-empty, at most
  1000 characters), `zone_id`. Optional: `category_id` (a taxonomy
  category, or null for "not sure"), `budget` (integer from 0 to
  1,000,000 rupees, or null),
  `urgency` (`flexible`, `soon` or `urgent`, or null — the simulator's own
  three urgency levels 1/2/3, so the recommender adapter can map them
  directly). A request is **always created OPEN**: `status`,
  `requested_worker_id` and every timestamp are refused if sent, even
  `"status": "OPEN"`.
- **OPEN semantics.** OPEN means no worker holds the request: the customer
  may still edit or cancel it. Once a worker has been requested it is no
  longer the customer's to edit here; if the worker declines, the request
  is OPEN — and editable — again.
- **PATCH.** Only `description`, `category_id`, `zone_id`, `budget`,
  `urgency`; only while OPEN (otherwise 409 `request_not_open`). An empty
  body is 400 `empty_update`; `customer_id`, `status`,
  `requested_worker_id` and timestamps are 400 `read_only_field`. The whole
  resulting request is validated before anything is written, and the
  update is atomic.
- **Cancel.** A dedicated action, not a PATCH of `status` (PATCH never
  changes status). Only an OPEN request can be cancelled by the customer
  (otherwise 409 `request_not_open`); the move goes through
  `lifecycle.transition_request` and sets `cancelled_at`. Cancelling twice
  is a 409. Cancelling after a worker has been requested belongs to the
  later hire flow.

## Idempotent creation

A browser can lose the response to a create that the backend committed
(the connection drops, the proxy times out, the tab reloads). Retrying it
blindly would create a second request. So a create can name its **logical
submission** with an `Idempotency-Key` header — a UUID the client
generates once per submission and re-sends on every retry of it. Keys
travel only in that header, never in a URL.

**`POST /api/marketplace/service-requests` with `Idempotency-Key`**, in
order (`routes.create_service_request`):

1. Header syntax — a canonical UUID (any case; stored lowercase), else
   400 `invalid_idempotency_key`.
2. Body is a JSON object, else 400 `malformed_request`.
3. In one `BEGIN IMMEDIATE` transaction, the key is looked up **before
   the body is validated**:
   - committed, same payload → **200** with the request **as it is now**
     (e.g. CANCELLED if it was cancelled since), `Location`, and
     `Idempotent-Replayed: true`. Nothing is re-validated, so a committed
     key replays even if validation rules change.
   - committed, different payload → **409 `idempotency_key_reused`**,
     nothing written — whether or not the new body is valid.
4. Key not found: permitted and required fields (400 `unknown_field`,
   `read_only_field`, `missing_fields`), customer exists (400
   `unknown_customer`), field values (400 `invalid_field`).
5. The request and its `service_request_idempotency` row are inserted and
   committed together → **201**. Any failure rolls back both.

A 400 from steps 1–2 says nothing about the key. A 400 from step 4 means no
request existed for the key while this POST held the write lock and nothing
was written; those checks are deterministic, so any other POST with the
same key and body (including a delayed original) is rejected the same way.

**Concurrency.** Because the lookup and the inserts share one immediate
transaction, two POSTs with the same key are serialized: one creates (201),
the other then finds the key (200, or 409 if its body differs). One that
cannot get the lock within the busy timeout gets 500 `internal_error`
having written nothing; retrying it converges on the same request. The
primary key on the key and the `UNIQUE` request reference back this up.

**Payload fingerprint.** `db.service_request_fingerprint`: SHA-256 of the
canonical JSON (sorted keys, no whitespace, ASCII-escaped) of the **whole**
body, with omitted optional fields (`category_id`, `budget`, `urgency`) set
to null, and JSON numbers compared by value (`500.0` ≡ `500`; booleans are
not numbers). Strings are compared exactly (no trimming). The fingerprint
only detects a key reused for a different body — the key, never the
payload, identifies the submission.

**Without the header** the create behaves exactly as before: not
idempotent, every POST creates a request.

**`GET /api/marketplace/service-request-by-key`** (key in the
`Idempotency-Key` header; 400 `missing_idempotency_key` /
`invalid_idempotency_key`) returns the request committed under the key —
its current state, same shape as `GET /service-requests/<id>` — or 404
`idempotency_key_not_found`. Every response is `Cache-Control: no-store`.
It is a plain read with no lock: a 404 means only that **nothing is
committed under the key yet**. It cannot prove that a delayed POST carrying
the key will not still arrive, so a client must keep the key and retry the
same POST — never start over with a new key because of a 404.

**Storage and retention.** `service_request_idempotency(idempotency_key
PRIMARY KEY, request_id UNIQUE → service_request, payload_sha256,
created_at)`, a separate table so the request's API representation is
unchanged (neither the key nor the fingerprint appears in any response).
Rows are kept **indefinitely**: they are small, requests are never deleted,
and deleting a row would let a very late retry of its key create a
duplicate.

### The Marketplace page (frontend)

`frontend/src/marketplace/` — `requestRecovery.ts` (stored records),
`pendingSubmission.ts` (the protocol), `MarketplaceView.tsx` (the page):

- **New submission.** Only when nothing is pending: a new key
  (`crypto.randomUUID`, with a `getRandomValues` fallback outside secure
  contexts) and the exact payload are written to this tab's sessionStorage
  (`worker-marketplace.pending-submission`, version 1) **before** the POST
  is sent. Retries always re-send that stored payload, never one rebuilt
  from the form.
- **Outcomes.** 2xx with a valid body → adopted. 2xx with an unreadable
  body → resolved by the lookup endpoint. 400 with one of step 4's codes →
  definitely rejected (pending record removed). 409
  `idempotency_key_reused` → not a replay: the request found by key is
  adopted and the customer told its details differ. Network failure,
  timeout, abort, 5xx, proxy errors, 400s from steps 1–2, anything else →
  ambiguous: key and payload kept unchanged.
- **Retry and reload.** While a submission is pending, the Submit button
  ("Retry sending request") resolves **that** submission — lookup by key,
  and on 404 the same POST again — whatever the form now says; form edits
  are not sent until it is resolved. After a reload the page does the same
  automatically, once, before restoring the older saved request. There is
  no background retry loop.
- **Adoption** writes the normal recovery record first and removes the
  pending record only if that write succeeded; otherwise the pending record
  stays, so a later reload can still find the request by its key.
- **A damaged record** that still has a usable key is never discarded:
  the page looks the key up, and until it is found it blocks new
  submissions in this tab and says so ("Check again", or start over in a
  new tab). A record with no usable key is removed.

**Privacy trade-off.** Unlike the recovery record (two IDs only), the
pending record holds the request's own fields — including the free-text
**description**, which a customer may have typed an address or phone
number into — plus the customer and key IDs. It never holds the
customer's name or phone. It lives in this tab's sessionStorage only
(readable by scripts on this origin; browsers may restore or copy it with
the tab), and is removed as soon as the submission is resolved.

**Limitation.** When sessionStorage is unavailable (blocked, quota), the
key and payload are kept in memory only: retries in the same page are
still safe, but a reload or closed tab before the submission is resolved
loses them, and a later new submission could duplicate a request whose
delayed original then commits. The page says so while such a submission
is pending. Customer creation (`POST /customers`) is not idempotent: a lost
response there can leave an unused customer record (never a duplicate
request).

## Service-request lifecycle

`marketplace/lifecycle.py` — the only way a request's status changes:

```
OPEN → REQUESTED → ACCEPTED → COMPLETED
REQUESTED → OPEN          (worker declines; request is open again)
OPEN | REQUESTED | ACCEPTED → CANCELLED
```

The hire lives on `service_request` itself (`requested_worker_id` and the
timestamps) until payments or ratings need a separate record.

## Recommendations

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/service-requests/<id>/recommendations` | rank real workers for an OPEN request → 201, a **new** recommendation set |
| GET | `/api/marketplace/service-requests/<id>/recommendations` | the latest stored set (never re-ranks) |

**Flow.** Real `ServiceRequest` + the currently `available` real workers →
`marketplace/recommender.py` → `simulator.candidate_filter` (W(q)) →
`features.feature_sets` (the `M10_HISTORY` feature frame) → the research
app's already-trained M10 `ranker.score()` → `evaluation.harness.
rank_candidates` → top 8 stored as a `recommendation_set` plus
`recommendation` rows. Those three research components are the only
research code the marketplace imports, and only in `recommender.py`
(`tests/test_no_leakage_imports.py`).

**The model.** M10 is **trained on synthetic research data** (the
simulated Bengaluru world, seed 301), not on real marketplace outcomes.
The research app trains it in memory once, at startup
(`python demo/app.py` builds the research context before serving), and
hands that exact trained object to the marketplace via
`install_recommender`. The marketplace never loads, builds or trains a
model and never calls the research context itself, so a marketplace
request can never trigger world generation. Until the context exists, POST
answers 503 `recommender_unavailable` (GET of an already-stored set still
works).

**Model version.** Every set stores
`m10_history_lgbm/world=<world_id>/seed=0/commit=<generation_code_commit>`
— the research world's id and the commit recorded in its
`world_meta.json`. M10 is refit deterministically from those, so the
version identifies the model exactly (uncommitted working-tree changes are
not captured by the commit).

**Ranking strategy.** `MARKETPLACE_RANKING_STRATEGY` selects which ranker
the marketplace serves, read when the research context is built:

| Value | Ranker | Feature set | Stored `model_version` |
|---|---|---|---|
| unset or `lightgbm` (**default**) | the context's trained M10 LightGBM, as above | `M10_HISTORY` | `m10_history_lgbm/world=…/seed=0/commit=…` |
| `b1` | the fixed B1 weighted heuristic: `config/model/b1_weights.yaml` loaded by `simulator.config_loader.load_and_validate_model_config`, built by `experiments.run_single.build_ranker` (`models.b1_weighted.B1Weighted`) | `B1` | `b1/world=…/config=config/model/b1_weights.yaml/weights=<12 hex>/commit=…` |

For example `MARKETPLACE_RANKING_STRATEGY=b1 python demo/app.py`. Both
strategies rank the same candidate set (same availability check, same
W(q)) with the same world price fallback; only the score differs. Response
bodies and the lifecycle are identical, and both persist `recommendation`
rows with the same schema, but the stored `score` means different things:
LightGBM stores a probability in [0, 1], B1 an unbounded linear score that
may be negative or greater than 1. Scores from different strategies are not
comparable; the set's `model_version` says which strategy and configuration
produced them (`weights=` is a SHA-256 prefix of the validated B1 weights
as canonical JSON, so any weight change gives a new version).

An unsupported value stops `python demo/app.py` before the world is loaded
or M10 trained. When the context is built lazily (another importer, or the
first research request), an unsupported value, like a missing or invalid
B1 config in either case, is logged when the context is built and leaves
recommendations (and request-worker eligibility) answering 503
`recommender_unavailable` — the marketplace never falls back to another
strategy. Research routes always use M10 and B0, whatever the setting.
B1 was chosen as the alternative from offline simulator comparisons only;
which strategy suits real customers is not yet established.

**Real → research tables (in memory only).** A worker becomes an
observable worker row (`category_id` → `declared_category`, `skills` →
`declared_subskill_tags`, `price` → `declared_price`, `verification_status
== "verified"` → `verification_flag`, `created_at` → `joined_at`). A
request becomes a task row whose `posted_at` is the **recommendation
time**, not the request's `created_at` — a worker who joined after the
request was made is still eligible. `urgency` maps to the observable
ordinal 1/2/3 (M10 does not read it). All timestamps are timezone-aware
UTC.

**Cold start.** Real workers have no history yet. The adapter passes an
empty (correctly typed) interactions table, so the frozen feature
pipeline's own priors apply to everyone: `smoothed_reputation` 3.0,
`completion_rate` 0.5, `contact_booking_conversion` 0.5. Nothing is
injected into the model input by hand and no history is generated, so
ranking among real workers currently comes from distance, category match
(exact or via a bridge skill), experience, price fit and verification.

**Price fallback.** With a budget, price fit is `budget / price` (capped at
1). Without one, the research context's fitted category medians are used
(electrical ≈ ₹535, plumbing ≈ ₹608, …, global ≈ ₹603). **These medians
come from the synthetic training world** — temporary cold-start defaults,
to be replaced by medians of real marketplace budgets once enough real
requests exist. Because price fit divides by price, worker `price` must be
an integer ≥ 1.

**Known limitation.** The frozen `lexical_overlap` feature compares skill
ids such as `electrical_wiring` with words from the description, but its
tokenizer never produces underscores, so it is always 0 — the request
**description does not currently influence M10's ranking**. The frozen
implementation is deliberately not changed here.

**Recommendation sets.** Each POST creates a new set (a request can be
re-ranked after edits or as workers join): `model_version`,
`generated_at`, `candidate_count` (available workers that passed the
candidate filter), and `request_snapshot` — the exact task row the
recommender saw, as deterministic JSON. Its `recommendation` rows (rank,
score) are written in the same transaction; a failure leaves no partial
set. GET returns the latest set with the workers' **current** profiles in
the **stored** rank order.

**What customers see.** The request, the set's id/model version/time/
candidate count, and `[{rank, worker: <full profile>}]`. Scores, feature
values, the fitted price state and the snapshot stay in the database: the
scores are booking probabilities from a model trained on simulated
behavior, not a meaningful number for a real customer, and they are not
calibrated against real outcomes. Any "why this worker" text should come
from profile/request facts (same category, same area, within budget,
verified, years of experience) — not presented as the model's reasons.

**Never touches research data.** Recommendation generation reads
marketplace records and the in-memory research context only; it writes
only `marketplace.db` — never `data/`, `runs/`, interactions or exposure
(`tests/test_marketplace_isolation.py`).

**Later.** Replace the synthetic price medians and empty-history priors
with marketplace-derived statistics as real requests, hires and ratings
accumulate; logged recommendation sets are the record such evaluation and
training will need.

## Demo workers (development only)

A fresh `marketplace.db` has no workers, so every recommendation set comes
back with `candidate_count` 0 and the page correctly shows "no workers
available". That result is a successful run, not a recommender failure. A
recommender that is not installed answers 503 `recommender_unavailable`
instead. To explore the full customer → worker flow locally, seed a fixed
set of fictional workers **explicitly**. Nothing seeds on startup.

    python -m marketplace.demo_seed --allow-demo-data                    # MARKETPLACE_DB_PATH or instance/marketplace.db
    python -m marketplace.demo_seed --allow-demo-data --db-path other.db

`--allow-demo-data` is required: without it the command prints why and
exits with status 2 before opening, creating or changing any database. It
is for a **local development database only**. The flag only prevents
running the seed by accident; it does not make seeding a shared or
production database safe, because the demo worker IDs are public in the
source and anyone can act as those workers.

`marketplace/demo_seed.py` holds 16 fictional profiles covering every
taxonomy category (`config/taxonomy.yaml` has no mechanics category). They
include bridge-skill workers and one unavailable worker. Ids are UUID5s of
a fixed slug, so they are the same in every database. Phones are the unreal
`000000xxxx` range, and every bio begins "Demo profile (fictional
development data).", because the schema has no demo column. The seed is
additive and idempotent: profiles that already exist (even edited ones) are
skipped, and no other record is read, changed or deleted. Profiles go
through `db.create_worker` and its validation, and are ranked by the same
candidate filter and served ranker as any other worker. No score is seeded.

`GET /api/marketplace/dev/demo-workers` returns only those seeded
profiles, with public fields only (no phone, no scores), so the Worker
Inbox's development-only picker (rendered under `import.meta.env.DEV`)
can open a demo worker's real inbox. It is not a worker directory, and
choosing a worker is not signing in.

The endpoint is **disabled by default**: it answers 404 (`not_found`, no
worker data, and the database is not opened) unless the backend runs with
`MARKETPLACE_DEV_ENDPOINTS` set to exactly `1`. Any other value,
including `0`, `true` and `yes`, leaves it disabled. The variable is
read on every request. To use the picker locally:

    MARKETPLACE_DEV_ENDPOINTS=1 python demo/app.py

Without it the picker reports that demo workers couldn't be loaded, and
a worker ID can still be entered by hand. Other methods on the path still
answer 405.

Requests that already have a stored empty set keep it: Refresh reads the
stored set and never re-ranks. After seeding, press **Search again** on an
OPEN request's empty result: it POSTs a new set (the empty one stays
stored), and only a set with a new ID replaces the result on screen.

## Status and limitations

This is a **local development preview**, not a production-ready service.

**Built.** The customer Marketplace page runs on the real marketplace
records and endpoints above, not on simulated research tasks:
- Service requests are created (idempotently, with pending-submission
  recovery across failures and reloads) and their recommendation sets are
  persisted.
- Customers can request a recommended or other eligible worker, and can
  cancel a request while it is OPEN.
- The Worker Inbox lets the requested worker accept or decline, and then
  complete the job.
- Fictional demo workers can be seeded and discovered for local
  development (see "Demo workers").

**Not built.**
- **Authentication and authorization.** Every endpoint is unauthenticated.
  Customer and worker IDs are supplied by the client and prove nothing
  about who is calling. Anyone with a worker ID can open that worker's
  inbox and act as them. `GET /workers/<id>` and `GET /customers/<id>`
  return phone numbers.
- Payments and ratings.
- Marketplace-derived ranking statistics: the ranker still uses synthetic
  price medians and empty-history priors (see "Recommendations").

**Before any deployment**, at minimum:
- `GET /api/marketplace/dev/demo-workers` is gated behind
  `MARKETPLACE_DEV_ENDPOINTS=1` (off by default). Never set it in a
  deployed environment; the route is still registered and should be
  removed before a real deployment.
- `python -m marketplace.demo_seed` needs `--allow-demo-data`, an
  accidental-use guard only, not an environment check. It must never be
  run against a shared database: demo worker IDs are public in the source.
- Identity and authorization must exist.
- The research app's `Access-Control-Allow-Origin: *` on its GET responses
  must be revisited (marketplace responses no longer carry it). The
  browser-access measures above do not make the unauthenticated marketplace
  safe to expose.
