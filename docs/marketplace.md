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
  `service_request`. IDs are UUID strings, never simulator IDs such as
  `worker_000017` or `task_*`.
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
`price` is an integer ≥ 1 (see Recommendations). `skills` in a PATCH
replaces the whole set (`[]` clears it); the update is all-or-nothing. `phone` follows the same rule as a customer's (below).

## Errors

All marketplace endpoints return `{"error", "message"}`: 400
(`malformed_request`, `missing_fields`, `invalid_field`, `unknown_field`,
`read_only_field`, `empty_update`, `unknown_customer`), 404
(`worker_not_found`, `customer_not_found`, `service_request_not_found`,
`recommendation_not_found`),
405 (`method_not_allowed`, with an `Allow` header), 409
(`request_not_open`, `invalid_transition`), 500 (`internal_error`, never
SQLite's own text), 503 (`recommender_unavailable`).

## Customer API

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/customers` | create → 201 + the customer, `Location` header |
| GET | `/api/marketplace/customers/<id>` | read one customer, or 404 `customer_not_found` |
| GET | `/api/marketplace/customers/<id>/service-requests` | **that customer's** requests only, newest first: `{customer_id, count, service_requests}` |

Required: `name` (non-empty), `phone` (10–15 digits, optional leading `+`,
spaces/hyphens allowed), `zone_id` (from `zones.yaml`). `id` and
`created_at` are server-set; unknown fields are rejected. There is
deliberately no endpoint that lists every customer's requests.

## Service-request API

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/service-requests` | create an **OPEN** request → 201, `Location` header |
| GET | `/api/marketplace/service-requests/<id>` | read one request (any caller with the id, for now) |
| PATCH | `/api/marketplace/service-requests/<id>` | edit an OPEN request |
| POST | `/api/marketplace/service-requests/<id>/cancel` | OPEN → CANCELLED (no body, or `{}`) |

- **Create.** Required: `customer_id` (an existing marketplace customer —
  otherwise 400 `unknown_customer`), `description` (non-empty, at most
  1000 characters), `zone_id`. Optional: `category_id` (a taxonomy
  category, or null for "not sure"), `budget` (integer ≥ 0, or null),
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

## Not yet built

The hire flow (requesting a worker, accept/decline/complete), a worker
inbox, frontend UI, authentication and authorization, payments and
ratings. The frontend Marketplace still runs the simulated demo path
(`matchRequest.ts` → closest simulated task → `/api/ranking/<task_id>`);
switching it to the recommendation endpoints above is a separate step.
