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
  `recommendation`, `account`, `auth_session` — plus three additive
  files applied after it, none of which changes an earlier one: Marketplace
  M6's `marketplace/schema_events.sql` (`service_request_event`, see
  "Lifecycle events"), Marketplace M8's `marketplace/schema_handoff.sql`
  (`assignment_contact_share`, see "Accepted-job handoff API") and
  Marketplace M9's `marketplace/schema_feedback.sql`
  (`service_request_rating`, see "Ratings and feedback"). IDs are UUID strings, never simulator IDs such as
  `worker_000017` or `task_*`. Every statement is `CREATE … IF NOT EXISTS`,
  so `init_db()` also upgrades an existing database by adding any table it
  lacks (existing rows are untouched).
- Transactions: `db.transaction()` is one connection and one transaction,
  owned by whoever opens it (the functions in `db.py` only nest savepoints
  inside it, and begin the caller's deferred transaction first if nothing
  has been written yet, so a savepoint never commits on its own).
  `transaction(immediate=True)` begins with `BEGIN IMMEDIATE`,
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
  `evaluation.harness`; `db.py`, `validation.py`, `lifecycle.py` and the
  read-only `outcomes.py` report load none (`tests/test_marketplace_isolation.py`,
  `tests/test_no_leakage_imports.py`). `demo/app.py` registers the
  marketplace routes and hands them its trained ranker.
- HTTP: marketplace routes live under `/api/marketplace` (blueprint in
  `marketplace/routes.py`, registered by `demo/app.py`). That is the only
  namespace that will accept writes; research routes stay GET-only.

## Authorization: customer (M3) and worker (M4) endpoints

Customers and workers can create accounts and sign in (see "Authentication"
below).

**Customer-owned endpoints are authorized (M3).** The thirteen endpoints that
read or change a customer's own records — the customer's profile and
request list, request creation and the idempotency-key lookup, reading,
editing and cancelling a request, generating and reading its
recommendations, requesting a worker, (Marketplace M8) reading its
assignment, and (Marketplace M9) rating it and reading its rating — need a
signed-in **customer**
account (401 `not_authenticated` without one, 403 `wrong_role` for a
worker account). They act only for that account's own customer profile,
taken from the session; a customer ID in a URL or body is never proof of
ownership (see "Customer authorization" below).

**Worker endpoints are authorized (M4).** The worker's own profile (read
and edit), the worker inbox, and accept / decline / complete need a
signed-in **worker** account (401 `not_authenticated` without one, 403
`wrong_role` for a customer account) and act only for that account's own
worker profile, taken from the session. A worker ID — every recommendation
shows them — is no longer enough to read a worker's inbox or profile or
to act as them (see "Worker authorization" below). `POST /workers` is
development-only.

**This does not make the marketplace deployable.** It is for local
development only: it **must stay on loopback and must not be deployed
publicly or on a shared network**. The M5 controls ("Loopback, Host and
logging", "Abuse controls") are local-development safeguards; TLS /
reverse-proxy hardening, a shared rate limiter and the other blockers under
"Status and limitations" are separate work that neither authorization nor
M5 replaces.

### Customer authorization

- **Identity.** `@require_account("customer")` (`marketplace/routes.py`)
  guards every customer-owned endpoint; the customer acted for is always
  `current_identity().customer_id`. The identity is resolved in its own
  short transaction before the endpoint runs (a database error there is a
  500 `internal_error`, never a 401).
- **Another customer's records read exactly like missing ones.** Another
  customer's profile, request or idempotency key gets the same 404 — the
  same error code and message shape — as one that does not exist, so IDs
  cannot be probed. A foreign customer ID in a profile URL is refused
  without that profile being looked up.
- **Ownership is checked first.** Requests are loaded with an owner-scoped
  query (`db.get_service_request_for_customer`) on the same connection and
  in the same `transaction()` block as the change it guards, before any
  status, worker, eligibility or recommender check: a foreign request never
  reveals its status, whether a worker is available or eligible, or whether
  the recommender is up. A request's `customer_id` is never updated and
  requests are never deleted, so the check cannot go stale before the
  change; status races remain with the compare-and-set updates.
- **Creation.** `POST /service-requests` still requires `customer_id`, but
  only as a check: a value other than the session's customer is 403
  `customer_mismatch`, before any database access (whether that customer
  exists is never looked up). The owner is always the session's customer.
- **Idempotency keys** stay global (no schema change). A POST with a key
  committed for another customer's request is 409 `idempotency_key_reused`
  — the same answer as a different body, decided before the payload
  fingerprint is compared — and never replays that request. The lookup
  endpoint answers 404 `idempotency_key_not_found` for another customer's
  key exactly as for one with nothing committed.
- **No caching.** Every response of a customer-owned endpoint, successes
  included, is `Cache-Control: no-store`.
- **Legacy profiles.** `POST /customers` is **development-only** (M5): 404
  `not_found` unless `MARKETPLACE_DEV_ENDPOINTS` is exactly `1`, decided
  before the body is read or the database opened, and never cached. With
  the flag it still creates an account-less profile, which no session can
  ever act for. Real customers sign up.

### Worker authorization

- **Identity.** `@require_account("worker")` guards `GET` / `PATCH
  /workers/<id>`, `GET /workers/<id>/service-requests` and `POST
  …/accept`, `…/decline`, `…/complete`; the worker acted for is always
  `current_identity().worker_id`. As for customers, the identity is
  resolved in its own short transaction first, and a database error there
  is a 500 `internal_error`, never a 401.
- **Profile and inbox.** Another worker's ID in the URL gets exactly the
  404 `worker_not_found` an unknown ID gets, without that profile being
  looked up; nothing is read or written for it. The owner's own profile
  read is the full profile (phone included); the inbox response is
  unchanged (`customer_id` included).
- **Actions.** The body still carries `{"worker_id": …}`, but only as a
  check: a value other than the session's worker is 403 `worker_mismatch`
  before any business database access. Then, in **one** `BEGIN IMMEDIATE`
  transaction, the request is loaded only if it is assigned to the
  signed-in worker (`db.get_service_request_for_worker`: `id` and
  `requested_worker_id` together). A missing request and one assigned to
  another worker or to no one get the same 404 `service_request_not_found`
  — checked **before** the status, so a foreign request never reveals its
  status or description. Only an assigned request in the wrong state is 409
  `invalid_request_state`. `worker_not_assigned` is no longer returned.
  The lifecycle is unchanged: a decline still returns the request to OPEN
  and unassigns the worker (so a second decline is a 404).
- **Why the write lock.** Unlike a request's `customer_id`, its assigned
  worker changes over time (a decline clears it; the customer can then
  request someone else). The assignment check and the state change
  therefore share one write transaction: no decline or reassignment can
  commit between them, so an accept can never land on a request that has
  meanwhile been reassigned to another worker. A competing writer waits for
  the lock (then sees the new state) or, past the busy timeout, fails with
  500 having written nothing.
- **No caching.** Every response of a worker endpoint, successes and
  errors alike, is `Cache-Control: no-store`.
- **`POST /workers` is development-only:** 404 `not_found` (before the body
  is read or the database opened) unless `MARKETPLACE_DEV_ENDPOINTS` is
  exactly `1`. It creates an **account-less** profile, which no session can
  act for; real workers sign up (`POST /auth/signup`).
- **Known limitations.** Account-less worker profiles — created through
  `POST /workers` (with the development flag), or before accounts existed
  — are kept, and remain in the recommendation pool (ranking and
  eligibility are unchanged), as does a disabled worker account's profile.
  Since M5 neither can be **requested**: `POST …/request-worker` answers
  409 `worker_not_requestable` (see "Requesting a worker"). A request
  assigned to one earlier can be cancelled by its customer, as can any
  REQUESTED or ACCEPTED request. And a worker's `PATCH phone` changes the
  profile's phone only, never the account's login phone
  (`account.login_phone`): the worker keeps signing in with the phone they
  registered.

## Authentication

Accounts (`account` table) and server-side sessions (`auth_session`) live in
the marketplace database. Each account has one role, `customer` or
`worker`, and exactly one profile of that role, created with it; profiles
created through `POST /customers` or `POST /workers`, and every profile that
existed before accounts, have no account and cannot be claimed.

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/auth/signup` | create an account and its profile, signed in → 201 |
| POST | `/api/marketplace/auth/login` | sign in → 200 |
| POST | `/api/marketplace/auth/logout` | sign out (no body, or `{}`) → 200 `{"signed_out": true}` |
| GET | `/api/marketplace/auth/me` | the signed-in account and profile → 200, or 401 |

- **Signup** takes `role`, `phone`, `password` and the role's own profile
  fields: a customer's `name`, `zone_id`; a worker's `name`, `zone_id`,
  `service_radius_km`, `category_id`, `years_experience`, `price` and
  optionally `bio`, `skills`, `availability` — the same rules as the profile
  APIs. Ids, ownership fields, `verification_status` (workers start
  `unverified`), account state and anything else are refused (400). Every
  field is validated before the password is hashed, the hash is computed
  before the database write lock is taken, and the account, its profile
  and the session are created in one transaction. A phone already
  registered, by either role, is 409 `phone_already_registered` — checked
  with a cheap read **before** the password is hashed, and again (with the
  `UNIQUE` constraint behind it) inside the transaction, so a concurrent
  signup for the same phone is still refused without leaving a profile
  behind. At most 5 signup attempts per client address per hour (429
  `too_many_attempts`).
- **Phones** are the login identifier, normalized by removing surrounding
  whitespace, spaces and hyphens (a leading `+` is kept; no country code is
  inferred, so `+919800000000` and `9800000000` are different logins; digits
  must be ASCII). **A phone is not verified** by signing up with it — any
  number can be registered by anyone — and responses say
  `"phone_verified": false`.
- **Passwords** are 12–128 characters, never trimmed, with no composition
  rules, and stored only as Werkzeug scrypt hashes. Every hash is computed
  in one of at most `min(4, CPU count)` process-wide slots; a request that
  cannot get one within a second is 503 `server_busy` with `Retry-After: 1`
  (nothing hashed, nothing written). See "Abuse controls".
- **Login** takes `phone` and `password`. An unknown phone, a wrong password,
  a disabled account and a corrupt or unsupported stored hash all get the
  same 401 `invalid_credentials`, after the same password-hashing work (the
  dummy verification stands in where there is no usable hash), so the
  response does not reveal whether a phone is registered. Failed sign-ins
  are rate limited (429 `too_many_attempts`, "Abuse controls"). (Signup's
  409 still reveals a registered phone: an accepted limitation until phone
  verification exists; the signup limit bounds how fast.) Signing in while a session
  cookie is presented rotates it: the old session is revoked in the same
  transaction that creates the new one, so a failed sign-in leaves it
  untouched.
- **Logout** revokes the presented session and clears the cookie, even when
  nothing valid was presented; repeating it is fine. If the database fails,
  the answer is a 500, never a false `signed_out` (the cookie is still
  cleared). A logout refused before it runs — by the CSRF check, a non-JSON
  body or an oversized one — changes nothing, the cookie included.
- **Responses** carry only `{"account": {id, role, phone_verified,
  created_at}, "profile": {...}}` — the profile's id, name and zone (and a
  worker's category, availability and verification status). Never a
  password hash, a token or its digest, or the phone. Every
  `/auth/` response, errors included, is `Cache-Control: no-store`.

**Sessions** last at most 14 days from sign-in and end after 72 hours
without use; activity is recorded at most every 5 minutes. An account keeps
at most **10 live sessions**: signing in (or signing up) revokes the oldest
beyond that, in the same transaction that creates the new one. Only the
SHA-256 of the session token is stored. A revoked session, or any session
of a disabled account, never signs anyone in again. A database failure
while checking a session is a 500, never "signed out".

**The session cookie** is `mp_session`: the raw token, `HttpOnly`,
`SameSite=Strict`, `Path=/`, `Max-Age` 14 days, and `Secure` only when the
request itself arrived over HTTPS. Forwarded headers such as
`X-Forwarded-Proto` are not trusted, and there is no proxy configuration
yet: local development uses plain HTTP on loopback, where the cookie is not
`Secure`. The frontend never stores the token in `localStorage` or
`sessionStorage`; the browser holds it as a cookie it cannot read from
script. **Shared or public deployment is not allowed** until a later
milestone establishes the trusted TLS reverse proxy, forces `Secure` and
moves to a `__Host-` cookie name.

### Sign-in in the frontend

`/marketplace/sign-in` (`frontend/src/marketplace/SignInView.tsx`) has two
modes. **Sign in** takes a phone and password. **Create account** asks
whether you need work done (customer: name, phone, password, area) or
offer a service (worker: those plus service, travel distance, years of
experience, price per visit and an optional description; `skills` and
`availability` are left to the backend's defaults). Areas and services
come from the frontend's reference copies of `config/zones.yaml` and
`config/taxonomy.yaml`; no other ids can be submitted.

- The form checks the backend's limits first (`authForm.ts`: phone 10–15
  ASCII digits with an optional `+`, spaces and hyphens ignored; a new
  password 12–128 characters, never trimmed; name ≤ 100; travel distance
  above 0 and ≤ 50 km; experience 0–60 whole years; price 1–100,000 whole
  rupees; description ≤ 1,000), counting characters as the backend does.
  This is for usability only: **the backend validates everything again
  and is the authority.** Sign-in checks only that a password was entered,
  so a wrong one always gets the server's single answer.
- Errors are the frontend's own wording, never the server's message (which
  can echo input): a wrong phone or password, a phone already registered,
  an unreachable backend and a server failure each read differently.
- Passwords live only in the form's component state: never stored, logged
  or put in a URL, and cleared after success, after a rejected password
  and when switching modes. The session is the HttpOnly cookie; no script
  can read it and the page never shows it.
- Success goes to the account's own screen: customers to `/marketplace`,
  workers to `/marketplace/worker-inbox`. There is no `next` parameter, so
  no redirect can be steered elsewhere. A signed-in visitor to the page
  sees who they are and a link onward instead of the form.

Both sign-in and signup go through the one marketplace session
(`session.ts`, `useMarketplaceSession`). It checks `/auth/me` only when a
marketplace screen needs it, once however many parts of the page ask, and
never on research pages. "Checking", "signed out" and "couldn't check"
are distinct: a network or server error is never shown as signed out, and
retrying is the visitor's choice (never automatic).

**The header** on marketplace pages shows "Checking sign-in…", a **Sign
in** link, or the profile name and role with **Sign out**. Sign-out is
reported as done only when the server confirms it. If it fails, the header
says so and shows what `/auth/me` says now (usually signed out, as the
backend clears the cookie even when it fails). If the sign-in can't be
checked, the header says so and offers **Retry**.

**Role-aware navigation.** `/marketplace` and `/marketplace/requests` need
a signed-in customer; `/marketplace/worker-inbox` and
`/marketplace/worker-profile` a signed-in worker (`RequireRole.tsx`; see
"Account pages (Marketplace M7)"). Other
visitors see a screen in place of the page, never a redirect: sign-in for
an anonymous visitor; for the other role, an explanation with a link to
their own screen; "checking" while the session loads; and, when it can't
be checked, the error with **Retry** (not a sign-in prompt).

**These guards are not security.** They only choose what the browser
shows; the backend enforces customer ownership (M3) and worker ownership
and assignment (M4) itself. Public or shared deployment remains
prohibited.

**The pages use the signed-in identity.** Each guarded page gets its
account from the session and is remounted for a different account, so
nothing in memory carries over between accounts.
- The customer Marketplace makes requests for the signed-in customer: the
  customer ID sent is always the session's customer profile ID. It no
  longer asks for a name and phone or creates customer records, and the
  area defaults to the customer's own zone.
- The Worker Inbox opens the signed-in worker's own inbox. Every inbox
  read and accept / decline / complete call carries the session's worker
  profile ID. There is no worker-ID field and no demo picker; demo workers
  sign in like anyone else. After a refused action it reloads the inbox
  and says neutrally that the request may have changed or no longer be
  assigned; it never reads the single request (`GET /service-requests/<id>`
  is the customer's).
- The tab's saved request and unconfirmed submission are scoped to the
  account that made them (see "The Marketplace page (frontend)"). Another
  account signing in in the same tab never sees, sends, restores or
  changes them, and they are never removed by signing out.

**Backend authorization matches the frontend.** The frontend uses the
signed-in customer and worker, but that binds only what this browser
sends; the backend checks it independently:
- **customer ownership (M3)** — the customer-owned endpoints act only for
  the session's own customer (see "Customer authorization");
- **worker ownership and assignment (M4)** — the worker endpoints act only
  for the session's own worker and the requests assigned to them (see
  "Worker authorization").

Public or shared deployment remains prohibited: the marketplace stays on
loopback until the deployment controls under "Status and limitations"
exist.

## Worker API

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/workers` | DEVELOPMENT ONLY (404 unless `MARKETPLACE_DEV_ENDPOINTS=1`): create an account-less profile → 201 + the worker |
| GET | `/api/marketplace/workers/<id>` | the signed-in worker's **own** profile (skills sorted, phone included), else 404 `worker_not_found` |
| PATCH | `/api/marketplace/workers/<id>` | update the signed-in worker's **own** profile: any of name, phone, zone_id, service_radius_km, category_id, years_experience, price, bio, skills, availability |
| GET | `/api/marketplace/workers/<id>/service-requests` | the signed-in worker's **own** inbox (REQUESTED and ACCEPTED requests addressed to them), else 404 `worker_not_found` |
| POST | `/api/marketplace/service-requests/<id>/accept`, `…/decline`, `…/complete` | the assigned worker's actions; body `{"worker_id": <own id>}` (else 403 `worker_mismatch`) — accept also takes `"share_contact": true\|false` and, with true, `"contact_phone"` (M8, see "Accepted-job handoff API"); not assigned to the signed-in worker → 404 `service_request_not_found`; wrong state → 409 `invalid_request_state` |
| GET | `/api/marketplace/workers/<id>/service-requests/<request_id>/customer` | M8: the customer's name for the signed-in worker's **own** accepted, consented job (see "Accepted-job handoff API") |
| GET | `/api/marketplace/workers/<id>/jobs` | M8: the signed-in worker's **own** job history (see "Accepted-job handoff API"); M9: each job carries its customer's `rating` (see "Ratings and feedback") |

See "Worker authorization" for the rules. A real worker's profile is
created by signup; a profile `phone` change does not change the login
phone. Required on create: name, phone, zone_id, service_radius_km, category_id,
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

All marketplace endpoints return `{"error", "message"}`:

| Status | Codes |
|---|---|
| 400 | `malformed_request` (also a body nested more than 4 levels deep), `missing_fields`, `invalid_field`, `unknown_field`, `read_only_field`, `empty_update`, `invalid_idempotency_key`, `missing_idempotency_key`; app-wide `invalid_host` |
| 401 | `not_authenticated`, `invalid_credentials` |
| 403 | `wrong_role`, `customer_mismatch`, `worker_mismatch`, `cross_origin_request`; app-wide `loopback_only` |
| 404 | `worker_not_found`, `customer_not_found`, `service_request_not_found`, `recommendation_not_found`, `idempotency_key_not_found`, `not_found` (a disabled development route) |
| 405 | `method_not_allowed`, with an `Allow` header |
| 409 | `request_not_open` (edit, recommend or request a worker for a non-OPEN request), `request_not_cancellable` (cancel a COMPLETED or CANCELLED request), `invalid_transition`, `invalid_request_state` (a worker action in the wrong state), `contact_share_required`, `contact_share_unavailable`, `contact_phone_changed` (accept, M8), `customer_details_unavailable` (M8), `request_not_completed`, `rating_already_submitted` (rating, M9), `worker_not_available`, `worker_not_eligible`, `worker_not_requestable`, `too_many_open_requests`, `idempotency_key_reused`, `phone_already_registered` |
| 413 | `request_too_large` |
| 415 | `unsupported_media_type` (below) |
| 429 | `too_many_attempts`, `daily_request_limit`, `recommendation_cooldown`, `daily_recommendation_limit`, `daily_worker_request_limit`, `worker_request_cooldown` — each with `Retry-After` (seconds) |
| 500 | `internal_error`, never SQLite's or any exception's own text (logged server-side, see "Loopback, Host and logging") |
| 503 | `recommender_unavailable`; `server_busy` (no password-hashing slot), with `Retry-After` |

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

The body-less actions (`…/cancel`, `POST …/recommendations`, and `POST
/auth/logout`) also
refuse what another site's page could send without a CORS preflight (a
form post, or a no-cors fetch with no body): a declared Content-Type must
be `application/json`, and a request with an `Origin` header (browsers send
one on every POST) must declare it — otherwise 415
`unsupported_media_type`. The other marketplace writes already require a
JSON body. A non-browser client may still POST to these actions with no
body and no headers.

**Cross-site request forgery.** Every unsafe marketplace request (POST,
PUT, PATCH, DELETE) is checked against the browser's Fetch Metadata before
anything else runs, without touching the database:
- with a `Sec-Fetch-Site` header, only `same-origin` (the marketplace's own
  page, through the same-origin Vite proxy) and `none` (user-initiated) are
  accepted — `cross-site` and `same-site` are refused (every localhost port
  is the same *site*), as is any other value; values are matched exactly;
- with an `Origin` header but no `Sec-Fetch-Site`, the request is refused (a
  browser the policy cannot vouch for);
- with neither header, the caller is not a browser and carries no ambient
  cookies, so the request proceeds.
Refusals are 403 `cross_origin_request` and change nothing. `SameSite=Strict`
on the session cookie is a second layer, not the only one. GET requests and
research routes are not affected. The Vite proxy was checked to forward
`Origin`, `Sec-Fetch-Site`/`-Mode`/`-Dest` and `Cookie` unchanged (it rewrites
only `Host`, adds no `X-Forwarded-*` header, and passes `Set-Cookie` back
unchanged); that check sent browser-like headers with curl, so it shows
header forwarding, not a browser's own cookie handling.

These measures only stop *other websites* from using a visitor's browser
against the API. They are not authentication or authorization, which the
customer (M3) and worker (M4) endpoints enforce separately; nor do they
make the marketplace safe to expose (see "Status and limitations").

## Customer API

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/customers` | DEVELOPMENT ONLY (404 `not_found` unless `MARKETPLACE_DEV_ENDPOINTS=1`), unauthenticated: create an account-less customer → 201 + the customer (phone included), `Location` header; every response `Cache-Control: no-store` |
| GET | `/api/marketplace/customers/<id>` | the signed-in customer's **own** profile (phone included), else 404 `customer_not_found` |
| GET | `/api/marketplace/customers/<id>/service-requests` | the signed-in customer's **own** requests only, newest first: `{customer_id, count, service_requests}`; another id is 404 `customer_not_found` |

Real customers sign up (`POST /auth/signup`); the profile created there is
the only one a session can act for. For the development `POST /customers`,
required: `name` (non-empty, at most 100 characters), `phone` (10–15 digits, optional leading `+`,
spaces/hyphens allowed), `zone_id` (from `zones.yaml`). `id` and
`created_at` are server-set; unknown fields are rejected. There is
deliberately no endpoint that lists every customer's requests.

## Service-request API

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/service-requests` | create an **OPEN** request → 201, `Location` header; idempotent with an `Idempotency-Key` header (below) |
| GET | `/api/marketplace/service-request-by-key` | the signed-in customer's request created under the `Idempotency-Key` header's key |
| GET | `/api/marketplace/service-requests/<id>` | read one of the signed-in customer's own requests |
| PATCH | `/api/marketplace/service-requests/<id>` | edit an own OPEN request |
| POST | `/api/marketplace/service-requests/<id>/cancel` | OPEN, REQUESTED or ACCEPTED → CANCELLED (no body, or `{}`) |
| GET | `/api/marketplace/service-requests/<id>/assignment` | M8: the request's assigned worker, and their contact phone once an accepted job's worker consented (see "Accepted-job handoff API") |
| POST | `/api/marketplace/service-requests/<id>/rating` | M9: rate an own COMPLETED request, once (see "Ratings and feedback") |
| GET | `/api/marketplace/service-requests/<id>/rating` | M9: an own request's rating, and whether it can be rated now (see "Ratings and feedback") |

Every endpoint here needs a signed-in customer; another customer's request
is 404 `service_request_not_found`, exactly like a missing one (see
"Customer authorization").

- **Create.** Required: `customer_id` (the signed-in customer's own
  profile ID — any other value is 403 `customer_mismatch`; the session's
  customer is always the owner), `description` (non-empty, at most
  1000 characters), `zone_id`. Optional: `category_id` (a taxonomy
  category, or null for "not sure"), `budget` (integer from 0 to
  1,000,000 rupees, or null),
  `urgency` (`flexible`, `soon` or `urgent`, or null — the simulator's own
  three urgency levels 1/2/3, so the recommender adapter can map them
  directly). A request is **always created OPEN**: `status`,
  `requested_worker_id` and every timestamp are refused if sent, even
  `"status": "OPEN"`. A customer may have at most **10 OPEN requests**
  (409 `too_many_open_requests`) and create at most **30 in 24 hours** (429
  `daily_request_limit`, `Retry-After`); both are counted from the
  database under the create's write lock (see "Abuse controls").
- **OPEN semantics.** OPEN means no worker holds the request: the customer
  may still edit it. Once a worker has been requested it is no longer the
  customer's to edit here (it can still be cancelled); if the worker
  declines, the request is OPEN — and editable — again.
- **PATCH.** Only `description`, `category_id`, `zone_id`, `budget`,
  `urgency`; only while OPEN (otherwise 409 `request_not_open`). An empty
  body is 400 `empty_update`; `customer_id`, `status`,
  `requested_worker_id` and timestamps are 400 `read_only_field`. The whole
  resulting request is validated before anything is written, and the
  update is atomic.
- **Cancel.** A dedicated action, not a PATCH of `status` (PATCH never
  changes status). The customer can cancel an **OPEN, REQUESTED or
  ACCEPTED** request — so a worker who never answers, never finishes, or
  cannot sign in never strands it; a COMPLETED or CANCELLED one is 409
  `request_not_cancellable` (so cancelling twice is a 409). Ownership, the
  status check and the change run in one `BEGIN IMMEDIATE` transaction,
  and the change is a compare-and-set through
  `lifecycle.transition_request` that sets `cancelled_at` and keeps the
  worker and timestamps it had. A cancelled request leaves the worker's
  inbox, and their accept/decline/complete on it is 409
  `invalid_request_state`. A cancel that cannot get the lock in time (a
  worker action holding it) is a 500 having written nothing.

## Accepted-job handoff API (Marketplace M8)

A worker who accepts a job agrees, with that acceptance, to share their
profile **contact phone** with that job's customer; the worker then sees the
customer's **name**. Nothing else crosses: never the customer's phone (their
login phone), ids beyond the request's, or any account record. The consent
is one append-only `assignment_contact_share` row per worker-request
attempt (`marketplace/schema_handoff.sql`), written in the same transaction
as the acceptance and its `accepted` event. Disclosure is decided on every
read: only while the request is ACCEPTED **for that attempt** — so
completion, cancellation, a decline and a reassignment all end it, and a
consent never carries over to another attempt. The lifecycle, the M6 ledger
and the outcome report are unchanged. Every response is `Cache-Control:
no-store`; contact details are never logged.

**Accept.** `POST /service-requests/<id>/accept` with `{"worker_id": <own
id>, "share_contact": true, "contact_phone": "<the profile phone shown>"}`.
`share_contact` is optional (false when omitted) and must be a JSON boolean
(else 400 `invalid_field`). With `true`, `contact_phone` is required (400
`missing_fields`) and must be a non-empty string (400 `invalid_field`): the
exact profile contact phone the worker was shown and agreed to share, as
`GET /workers/<id>` returned it. Without `true` it is refused (400
`invalid_field`). Any other field is still 400 `unknown_field` /
`read_only_field`, and decline and complete still take exactly
`{"worker_id"}`. After the existing body, `worker_mismatch`, assignment
(404) and state (409 `invalid_request_state`) checks, in the same `BEGIN
IMMEDIATE` transaction and before anything is written:
- an attempt recorded in the ledger (every assignment made since
  Marketplace M6) is accepted **only** with `share_contact: true` — else 409
  `contact_share_required`, nothing changed;
- an assignment made before the ledger has no attempt to attach consent to:
  it is accepted without `share_contact` (or with false), never discloses
  anything, and `share_contact: true` is 409 `contact_share_unavailable`,
  nothing changed;
- consent is to one number: if `contact_phone` is not exactly the worker's
  current profile phone (it changed after it was shown — in another tab,
  say), 409 `contact_phone_changed`: nothing accepted, no event, no
  consent, the request still REQUESTED and assigned. The write lock keeps
  the phone from changing between this comparison and the commit.
The response is unchanged (the request). The server never retries it.

**After acceptance** the customer sees the worker's **current** profile
contact phone: a later change to it changes the number the customer sees
(the consent wording says so). Nothing stores the number that was shown.

**`GET /service-requests/<id>/assignment`** (signed-in customer; another
customer's request is the 404 `service_request_not_found` a missing one
gets):

    {"request_id", "status",
     "worker": <public worker profile, PUBLIC_WORKER_FIELDS> | null,
     "contact_phone": "<worker's profile phone>" | null,
     "contact_unavailable_reason": null | "no_worker_assigned" | "not_accepted" | "job_closed" | "contact_not_shared"}

`worker` is the request's assigned worker (none while OPEN, or once
cancelled from OPEN). `contact_phone` is set, and the reason null, only
while the request is ACCEPTED, its current attempt carries the worker's
consent, and the worker's account exists and is not disabled. Otherwise:
`no_worker_assigned` (no worker), `not_accepted` (REQUESTED), `job_closed`
(COMPLETED, or CANCELLED while assigned), `contact_not_shared` (ACCEPTED
without consent for this attempt — accepted before M8 — or the worker's
account is unavailable; the two are deliberately not told apart). One read
snapshot; nothing is written.

**`GET /workers/<id>/service-requests/<request_id>/customer`** (signed-in
worker; another worker's id is the 404 `worker_not_found` an unknown one
gets, without a lookup) → `{"request_id", "customer_name"}`, only while the
request is ACCEPTED by this worker for an attempt they consented on. A
request not assigned to this worker is 404 `service_request_not_found`,
like a missing one; this worker's own assigned request without that
handoff (REQUESTED, finished, or accepted before M8) is 409
`customer_details_unavailable`.

**`GET /workers/<id>/jobs`** (signed-in worker; same 404 rule) → `{"worker_id",
"count", "jobs"}`: COMPLETED requests and requests CANCELLED while assigned
to this worker, most recently finished first. Each job has exactly `id`,
`description`, `category_id`, `zone_id`, `budget`, `urgency`, `status`,
`created_at`, `requested_at`, `accepted_at`, `completed_at`,
`cancelled_at` — no customer id, name or phone (the free-text description
is shown as the customer wrote it). A decline unassigns the worker, so a
declined request never appears; nor does another worker's.

## Ratings and feedback (Marketplace M9)

A customer may rate each of their own COMPLETED requests **once**: a score
from 1 to 5 and an optional comment. The rating is about the worker who
completed the job, and is shown to that customer and that worker only — in
the customer's request history and the worker's job history. No worker
card, average or ranking reads it. The worker's **complete** stays
authoritative: there is no customer confirmation step, no dispute and no
reopening, and M9 adds no request status and no event type.

**Storage.** `service_request_rating` (`marketplace/schema_feedback.sql`,
additive like the M6 and M8 files): one row per request (`request_id` is
the primary key) with `customer_id`, `worker_id`, `score`, `comment` and
`created_at`. Only `db.submit_rating` writes it, and it takes the customer
and worker from the request row — never from the request body. The
database enforces the rest:
- an insert is refused unless the request is COMPLETED and the row's
  `customer_id` and `worker_id` are the request's own `customer_id` and
  `requested_worker_id`;
- updates and deletes are refused: a rating is **immutable**;
- `score` is stored with no declared column type, so its
  `typeof(score) = 'integer'` check really refuses `'4'` and `4.0` (an
  INTEGER column would convert them first), and must be 1–5;
- `comment` is NULL or 1–500 characters, not all ASCII whitespace (the
  application's own rule, below, is stricter).

**Score and comment.**
- `score`: a JSON integer from 1 to 5. `true`/`false`, `4.0`, `1e0`,
  `"4"`, `null` and anything out of range are 400 `invalid_field`.
- `comment`: optional — omitted or `null` means no comment. A string is
  trimmed of surrounding whitespace — everything Python's `str.strip()`
  removes, plus U+FEFF (the byte-order mark), which JavaScript's `trim()`
  also removes, so no stored comment is ever blank to the frontend — and
  must then be 1–500 characters (Unicode code points). An empty or
  whitespace-only string is 400 `invalid_field`, never stored as "no
  comment". A byte-order mark inside the text is kept.

**`POST /service-requests/<id>/rating`** (signed-in customer) with
`{"score": 1-5, "comment"?: string | null}`. Any other field is 400
`unknown_field`; `request_id`, `customer_id`, `worker_id`, `created_at` and
`status` are 400 `read_only_field`; no `score` is 400 `missing_fields`. The
body is checked **before** the request is looked up, so a malformed body is
the same 400 whoever's request it names. Then, in one `BEGIN IMMEDIATE`
transaction:
- another customer's request, or a missing one: 404
  `service_request_not_found`, alike;
- any status but COMPLETED: 409 `request_not_completed`;
- no rating yet: stored → **201**, with a `Location` header;
- the **same** rating already stored (same score and same normalized
  comment): **200** with the original rating and its original
  `created_at` — a safe resend after a lost response;
- a **different** rating already stored: 409 `rating_already_submitted`,
  nothing changed. A rating is never overwritten.
The response is the GET's (below). The server never retries; the comment
is never logged and never appears in an error message.

**`GET /service-requests/<id>/rating`** (signed-in customer; the same 404
rule):

    {"request_id", "status",
     "rating": {"score", "comment", "created_at"} | null,
     "can_rate": true | false}

`can_rate` is true only for a COMPLETED request with no rating. One read
snapshot; nothing is written. Both endpoints answer `Cache-Control:
no-store`, and neither ever names the customer or the worker.

**In the worker's job history.** `GET /workers/<id>/jobs` gives every job
one more field, `rating`: `{"score", "comment", "created_at"}` on a rated
COMPLETED job, `null` otherwise — on an unrated job, and always on a
CANCELLED one. It is read in the same snapshot as the jobs, only for the
signed-in worker's own completed jobs, and never says who gave it. Every
other job field is unchanged.

**What ratings don't touch.** The lifecycle, the M6 ledger and outcome
report, and M8's contact disclosure (a completed job discloses nothing,
rated or not) are unchanged. Recommendations ignore ratings: the
recommender still passes `empty_history()`, so the frozen history features
(`smoothed_reputation`, `completion_rate`, `contact_booking_conversion`)
keep their cold-start priors; tests pin identical rankings and feature
frames with ratings present. Using marketplace ratings in ranking would be
a separate, explicitly scoped research decision.

**In the frontend.**
- **Your requests** (customer): each COMPLETED request reads its rating.
  A stored rating is shown, with "Ratings can't be changed once they're
  sent"; while the request can be rated, a form: a radio group of five
  scores (keyboard-operable, the chosen one highlighted), an optional
  comment with a live count of its characters (counted as the backend
  counts them), and a visible warning that the rating and comment are
  shown to the worker and must not include phone numbers, addresses or
  other personal details. The form checks the backend's own rules before
  sending. Other statuses show no form.
- **Sending** is one POST per press: the form is locked while it is in
  flight, and a second press can't start another. A stored rating then
  replaces the form; there is no edit or delete.
- **Past jobs** (worker): a rated completed job shows its score and comment
  — as text, never markup; an unrated job shows nothing about ratings.
- **Recovering an unknown outcome.** A POST can be stored even when its
  answer never arrives, so it is **never resent automatically**. Definite
  answers are shown as such: 400 and 403 (including `cross_origin_request`)
  keep the form and the draft; 404 and 409 `request_not_completed` explain
  that the job can't be rated; 409 `rating_already_submitted` reads the
  stored rating back and shows it. A lost session (401, 403 `wrong_role`)
  keeps the draft and re-checks the sign-in — nothing was written. Only no
  answer, a 5xx, or a 2xx that can't be read is **unknown**, and is
  followed by one GET:
  - a rating is found: it is shown (with a note if it isn't the one sent);
  - the GET confirms there is none: **Send the same rating again** — an
    explicit button that sends exactly the same score and normalized
    comment (a resend the backend had stored after all is a 200);
  - the GET fails too: the rating stays on screen as unconfirmed, with
    **Check again**, which only reads — it never sends.
- The client refuses a rating response with any other field, a score
  outside 1–5, a blank comment, or a rating on a request that isn't
  COMPLETED, rather than show it.

**Limitations.**
- Comments are customer-written free text, shown to the worker exactly as
  written; nothing moderates them, and the warning is advice — a customer
  can still type personal details.
- Ratings are immutable: no edit, no delete, and no operator tool.
- A draft, or a rating whose outcome is unconfirmed, lives only in the open
  page: a reload, reloading the list after an error, or losing the session
  drops it. Nothing is resent; on return the page's GET shows whether the
  rating was stored.
- Your requests makes one rating GET per completed request.
- Requests completed before Marketplace M6 can be rated too (the request
  row names their customer and worker).
- No public ratings, averages, worker replies, disputes or rating
  deadlines.

**Verification.** Automated only: `tests/test_marketplace_ratings.py`,
`tests/test_marketplace_ratings_api.py`,
`tests/test_marketplace_worker_job_ratings_api.py`, and the frontend's
`src/marketplace/ratings.test.ts` and `src/lib/api/marketplaceRatings.test.ts`.
**Not yet manually verified in a browser:**
1. a customer rating a completed request;
2. a customer revisiting a saved rating;
3. a worker viewing a rated completed job;
4. a network interruption or lost POST response, confirming that no
   duplicate POST is sent automatically.

## Idempotent creation

A browser can lose the response to a create that the backend committed
(the connection drops, the proxy times out, the tab reloads). Retrying it
blindly would create a second request. So a create can name its **logical
submission** with an `Idempotency-Key` header — a UUID the client
generates once per submission and re-sends on every retry of it. Keys
travel only in that header, never in a URL.

**`POST /api/marketplace/service-requests` with `Idempotency-Key`**, in
order (`routes.create_service_request`):

0. A signed-in customer — else 401 `not_authenticated` / 403 `wrong_role`.
1. Header syntax — a canonical UUID (any case; stored lowercase), else
   400 `invalid_idempotency_key`. (Only a version-4 key may *create*; see
   step 5.)
2. Body is a JSON object, else 400 `malformed_request`.
3. A body `customer_id` other than the session's customer → 403
   `customer_mismatch`, with no database access. Every body value must be a
   JSON scalar (string, number, boolean or null), else 400 `invalid_field`
   — checked before the body is fingerprinted, so nothing nested is ever
   walked (and bodies nested more than 4 deep never get this far).
4. In one `BEGIN IMMEDIATE` transaction, the key is looked up **before
   the body is validated**:
   - committed for **another customer's** request → **409
     `idempotency_key_reused`**, the same answer as a different payload.
     Ownership is checked before the fingerprint is compared; nothing of
     that request is replayed or revealed.
   - committed, same payload → **200** with the request **as it is now**
     (e.g. CANCELLED if it was cancelled since), `Location`, and
     `Idempotent-Replayed: true`. Nothing is re-validated, so a committed
     key replays even if validation rules change.
   - committed, different payload → **409 `idempotency_key_reused`**,
     nothing written — whether or not the new body is valid.
5. Key not found: the key must be a **version-4** (random, RFC 4122
   variant) UUID — what `crypto.randomUUID()` makes — else 400
   `invalid_idempotency_key` (the nil UUID and time- or name-based UUIDs
   cannot create). A request already committed under an older non-v4 key
   still replays (step 4), and `GET /service-request-by-key` finds it.
   Then permitted and required fields (400 `unknown_field`,
   `read_only_field`, `missing_fields`), the customer's quotas (409
   `too_many_open_requests`, 429 `daily_request_limit`), field values (400
   `invalid_field`).
6. The request and its `service_request_idempotency` row are inserted and
   committed together → **201**. Any failure rolls back both.

Steps 0–3 say nothing about the key. A 400 or quota refusal from step 5 means no
request existed for the key while this POST held the write lock and nothing
was written; those checks are deterministic, so any other POST with the
same key and body (including a delayed original) is rejected the same way.

**Concurrency.** Because the lookup and the inserts share one immediate
transaction, two POSTs with the same key are serialized: one creates (201),
the other then finds the key (200, or 409 if its body differs or the key
is another customer's). One that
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

**Without the header** the create is not idempotent: every POST creates a
request (still for the signed-in customer only, after steps 0, 2, 3 and 5).

**`GET /api/marketplace/service-request-by-key`** (key in the
`Idempotency-Key` header; 400 `missing_idempotency_key` /
`invalid_idempotency_key`; signed-in customer only) returns the signed-in
customer's request committed under the key — its current state, same shape
as `GET /service-requests/<id>` — or 404 `idempotency_key_not_found`, which
another customer's key gets too. Every response is `Cache-Control:
no-store`. It is a plain read with no lock: a 404 means only that
**nothing is committed under the key for this customer yet**. It cannot prove that a delayed POST carrying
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

`frontend/src/marketplace/` — `requestRecovery.ts` (record formats),
`accountRecovery.ts` (which records an account may use, and every write),
`pendingSubmission.ts` (the protocol), `MarketplaceView.tsx` (the page).

**Records are scoped to the signed-in account.** Each record is version 2,
names its owner account and customer, and lives under that account's own
key: `worker-marketplace.pending-submission:<account id>` and
`worker-marketplace.current-request:<account id>`.
- A record is looked up, re-sent, restored, shown or acted on only when its
  owner account **and** its customer are the signed-in account's own.
- The customer ID sent always comes from the session; a stored one is only
  compared with it.
- Opening the page only reads; nothing is written or removed until a
  request is made.
- A record is removed only when it still holds the very submission or
  request being released.
- Another account's records are never read, replaced or removed. Sign-out
  removes nothing, so an unconfirmed submission waits, with its key and
  payload, until its owner signs in again in this tab.

**Legacy records** (version 1, at the unsuffixed keys, written before
sign-in) have no owner.
- **Adoption:** one is adopted only when its stored customer ID is exactly
  the signed-in customer's profile ID. It is first copied into this
  account's own record (so it is scoped before any request is made with
  it). The legacy record is removed only once the backend confirms it:
  - the request is found and belongs to this customer;
  - or the submission was definitively refused.
- **Not this customer's:** if the request the backend returns under the
  key belongs to another customer, the copy is removed and the legacy
  record is left as it was. A refused lookup (any 403) is not that signal:
  the submission stays pending, both copies kept (see below).
- **Every other legacy record** stays inert and untouched: never looked
  up, sent, shown, cancelled or acted on. This covers another customer's
  record, one with no customer, and one that can't be read. The page shows
  only a neutral notice that an unlinked request exists in the tab.

**Ownership denials are never "missing".**
- A request found under the key that belongs to another customer is never
  adopted, and no POST follows. That returned request is the only
  ownership signal the contract gives: the backend answers another
  customer's key exactly like one with nothing committed (404
  `idempotency_key_not_found`), and never with a 403.
- Only the backend's own 404 `idempotency_key_not_found` leads to the
  same-key POST. Any other failed lookup sends nothing.
- If this account's own pending record's key turns out to hold someone
  else's request, the record stays pending and inert. New submissions in
  this tab wait: start over in a new tab.

**An HTTP 403 alone never establishes ownership.** None of the 403s these
endpoints can return — `wrong_role`, `loopback_only`, and for the POST
`customer_mismatch` and `cross_origin_request` — says anything about whose
record it is. Such refusals, and every other inconclusive failure (a
signed-out or changed session, a network error, a 5xx, a proxy's 404),
keep the saved request and the pending submission — its key and payload —
exactly as they are, to be retried by the customer.

**A saved request is released** only on the restore GET's own 404
`service_request_not_found` (which another customer's request also gets),
or when the request returned belongs to another customer — and, for that
404, only after a fresh check of `/auth/me` (the session's own 'verify'
check) confirms that the record's owner is still the account signed in.
The session cookie is shared by every tab, so the 404 describes whoever is
signed in now: if another account, or nobody, is, or the check fails, the
record is kept. The GET is not retried.

- **New submission.** Only when nothing is pending: a new key
  (`crypto.randomUUID`, with a `getRandomValues` fallback outside secure
  contexts) and the exact payload are written to this account's record in
  this tab's sessionStorage **before** the POST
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
  new tab). A record in this account's slot that can't be read at all is
  never overwritten or removed either: new submissions in this tab wait
  (start over in a new tab).

**Privacy trade-off.** Unlike the recovery record (two IDs only), the
pending record holds the request's own fields — including the free-text
**description**, which a customer may have typed an address or phone
number into — plus the owner account, customer and key IDs. It never
holds a name, a phone or anything about the session. It lives in this tab's sessionStorage only
(readable by scripts on this origin; browsers may restore or copy it with
the tab), and is removed as soon as the submission is resolved.

**Storage failures fail closed.** A storage read that fails is never
treated as an empty slot.
- **Unreadable slots or no storage:** if any slot this account's recovery
  depends on can't be read, the page sends nothing, makes no lookup or
  restore, and writes or removes nothing. That covers its own two slots and
  the two legacy ones it might adopt, and also the case where
  `sessionStorage` isn't available at all. It shows a fixed notice: sending
  is paused in this tab; allow the site's storage, then reload.
- **New submissions:** one is sent only after its record is stored. If that
  write fails, nothing is sent, so no key is ever in flight without a
  stored record.
- **Adopting legacy records:** if the scoped copy can't be written, nothing
  is sent or looked up and the legacy record stays as it was.
- **Saved request not written after adoption:** if the request is adopted
  but its saved-request record can't be written, the pending record (and
  any legacy record) is kept, so a later load finds the request by the
  same key. Sending is paused until the page is reloaded.
- **Storage failing mid-session:** a submission already pending keeps its
  key and payload in memory.
- **Removal:** nothing is removed from a slot that can't be read.

Browsers that refuse `sessionStorage` for the site therefore can't send
requests from the Marketplace page. Previously such a submission was sent
and kept in memory only, at the risk of a duplicate after a reload.

A legacy saved request that can't be confirmed — the backend no longer has
it, or says it isn't this customer's — is left untouched and is checked
again, and reported as not recoverable, each time the page opens in that
tab.

## Account pages (Marketplace M7)

"Marketplace M7" is this product layer's seventh milestone. It is
frontend-only: it uses the existing customer and worker endpoints above,
and changes no backend route, validation rule, authorization check,
lifecycle, ranking or M6 ledger behavior.

| Route | Who | Page |
|---|---|---|
| `/marketplace/requests` | signed-in customer | **Your requests** (`CustomerRequestsView.tsx`, `customerHistory.ts`) |
| `/marketplace/worker-profile` | signed-in worker | **Your profile**, with availability (`WorkerProfileView.tsx`, `workerProfile.ts`) |

Both sit behind `RequireRole` like the Marketplace and the Worker Inbox,
are keyed by account (a different account always gets a fresh page), and
send only the session's own customer or worker profile ID — never one
from the URL or the page. The Marketplace links to **Your requests**, the
Worker Inbox to **Your profile**, and each links back.

### Running it locally

From the repository root (README "Backend" and "Frontend"):

    source .venv/bin/activate
    python -m demo.app             # http://localhost:8000, loopback only

    cd frontend
    npm install
    npm run dev                    # http://localhost:5173

The frontend reaches `/api/marketplace` through the Vite proxy at
`VITE_DEMO_API_BASE` (`frontend/.env`, `http://localhost:8000`). A fresh
database has no workers; to try the worker pages, seed the fictional demo
workers and use the printed sign-ins (see "Demo workers"). That writes to
the local database.

### Your requests (customer)

- **What it shows.** `GET /customers/<own id>/service-requests`, in the
  backend's order (newest first). The response is checked strictly: exactly
  `customer_id`, `count` and `service_requests`; `count` equal to the list's
  length; the list's and every request's `customer_id` the customer asked
  for. Each request shows its description, service, area, budget and
  urgency, its status (Open, Worker requested, Accepted, Completed,
  Cancelled — the Marketplace's own labels) with a one-line explanation,
  and only the lifecycle times it holds (Created, Sent to a worker,
  Accepted, Completed, Cancelled).
- **No worker names.** The list response has none, and a customer can't
  read worker profiles.
- **A declined request is Open.** A decline returns it to OPEN and clears
  its worker and "sent" time, so it shows as Open with only its creation
  time. The M6 ledger is never read; there is no "declined" status.
- **Open.** Hands the request to the Marketplace page: it is saved as this
  account's current request (`accountRecovery.saveCurrentRequest`) — only
  if it is in the list just loaded — and the page restores it as after any
  reload (GETs only), where its status, recommendations and **Cancel
  request** are. The history page itself never changes a request.
- **Open waits for an unconfirmed request.** While this account has an
  unconfirmed (or unreadable) submission in the tab, or the tab's storage
  can't be read, Open is unavailable and the page says why: the
  Marketplace page resolves a pending submission before restoring a saved
  request, and adopting it replaces the saved request, so a choice made
  now would be silently overridden. Nothing is removed or rewritten to get
  around it.
- **Refreshing.** The list is loaded when the page opens and when
  **Refresh** is pressed; it does not refresh itself.
- **Rating** (Marketplace M9). A COMPLETED request shows its rating, or the
  form to give it; see "Ratings and feedback".

### Your profile (worker)

- **Loading.** `GET /workers/<own id>`. The response must have exactly the
  worker's fields (the profile plus `phone`, `skills` and `created_at`) and
  its `id` must be the worker asked for.
- **Editable.** Exactly eight fields: name, contact phone, area, service,
  travel distance, years of experience, price per visit, and "About your
  work" (bio). The contact phone is the profile's; changing it does not
  change the phone used to sign in.
- **Read-only.** Verification status, skills and the date the profile was
  created are shown under "Set by the marketplace"; none can be sent.
- **Changes only.** A field counts as changed only if its text differs
  from what was loaded, and only changed fields are checked and sent —
  an untouched stored value is never re-sent or re-validated. An edit that
  comes back to the stored value (`8.0` for `8`, a name with extra spaces)
  is not sent. As at signup, the name and bio are trimmed and the phone is
  sent as typed; a bio cleared to blank is sent as `null`. With nothing
  changed, no request is made. The body is `PATCH /workers/<own id>` with
  only those fields (`updateWorkerProfile`, which also refuses any key
  outside the editable set before sending).
- **Checks.** The form checks the backend's limits first (as at signup);
  the backend validates the whole profile again and is the authority. A
  backend `400 invalid_field` marks the field its message names, in the
  page's own words; the server's message, which can echo the value, is
  never shown. A save is reported as not saved only when the answer proves
  nothing was written; after a network failure, an unreadable success or a
  5xx the page says the outcome is unknown and offers **Reload your
  profile**. A save is sent once and never retried; while it runs, the form
  is disabled and a second submit is ignored.
- **The header afterwards.** After a successful save the page shows the
  profile the backend returned, then re-checks the session
  (`SessionController.confirmAccount`, the session's own 'verify' check)
  so the header shows the new name. That is a separate outcome: if the
  check can't confirm the account, the page still says the profile was
  saved, and adds that the header may not show it until the next sign-in
  check or a reload.

### Availability (worker)

- **Two values only:** `available` and `unavailable`. Anything else is
  refused before sending, and a response with any other value is refused.
- **The switch.** "Mark me as unavailable" / "Mark me as available" on
  **Your profile** sends `PATCH /workers/<own id>` with exactly
  `{"availability": …}` — never anything from the details form, whose
  unsaved edits are kept (fields still showing the old record take the
  saved one). It is saved once, never retried, and only one save (details
  or availability) runs at a time. The session is then re-checked as after
  a details save, again as a separate outcome.
- **What it affects** (shown beside the switch and in the inbox):
  "Availability affects new recommendations and new requests only. It does
  not cancel existing assignments or change previously generated
  recommendations." This is the backend's behavior: unavailable workers
  never reach the candidate filter for a new recommendation set, and
  `request-worker` refuses them (409 `worker_not_available`); work already
  assigned to them can still be accepted, declined and completed; stored
  recommendation sets are never rewritten, so a customer can still see an
  unavailable worker in an earlier set but cannot request them.
- **The inbox indicator.** The Worker Inbox shows "Your availability:
  Available / Unavailable" in words, from the signed-in session's profile
  (no extra request), with what it means and a link to change it. A value
  that isn't one of the two shows "Not known", never a guess. The inbox
  list and its actions are unchanged whatever the availability.

### Lost sessions and account switching

The session cookie is shared by every tab, so a page can find mid-way that
it is signed out, or that another account signed in elsewhere. The
backend answers that are treated as a lost session are exactly
(`access.ts` `SESSION_LOST_ERRORS`):

| Status | Code |
|---|---|
| 401 | `not_authenticated` |
| 403 | `wrong_role` |
| 403 | `customer_mismatch` |
| 404 | `customer_not_found` |
| 404 | `worker_not_found` |

On one of these a page asks the session to re-read `/auth/me`
(`sessionLost` → `verify`), shows a fixed message, and stops: the call
that failed is never retried, and nothing else is sent. One check runs at
a time, so several failures cause one `/auth/me`. If someone else (or no
one) is signed in, the guarded page remounts for that account or shows
sign-in; if the same account is, the page stays and the customer or worker
can try again. When loading finds the session lost, Your requests clears
its list and Your profile its profile; after a refused profile save, the
form (unsaved) stays until the check answers. Lost-session handling is on
the Marketplace page, Your requests and Your profile; the Worker Inbox
keeps its earlier error handling (a failed inbox read shows an error with
**Retry**; a refused action reloads the inbox and says so neutrally). On the Marketplace page a `404 worker_not_found` comes only
from requesting a worker whose profile is gone, so it keeps its own
message there and is not a lost session. `403 worker_mismatch` is never a
lost session. No record is changed on a lost session: a pending submission
keeps its key and payload, and a saved request stays saved (see
"Ownership denials are never "missing"" and "A saved request is released"
above).

### Limitations

- The pages refresh only when opened or when **Refresh** / **Reload your
  profile** is pressed; there is no polling. Statuses on Your requests are
  as of the last load.
- If the session re-check after a save can't confirm the account, the
  header (and the inbox's availability) show the previous profile until
  the next check — on returning to the tab after a minute, or a reload.
- A session re-check already in progress is not reused for confirming an
  owner, so a 404 that arrives during one keeps the saved request (to be
  checked again on a later load) rather than releasing it.
- Two tabs editing the same worker profile: the last save wins, per field.
- Which field a backend `invalid_field` is about is read from the start of
  its message; if that wording changed, the error would show as general.
- The frontend's tests are unit and source-level tests (Vitest, no DOM);
  there are no browser or DOM integration tests, so these pages are
  verified in a browser by hand.

## Service-request lifecycle

`marketplace/lifecycle.py` — the only way a request's status changes:

```
OPEN → REQUESTED → ACCEPTED → COMPLETED
REQUESTED → OPEN          (worker declines; request is open again)
OPEN | REQUESTED | ACCEPTED → CANCELLED
```

The hire lives on `service_request` itself (`requested_worker_id` and the
timestamps) until payments need a separate record (ratings have their own
since Marketplace M9). The
customer's cancel offers OPEN, REQUESTED and ACCEPTED → CANCELLED (M5); the
lifecycle itself is unchanged. Since Marketplace M6 every creation and
transition also appends one event to the request's history, in the same
transaction (see "Lifecycle events") — including declines, which the
request row itself forgets.

### Requesting a worker

`POST /api/marketplace/service-requests/<id>/request-worker` with
`{"worker_id": …}`: the signed-in customer's own OPEN request → REQUESTED.
In one `BEGIN IMMEDIATE` transaction, in order: ownership (404), the
request is OPEN (409 `request_not_open`), the worker exists (404
`worker_not_found`), is available (409 `worker_not_available`) and passes
the recommender's candidate filter (409 `worker_not_eligible`; being
recommended is not required). Then, before anything is written:

- the worker must have an account that is not disabled — someone who can
  sign in to answer — else 409 `worker_not_requestable` (the message does
  not say which). Account-less and disabled profiles are kept and stay in
  recommendations; only new assignments are refused;
- a worker who **declined this request** cannot be requested for it again
  for 24 hours (429 `worker_request_cooldown`, `Retry-After`); other
  workers, and this worker for other requests, are unaffected;
- a customer can make at most **20 worker requests in 24 hours** (429
  `daily_worker_request_limit`, `Retry-After`); refused or failed
  assignments are not counted.

The cooldown and the daily count are **process-local** (see "Abuse
controls"). The decline records its cooldown under its own write lock,
before it commits, so a request-worker waiting for that lock always sees
it.

## Recommendations

| Method | Path | |
|---|---|---|
| POST | `/api/marketplace/service-requests/<id>/recommendations` | rank real workers for an OPEN request → 201, a **new** recommendation set |
| GET | `/api/marketplace/service-requests/<id>/recommendations` | the latest stored set (never re-ranks) |

Both, and `POST …/request-worker`, need the signed-in customer who owns
the request. Generating is limited to **one run per request every 30
seconds** (429 `recommendation_cooldown`) and **100 runs per customer in 24
hours** (429 `daily_recommendation_limit`), both with `Retry-After` and
counted from the stored sets: checked before ranking (a refused call costs
no ranking) and again, with ownership and the OPEN status, after taking the
write lock right before the set is stored. Ranking never holds the lock. A
GET never counts. Another customer's request is 404 `service_request_not_found`
— never `recommendation_not_found`, a 409 status error, a worker error or
503 `recommender_unavailable` — and nothing is written for it.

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
candidate count, and `[{rank, worker: <public profile>}]` — the profile
without contact details (`PUBLIC_WORKER_FIELDS`: no phone). Scores, feature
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
accumulate; logged recommendation sets, and since Marketplace M6 the
lifecycle events that link them to hires and outcomes (below), are the
record such evaluation and training will need. Nothing reads that record —
or Marketplace M9's ratings — back into ranking yet.

## Lifecycle events (Marketplace M6)

"Marketplace M6" is this product layer's sixth milestone, not the research
milestones M8–M24. It records what happens to every service request in an
**append-only event ledger**, `service_request_event`, so that outcomes can
later be analyzed by recommendation model version and rank. It is a
data-recording milestone: ranking, eligibility, the API's request and
response shapes, authorization and the lifecycle itself are unchanged.

**Schema.** `marketplace/schema_events.sql`, applied by `db.init_db()`
right after `schema.sql` (which Marketplace M6 does not change). Like the
rest of the schema it is `CREATE … IF NOT EXISTS`, so initializing an
existing database adds the ledger and changes no existing row; nothing is
backfilled. One row per event:

| Column | |
|---|---|
| `id` | UUID |
| `request_id` | the service request |
| `sequence` | 1, 2, 3, … per request, in commit order; `UNIQUE (request_id, sequence)` is also the ordered-retrieval index |
| `event_type` | below |
| `from_status`, `to_status` | the lifecycle statuses the event moves between (`from_status` is NULL for `created`) |
| `worker_id` | the worker concerned, or NULL (below) |
| `actor_role` | `customer`, `worker` or `system` |
| `occurred_at` | ISO-8601 UTC — the same instant as the status timestamp it records (`created_at`, `requested_at`, …) |
| `recommendation_set_id`, `recommended_rank` | `worker_requested` only: attribution (below) |
| `worker_request_event_id` | the attempt an outcome belongs to (below) |

Events hold identifiers, statuses, timestamps and attribution only — never
a description, name, phone, password, session or recommendation score.

| `event_type` | Recorded when | `worker_id` | `actor_role` |
|---|---|---|---|
| `created` | a request is created (OPEN) | NULL | `customer` |
| `worker_requested` | the customer requests a worker (OPEN → REQUESTED) | the requested worker | `customer` |
| `accepted` | REQUESTED → ACCEPTED | the assigned worker | `worker` |
| `declined` | REQUESTED → OPEN | the worker who declined (the request row clears it; the event keeps it) | `worker` |
| `completed` | ACCEPTED → COMPLETED | the assigned worker | `worker` |
| `cancelled` | OPEN, REQUESTED or ACCEPTED → CANCELLED | the assigned worker, or NULL from OPEN | `customer` |

Editing an OPEN request (PATCH) is not a lifecycle event and is not
recorded; what the recommender saw is in each set's `request_snapshot`.

**Actors.** `actor_role` is fixed by the operation, never read from a
request: the customer routes pass `customer` for creation (after the body
is merged, so a body field cannot override it — and an `actor_role` field
is refused as `unknown_field` anyway); `db.cancel_service_request` and
`db.request_worker` are the customer's operations and
`accept`/`decline`/`complete_service_request` the worker's, each reached
only through its role's `require_account` guard. A direct call to
`db.create_service_request` or `db.transition_service_request` outside
those operations (scripts, tests) records `system`.

**Transactional guarantees.** Every status change goes through one
function, `db.transition_service_request` (the request insert through
`db.create_service_request`); each now writes its event in the **same
savepoint** as the change, after the compare-and-set update. So:
- every committed creation and status change has exactly one event, and
  every event belongs to a committed change;
- a refused operation (4xx) writes no event; a failure after the event
  insert, or anywhere later in the caller's transaction, rolls back the
  change and its event together. This holds for a plain deferred
  `db.transaction()` too: when a savepoint would be its first write,
  `db._savepoint` begins the caller's transaction before opening it (a
  SAVEPOINT opened outside a transaction would start one of its own and
  commit it on RELEASE);
- an idempotent replay of a create (200 `Idempotent-Replayed`) writes no
  second `created` event.
All routes that change status already hold the write lock
(`BEGIN IMMEDIATE`) from their checks to their commit, so the event's
`sequence`, its attribution and its attempt link are read under the same
lock as the change they describe.

Three layers keep the history sound, each covering only what it says:
- **The application** (the lifecycle and these transactions) only ever
  writes events for real transitions, in lifecycle order, with each
  outcome linked to the attempt it belongs to.
- **Database constraints** enforce, per row and per attempt: a `CHECK` ties
  each event type to its statuses and fields (and attribution to
  `worker_requested` only); a request has at most one `created` event and
  unique sequence numbers; an attempt has at most one acceptance and at
  most one ending (declined, completed or cancelled); foreign keys make
  every referenced request, worker, set and linked event exist; triggers
  refuse any `UPDATE` or `DELETE` of an event. They do **not** enforce
  order across events (a decline after an acceptance of the same attempt
  passes them), that a linked event is a `worker_requested` event of the
  same request and worker, or that the events agree with the
  `service_request` row.
- **The outcome report** detects what the constraints cannot: impossible
  outcome combinations (`inconsistent` attempts) and links to anything but
  an attempt of the same request and worker
  (`outcome_events_with_invalid_attempt_link`). Neither can be produced by
  the application; only direct SQL could write them.

No endpoint reads, edits or deletes events.

### Worker-request attempts

A request can be declined, reopened and assigned again — even to the same
worker. Each `worker_requested` event is one **attempt**, and every later
outcome of that assignment names it in `worker_request_event_id`:
`accepted`, `declined`, `completed`, and a `cancelled` from REQUESTED or
ACCEPTED. The attempt is found at the moment of the outcome, under the
write lock: the assigned worker's most recent `worker_requested` event for
the request that no `declined`, `completed` or `cancelled` event has ended
(`db.active_worker_request_event_id`). A cancel from OPEN has no attempt.
Outcomes are therefore never joined by request or worker alone.

### Recommendation attribution

When a worker is requested, inside the same transaction, the event records
the request's **latest stored recommendation set** — the one
`GET …/recommendations` serves (`db.get_latest_recommendation_set`:
newest `generated_at`) — and the worker's rank in it:
- the worker is in that set → `recommendation_set_id` and
  `recommended_rank`;
- a set exists but the worker is not in it ("off-list", e.g. a worker who
  joined after the set was stored) → the set and a NULL rank;
- no set → both NULL.
Stored rows only: the ranker is never run for this, and the client sends
nothing new. **Limitation:** the frontend shows the latest set, but a
customer could still request a worker from an older set that a newer
search has since replaced (another tab, a stale page); that request is
attributed to the latest set, as off-list or at the worker's rank there.
Attribution says which stored set was current, not which list the customer
actually had on screen.

### History before Marketplace M6

Requests created before the ledger existed have no `created` event, and
their earlier transitions (including any decline) are lost; nothing is
reconstructed or fabricated. Their later transitions are recorded normally,
but an outcome of an assignment made before the ledger has a NULL
`worker_request_event_id`. The report counts both as partial history.

**Retention.** Events are kept indefinitely, like requests and
recommendation sets: the ledger only grows, and there is no archiving,
retention or deletion procedure.

## Outcome report (Marketplace M6)

    python -m marketplace.outcomes --db-path instance/marketplace.db

`marketplace/outcomes.py` summarizes recommendation sets and the worker
requests made from them, **grouped by the set's `model_version`**. It opens
the existing file with SQLite's read-only URI mode (`mode=ro`) plus
`PRAGMA query_only`, so it never creates, initializes, migrates or writes
the database (it works on a read-only file in a read-only directory). It
uses the standard library only — no research package, Flask or
`marketplace.db`. JSON goes to stdout. A missing file, a file that is not
SQLite, or a database without the marketplace tables exits with status 2
and a fixed one-line message on stderr (never the exception's text); any
other failure exits with status 1 and `marketplace.outcomes: internal
error; no report was produced` — never a traceback, and never a partial
or empty report on stdout.

**One snapshot.** All of the report's queries run in one read transaction,
begun before the first of them and always ended with a rollback, so they
see one consistent state even while the server is writing. In SQLite's
rollback-journal mode (the marketplace's), a server commit that arrives
mid-report waits until the report's read lock is released — the report is
a few queries over small tables, well inside the server's 5 s busy
timeout — and is then wholly visible to the next report. The
output holds counts, rates and `model_version` strings only: no request,
worker or set IDs, names, phones, descriptions or scores. A database from
before Marketplace M6 is reported with `"ledger_present": false` and all of
its requests as partial history.

**Output.**

```
{
  "report": "marketplace-outcomes/1",
  "generated_at": "<UTC time of the run>",
  "ledger_present": true,
  "policy": {"serving": "deterministic", "randomized_exposure": false,
             "impressions_logged": false, "off_policy_estimates_supported": false},
  "limitations": ["…"],
  "totals": {"service_requests", "service_requests_with_partial_history", "lifecycle_events",
             "recommendation_sets", "worker_request_attempts",
             "outcome_events_without_attempt", "outcome_events_with_invalid_attempt_link",
             "inconsistent_attempts"},
  "attempts_without_recommendation_set": {"worker_request_attempts", "outcomes": <outcomes>},
  "by_model_version": {
    "<model_version>": {
      "recommendation_sets", "empty_sets", "empty_set_share",
      "candidate_count": {"min", "max", "mean", "median", "histogram": {"<value>": <sets>}},
      "service_requests", "service_requests_with_partial_history",
      "worker_request_attempts", "attempts_per_recommendation_set",
      "recommendation_sets_with_attempt", "share_of_recommendation_sets_with_attempt",
      "requested_rank_distribution": {"<rank>": <attempts>},
      "off_list_attempts", "off_list_share",
      "outcomes": <outcomes>,
      "outcomes_by_rank": {"<rank>": <outcomes>, …, "off_list": <outcomes>}
    }
  }
}

<outcomes> = {"attempts", "awaiting_response", "accepted_in_progress", "declined", "completed",
              "cancelled_before_acceptance", "cancelled_after_acceptance", "accepted", "unresolved",
              "inconsistent_excluded", "acceptance_rate", "decline_rate", "completion_rate",
              "cancellation_rate"}
```

**Definitions.** Every rate is `null` when its denominator is 0.

- **Recommendation set**: one stored `recommendation_set`. **Empty set**:
  one with no stored recommendation rows (with the current recommender,
  exactly those with `candidate_count` 0).
- **Attempt**: one `worker_requested` event. **Attributed** if it names a
  set; it then belongs to that set's `model_version`. Attempts with no set
  are reported apart, under `attempts_without_recommendation_set`.
  **On-list** if it also has a rank; **off-list** if not.
- **Attempt state** — exactly one, from the events linked to the attempt:
  `awaiting_response` (no answer yet), `accepted_in_progress` (accepted,
  not yet completed or cancelled), `declined`, `completed` (accepted, then
  completed), `cancelled_before_acceptance` (cancelled by the customer
  while REQUESTED), `cancelled_after_acceptance` (accepted, then
  cancelled), or `inconsistent` (a combination the lifecycle cannot
  produce, such as declined after accepted — counted in
  `totals.inconsistent_attempts`, and excluded from every rate and
  denominator). The application never writes one, but the database
  constraints alone do not rule every such combination out (see
  "Lifecycle events"), so the report checks.
- **Invalid attempt link**: an outcome event whose `worker_request_event_id`
  names an event that is not a `worker_requested` event of the same
  request and worker (the foreign key only proves the event exists).
  Counted in `totals.outcome_events_with_invalid_attempt_link` and
  attributed to no attempt, model version or rank — so it is neither an
  outcome of the attempt it points at, nor a pre-ledger outcome, nor an
  `inconsistent` attempt.
- **accepted** = `accepted_in_progress` + `completed` +
  `cancelled_after_acceptance`: attempts that reached ACCEPTED. An attempt
  can never count as both accepted and declined. A cancellation after
  acceptance counts as accepted **and** as cancelled, never as completed or
  declined.
- **unresolved** = `awaiting_response` + `accepted_in_progress`.
- Over a bucket's **attempts** (all of its attempts, unresolved ones
  included):
  - `acceptance_rate` = accepted / attempts
  - `decline_rate` = declined / attempts
  - `completion_rate` = completed / attempts
  - `cancellation_rate` = (cancelled_before_acceptance +
    cancelled_after_acceptance) / attempts

  An unresolved attempt is in the denominator and in no numerator. It is
  neither a failure nor a success yet, so each rate is the share reached
  so far: a lower bound on the eventual rate, until `unresolved` is 0.
- Per `model_version`:
  - `empty_set_share` = empty sets / sets.
  - `candidate_count`: over its sets; `min`, `max` and the histogram's
    counts are integers, `mean` and `median` always floats (`3.0`, `3.5`).
  - `service_requests`: distinct requests with at least one of its sets;
    `service_requests_with_partial_history`: those without a `created`
    event.
  - `worker_request_attempts`: attempts attributed to its sets.
  - `attempts_per_recommendation_set` = attempts / sets (**all** sets,
    empty ones included). A set can have several attempts (a decline, then
    another worker from the same list), so this is a rate per set, not a
    probability.
  - `share_of_recommendation_sets_with_attempt` = sets with at least one
    attributed attempt / sets.
  - `requested_rank_distribution`: on-list attempts per rank.
  - `off_list_share` = off-list attempts / attempts.
  - `outcomes`, `outcomes_by_rank`: the outcome counts and rates above,
    over all its attempts and per rank (plus `off_list`), counting
    **attempts, not requests**.
- Totals: `service_requests_with_partial_history` counts requests without a
  `created` event (created before the ledger);
  `outcome_events_without_attempt` counts accepted, declined and completed
  events, and cancels from REQUESTED or ACCEPTED, whose attempt predates
  the ledger.

**What the report cannot say.** Serving is **deterministic**: each request
gets exactly the stored ranking, so every logged propensity is 0 or 1.
There is no randomized exposure and no impression log: a stored set is not
proof that the customer viewed every, or any, recommended worker, and
attribution uses the latest set, not the one on screen. These are
descriptive rates, **not causal estimates of ranking quality**. They do not
show that one `model_version` is better than another: strategies serve
different time periods and requests, and rank, position and model are
confounded. **IPS, SNIPS and doubly robust estimates are not supported by
this data as collected**: they need logged propensities with overlap,
which a deterministic policy does not provide. The report states this in
its `policy` and `limitations` fields.

## Loopback, Host and logging

`demo/app.py` applies these to **every** route — marketplace and research —
before any route runs, any body is read or any database is opened:

- **Loopback clients only.** The connecting address (`request.remote_addr`)
  must be loopback — `127.0.0.0/8`, `::1` or `::ffff:127.x.x.x` — else 403
  `loopback_only`. Forwarded headers (`X-Forwarded-For`, `Forwarded`,
  `X-Real-IP`, `X-Forwarded-Host`) are never consulted; there is no
  `ProxyFix` and no deployment mode.
- **Loopback Host header only.** `Host` must be `localhost`, `127.0.0.1` or
  `[::1]` (IPv6 in brackets), optionally with a port 1–65535 and with any
  letter case — else 400 `invalid_host`. A missing Host, a bare `::1`, a
  trailing dot, userinfo, other names and other loopback spellings are all
  refused. This stops **DNS-rebinding** pages: their requests carry the
  attacker's hostname and would otherwise pass the CSRF check as
  `same-origin`. The Vite proxy (`changeOrigin`) sends `Host:
  localhost:8000`, so local development is unaffected.
- **Security headers** on every response, errors and refusals included:
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, and `Content-Security-Policy: default-src
  'none'; frame-ancestors 'none'` — an API-only policy: the frontend is
  served by Vite, not by this app, so it does not constrain the UI (a UI
  CSP belongs with whatever serves the built frontend). No
  `Strict-Transport-Security`: there is no HTTPS yet. CORS headers are
  unchanged.
- **Request IDs.** Every response carries `X-Request-ID`, the same ID the
  server logs use.

What these do **not** do: they do not make the app safe to expose, and
they do not stop every cross-origin attack on a loopback service. Research
routes still answer `GET` with `Access-Control-Allow-Origin: *`, so any
website the developer visits can read research data from
`http://localhost:8000` and make the backend do research work; the session
cookie is shared by every `localhost` port (cookies are not isolated by
port); and anything else running locally can reach the API directly.

**Logging** (`marketplace/security.py`). Two loggers, one structured JSON
line per event:

- `marketplace.errors`: every failure answered with a generic 500 — a
  database error (marketplace handler, `"category": "database_error"`) or
  any other unexpected exception (the app's catch-all, `"category":
  "unexpected_exception"`) — logged **once**, with the request ID, method,
  endpoint, route template (`/api/marketplace/service-requests/<request_id>`,
  never the concrete path), exception class and stack frames (code
  locations only). Database failures still answer 500; they never read as
  success or as "signed out".
- `marketplace.security` (warnings): `cross_origin_request_refused`,
  `invalid_host_refused`, `non_loopback_client_refused`, `login_failed`,
  `login_rate_limited`, `signup_rate_limited`,
  `password_hash_capacity_exhausted` and `quota_exceeded` (with the limit's
  name, status and `Retry-After`).

These application logs never include passwords, request bodies, cookies,
session tokens or their hashes, phone numbers, Host values, client
addresses, or any exception's message or arguments (which can carry user
input). Werkzeug's development-server access log is separate: it records
each request's client address and full path, resource IDs included.
`python demo/app.py` logs both to stderr at INFO; retention is whatever the
terminal or process manager keeps — there is no log storage or retention
policy yet.

## Abuse controls

Limits are enforced before the expensive or state-changing step they
guard. **Durable** quotas are counted from the database, so they survive a
restart and hold for any number of processes sharing the database.
**Process-local** limits live in memory (`marketplace/security.py`): they
**reset when the backend restarts and are not shared between processes**,
so they are local-development safeguards, not deployment-grade rate
limiting. Every refusal changes nothing.

| Limit | Value | Answer | Storage |
|---|---|---|---|
| Concurrent password hashes | `min(4, CPU count)`; wait ≤ 1 s for a slot | 503 `server_busy`, `Retry-After: 1` | process-local |
| Failed sign-ins per normalized phone + client address | 5 per 15 min | 429 `too_many_attempts` | process-local |
| Failed sign-ins per client address | 20 per 15 min | 429 `too_many_attempts` | process-local |
| Signup attempts per client address | 5 per hour | 429 `too_many_attempts` | process-local |
| OPEN service requests per customer | 10 | 409 `too_many_open_requests` | database |
| Service requests created per customer | 30 per 24 h | 429 `daily_request_limit` | database (`created_at`) |
| Recommendation runs per request | 1 per 30 s | 429 `recommendation_cooldown` | database (`generated_at`) |
| Recommendation runs per customer | 100 per 24 h | 429 `daily_recommendation_limit` | database (`generated_at`) |
| Worker requests per customer | 20 per 24 h | 429 `daily_worker_request_limit` | process-local |
| Re-requesting a worker who declined that request | 24 h cooldown | 429 `worker_request_cooldown` | process-local |
| Live sessions per account | 10; the oldest are revoked | — | database |

Windows are rolling ("per day" is the last 24 hours) and every 429 carries
`Retry-After` in seconds.

- **Sign-in.** The client address is `request.remote_addr` only. An
  attempt is counted *before* its password is checked (so concurrent
  guesses cannot overshoot) and uncounted if it succeeds; a success also
  clears that phone/address pair's failures. Over a limit, the 429 comes
  before any lookup or hashing and reads the same whether or not the phone
  is registered. Malformed sign-ins (400) and 503s do not count. Windows
  expire, so no account is ever locked out for good, and failures from one
  address never block the same phone from another.
- **Signup.** Every attempt that reaches the signup route counts, invalid
  ones included (so the 409 cannot be used for fast phone enumeration).
- **Hashing slots** are released however a request ends; a slot never
  outlives its request.
- **Memory.** Each in-memory store keeps at most 10,000 keys, pruning
  expired entries first and then the least recently used.
- **Concurrency.** Durable quotas are checked under the write lock
  (`BEGIN IMMEDIATE`) of the transaction that writes, so concurrent creates
  cannot all slip under a limit. In-memory counts and cooldowns are guarded
  by locks; a worker-request count taken for an assignment that then fails
  is given back.

## Demo workers (development only)

A fresh `marketplace.db` has no workers, so every recommendation set comes
back with `candidate_count` 0 and the page correctly shows "no workers
available". That result is a successful run, not a recommender failure. A
recommender that is not installed answers 503 `recommender_unavailable`
instead. To explore the full customer → worker flow locally, seed a fixed
set of fictional workers **explicitly**. Nothing seeds on startup.

    python -m marketplace.demo_seed --allow-demo-data                    # MARKETPLACE_DB_PATH or instance/marketplace.db
    python -m marketplace.demo_seed --allow-demo-data --db-path other.db
    python -m marketplace.demo_seed --allow-demo-data --reset-demo-passwords

`--allow-demo-data` is required: without it the command prints why and
exits with status 2 before opening, creating or changing any database. It
is for a **local development database only**. The flag only prevents
running the seed by accident; it does not make seeding a shared or
production database safe: the demo profiles, their IDs and login phones
are public in the source, and only the printed passwords protect their
accounts.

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

**Demo sign-ins.** The seed also gives every demo profile an ordinary
worker account, with the profile's fictional phone as its login phone, so a
demo worker signs in through the normal `POST /api/marketplace/auth/login`
— there is no demo login route or bypass. Each **new** account gets its own
random password (24 characters from `secrets`), printed once on stdout as
`phone=… password=…` and stored nowhere except as its hash; copy what you
need when it is printed. A rerun creates only missing accounts and never
changes or reprints an existing password. To get fresh passwords, run with
`--reset-demo-passwords` (only together with `--allow-demo-data`, which is
checked before any database or path is touched): every demo account gets a
new random password, printed once, and every session it had is signed out.
A disabled demo account stays disabled.

Only a demo profile's own account is ever created or reset: the profile
must have one of the fixed demo ids (no API can choose an id), still carry
its demo phone and bio prefix, and the account found through the profile
must be the account registered under that phone. If anything is ambiguous —
someone signed up with a demo phone, a demo profile's phone or bio was
edited, an account's phone no longer matches — the command changes nothing
and exits with status 1. Passwords are hashed before the database write
lock is taken, and all accounts are created or reset in one transaction,
so a failure leaves no partial batch. Demo credentials, like demo ids,
belong in a local development database only.

Demo workers can be requested because each has an account; a demo profile
whose account is missing or disabled is refused like any other
(`worker_not_requestable`).

`GET /api/marketplace/dev/demo-workers` returns only those seeded
profiles, with public fields only (no phone, no scores). The frontend no
longer uses it: the Worker Inbox opens only the signed-in worker's own
inbox, so a demo worker signs in with the phone and password the seed
command printed. It is not a worker directory, and listing a worker is
not signing in.

The endpoint is **disabled by default**, like the development `POST
/workers` and `POST /customers`: it answers 404 (`not_found`, no worker
data, and the database is not opened) unless the backend runs with
`MARKETPLACE_DEV_ENDPOINTS` set to exactly `1`. Any other value,
including `0`, `true` and `yes`, leaves it disabled. The variable is
read on every request. To enable it locally:

    MARKETPLACE_DEV_ENDPOINTS=1 python demo/app.py

Other methods on the path still answer 405.

Requests that already have a stored empty set keep it: Refresh reads the
stored set and never re-ranks. After seeding, press **Search again** on an
OPEN request's empty result: it POSTs a new set (the empty one stays
stored), and only a set with a new ID replaces the result on screen.

## Status and limitations

This is a **local development preview**, not a production-ready service.
It **must stay on loopback and must not be deployed publicly or on a shared
network.**

**Built.** The customer Marketplace page runs on the real marketplace
records and endpoints above, not on simulated research tasks:
- Service requests are created (idempotently, with pending-submission
  recovery across failures and reloads) and their recommendation sets are
  persisted.
- Customers can request a recommended or other eligible worker who can
  sign in, and can cancel a request while it is OPEN, REQUESTED or
  ACCEPTED.
- The Worker Inbox lets the requested worker accept or decline, and then
  complete the job; the backend lets only the signed-in, assigned worker
  do so (M4).
- Fictional demo workers can be seeded and discovered for local
  development (see "Demo workers").
- Customer and worker accounts with server-side sessions: signup, login,
  logout and `/auth/me` (see "Authentication"), with CSRF protection on
  every unsafe marketplace request.
- A frontend sign-in and signup page, a header showing who is signed in,
  and role-aware screens for the customer Marketplace and the Worker
  Inbox, which act for the signed-in customer and worker, with
  account-scoped request recovery.
- M5 hardening: loopback-client and Host checks, security headers, safe
  error and security-event logging, bounded password hashing, sign-in and
  signup limits, per-customer quotas, the decline cooldown, a live-session
  cap, version-4 idempotency keys and JSON nesting limits (see "Loopback,
  Host and logging" and "Abuse controls").
- Marketplace M6: an append-only lifecycle event ledger with
  worker-request attempts and recommendation attribution, and a read-only
  outcome report by model version (see "Lifecycle events" and "Outcome
  report").
- Marketplace M7: customer request history, the worker's own profile with
  changes-only editing, and worker availability with an inbox indicator;
  lost-session handling on the Marketplace, Your requests and Your profile
  pages; and recovery that keeps saved and pending records on inconclusive
  failures (see "Account pages (Marketplace M7)").
- Marketplace M8: accepted-job handoff. Acceptance requires the worker's
  explicit consent to share their profile contact phone, recorded per
  worker-request attempt (`marketplace/schema_handoff.sql`, additive) in the
  same transaction as the acceptance and its `accepted` event; a phone that
  changed after it was shown is refused with 409 `contact_phone_changed`,
  nothing changed, and needs fresh consent. The customer sees the assigned
  worker and, while the consented attempt is ACCEPTED, their contact phone;
  the worker sees the customer's name for that job, and their own history
  of completed jobs and jobs cancelled while assigned. Assignments made
  before the Marketplace M6 ledger are accepted without contact sharing.
  The frontend recovers from ambiguous acceptance outcomes (see
  "Accepted-job handoff API (Marketplace M8)").
- Marketplace M9: ratings and feedback. A customer rates each own
  COMPLETED request once — an integer score from 1 to 5 and an optional
  comment of up to 500 characters — in an immutable record
  (`marketplace/schema_feedback.sql`, additive). An identical resend is
  200 with the stored rating, a different one 409; the worker sees it in
  their job history. Ratings change no lifecycle, event, outcome report,
  contact disclosure or recommendation. The customer page reads an unknown
  outcome back and never resends by itself (see "Ratings and feedback").
  Its four browser flows are not yet manually verified.

**Not built / accepted limitations.**
- **Account-less and disabled workers** stay in the recommendation pool
  (ranking and eligibility are unchanged); they cannot be requested.
- **Two phones per worker.** A worker's `PATCH phone` changes the profile
  phone, not the account's login phone.
- Phone verification: a registered phone proves nothing, and signup's 409
  reveals that a phone is registered.
- Assigned workers see the request's `customer_id`, and since Marketplace
  M8 the customer's name for an accepted, consented job — never the
  customer's phone.
- Password change and recovery, account deletion and data export.
- Payments; public ratings, rating averages, worker replies and disputes
  (Marketplace M9's ratings are private to the customer and worker).
- Marketplace-derived ranking statistics: the ranker still uses synthetic
  price medians and empty-history priors (see "Recommendations"); the
  Marketplace M6 ledger is not read back into ranking.
- Off-policy evaluation of marketplace data: serving is deterministic and
  impressions are not logged, so the outcome report is descriptive only
  (see "Outcome report"). Attribution uses the latest stored set at request
  time, not the set the customer saw. Requests from before Marketplace M6
  have partial history.
- SQLite lock contention: a writer that cannot get the lock within 5 s
  answers 500 having written nothing. Request-worker and cancel now take the
  write lock up front, so they too can meet it.

**Deployment blockers** — still required before any shared-network or
public deployment:
- **TLS and a trusted reverse proxy**: HTTPS, the session cookie forced
  `Secure` under a `__Host-` name on a dedicated hostname, forwarded headers
  trusted only from that proxy (`ProxyFix` for exactly its hops), HSTS, and
  a Host allowlist and client-address policy for the real hostname — the
  current checks deliberately accept loopback only. A production WSGI
  server instead of Flask's development server.
- **A shared rate limiter**: the sign-in, signup, worker-request and
  cooldown limits are in memory, per process, and reset on restart.
- **Development routes**: `GET /dev/demo-workers`, `POST /workers` and
  `POST /customers` are gated behind `MARKETPLACE_DEV_ENDPOINTS=1` (off by
  default) but still registered; remove them, and never set the flag in a
  deployed environment. `python -m marketplace.demo_seed` needs
  `--allow-demo-data`, an accidental-use guard only; never run it against a
  shared database (demo IDs and phones are public).
- **Research CORS**: the research routes' `Access-Control-Allow-Origin: *`
  must be revisited; with it, any website can read research data from a
  running backend.
- **Logging**: log shipping, retention and access control, and an audit
  trail of account changes; today logs go to stderr only.
- **Account administration**: disabling accounts, revoking sessions and
  resetting passwords exist only as database functions (`db.disable_account`,
  `auth.revoke_all_sessions`, `db.set_account_password_hash`) with no
  operator tool; there is no retention or deletion of old requests,
  recommendation sets, idempotency rows, lifecycle events or revoked
  sessions (beyond the stale-session purge at sign-in).
- **Dependency pinning**: `requirements.txt` names unpinned packages and
  the backend has no lockfile (Flask ≥ 3.1 is required for the per-request
  body limit); the frontend has `package-lock.json` but `package.json`
  ranges.
- **Backup and recovery**: there is no backup, restore or migration
  procedure for `marketplace.db`.
- **Database**: SQLite (rollback journal, one writer at a time, 5 s busy
  timeout) is a local choice; a shared deployment needs a database and
  concurrency decision.
- Customer (M3) and worker (M4) authorization and the M5 controls are not
  deployment controls: everything above is still required.
