"""
marketplace/routes.py

The marketplace's Flask blueprint, mounted at /api/marketplace by
demo/app.py -- the only namespace that accepts writes; research routes stay
GET-only. Errors use the research API's `{"error", "message"}` shape, but
are handled here, never by changing demo/app.py's handlers.

Accounts and sessions are the /auth endpoints below (docs/marketplace.md,
"Authentication"). The CUSTOMER-owned endpoints (marked [C]) need a signed-in
customer account -- 401 not_authenticated without one, 403 wrong_role for a
worker account -- and act only for that account's own customer profile,
taken from the session: never from a URL, body or header. Another
customer's profile, request or idempotency key is answered exactly as one
that does not exist (404). Their responses are never cached.

The WORKER endpoints (marked [W]) need a signed-in worker account -- 401
not_authenticated without one, 403 wrong_role for a customer account -- and
act only for that account's own worker profile, taken from the session.
Another worker's profile or inbox is answered exactly as one that does not
exist (404); an action on a request not assigned to the signed-in worker is
404 service_request_not_found, before its status is looked at. Their
responses are never cached. POST /workers is development-only.

Abuse controls (docs/marketplace.md, "Abuse controls"): sign-in and signup
attempt limits and bounded password hashing (process-local), durable
per-customer quotas counted from the database (open and daily requests,
recommendation runs; live sessions in marketplace/auth.py), and a
process-local daily worker-request count and decline cooldown -- all in
marketplace/security.py or below. demo/app.py adds the app-wide Host and
loopback checks, security headers and the catch-all error log.

None of this makes the marketplace safe to deploy: it stays loopback-only
until TLS/proxy hardening, a shared limiter and the other deployment
controls in docs/marketplace.md exist.

    POST  /api/marketplace/auth/signup                              create an account + its profile, sign in
    POST  /api/marketplace/auth/login                               sign in (generic 401 on any failure)
    POST  /api/marketplace/auth/logout                              sign out (idempotent)
    GET   /api/marketplace/auth/me                                  the signed-in account and profile

    POST  /api/marketplace/workers                                  DEVELOPMENT: an account-less worker profile
                                                                    (404 unless MARKETPLACE_DEV_ENDPOINTS=1)
[W] GET   /api/marketplace/workers/<worker_id>                      the signed-in worker's own profile
[W] PATCH /api/marketplace/workers/<worker_id>                      update the signed-in worker's own profile
    POST  /api/marketplace/customers                                DEVELOPMENT: an account-less customer profile
                                                                    (404 unless MARKETPLACE_DEV_ENDPOINTS=1; never cached)
[C] GET   /api/marketplace/customers/<customer_id>                  the signed-in customer's own profile
[C] GET   /api/marketplace/customers/<customer_id>/service-requests the signed-in customer's own requests
[C] POST  /api/marketplace/service-requests                         create an OPEN request (optionally idempotent)
[C] GET   /api/marketplace/service-request-by-key                   own request created under an Idempotency-Key
[C] GET   /api/marketplace/service-requests/<request_id>            read one own request
[C] PATCH /api/marketplace/service-requests/<request_id>            edit an own OPEN request
[C] POST  /api/marketplace/service-requests/<request_id>/cancel     OPEN | REQUESTED | ACCEPTED -> CANCELLED
[C] POST  /api/marketplace/service-requests/<request_id>/recommendations  rank real workers (new set)
[C] GET   /api/marketplace/service-requests/<request_id>/recommendations  latest stored set
[C] POST  /api/marketplace/service-requests/<request_id>/request-worker   customer: OPEN -> REQUESTED
[W] POST  /api/marketplace/service-requests/<request_id>/accept           worker:   REQUESTED -> ACCEPTED
[W] POST  /api/marketplace/service-requests/<request_id>/decline          worker:   REQUESTED -> OPEN
[W] POST  /api/marketplace/service-requests/<request_id>/complete         worker:   ACCEPTED -> COMPLETED
[W] GET   /api/marketplace/workers/<worker_id>/service-requests           own REQUESTED/ACCEPTED requests
[C] GET   /api/marketplace/service-requests/<request_id>/assignment       own request's assigned worker; their contact
                                                                          phone once an accepted job's worker consented (M8)
[W] GET   /api/marketplace/workers/<worker_id>/service-requests/<request_id>/customer
                                                                          the customer's name for an own accepted,
                                                                          consented job (M8)
[W] GET   /api/marketplace/workers/<worker_id>/jobs                       own job history (M8), each job with its
                                                                          customer's rating or null (M9)
[C] POST  /api/marketplace/service-requests/<request_id>/rating           rate an own COMPLETED request, once (M9)
[C] GET   /api/marketplace/service-requests/<request_id>/rating           an own request's rating and can_rate (M9)
    GET   /api/marketplace/dev/demo-workers                               DEVELOPMENT: the seeded demo profiles only
                                                                          (404 unless MARKETPLACE_DEV_ENDPOINTS=1)

accept/decline/complete still take {"worker_id": ...} in the body, but only
as a check: it must be the signed-in worker's own id (else 403
worker_mismatch); the session decides who acts.

Recommendations use the research app's selected ranker (M10 LightGBM by
default; demo/app.py's MARKETPLACE_RANKING_STRATEGY), handed over through
`install_recommender` -- this module never builds, loads or
trains a model, and never triggers research world generation.

Records created here are marketplace records only: nothing here writes
simulator tasks, interactions, exposure, ground truth or experiment data.
"""

import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

from functools import wraps

from flask import Blueprint, current_app, g, jsonify, request, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from marketplace import auth, db, demo_seed, lifecycle, security
from marketplace.recommender import FEATURE_SET, RecommenderContext, request_snapshot
from marketplace.validation import (
    ValidationError, canonical_login_phone, normalize_login_phone, normalize_rating_comment, require_role,
    validate_customer, validate_password, validate_rating_score, validate_worker,
)

marketplace_bp = Blueprint("marketplace", __name__, url_prefix="/api/marketplace")

# Development endpoints answer 404 unless this is exactly "1" (read per request).
DEV_ENDPOINTS_ENV = "MARKETPLACE_DEV_ENDPOINTS"

WORKER_REQUIRED = ("name", "phone", "zone_id", "service_radius_km", "category_id", "years_experience", "price")
WORKER_OPTIONAL = ("bio", "skills", "availability", "verification_status")
# Everything a client may PATCH. verification_status is system-controlled:
# a client may send it at creation, but only as the default "unverified".
WORKER_PATCHABLE = (
    "name", "phone", "zone_id", "service_radius_km", "category_id", "years_experience", "price", "bio", "skills",
    "availability",
)
WORKER_READ_ONLY = ("id", "created_at", "verification_status")

CUSTOMER_REQUIRED = ("name", "phone", "zone_id")
CUSTOMER_READ_ONLY = ("id", "created_at")

SERVICE_REQUEST_REQUIRED = ("customer_id", "description", "zone_id")
SERVICE_REQUEST_OPTIONAL = ("category_id", "budget", "urgency")
SERVICE_REQUEST_PATCHABLE = db.SERVICE_REQUEST_EDITABLE_FIELDS
# Owned by the marketplace: a request's owner, its lifecycle state, the
# worker it went to and every timestamp.
SERVICE_REQUEST_READ_ONLY = (
    "id", "customer_id", "status", "requested_worker_id", "created_at", "requested_at", "accepted_at", "completed_at",
    "cancelled_at",
)

HTTP_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")

# The largest request body any marketplace route reads; bigger ones are 413.
MAX_REQUEST_BYTES = 16 * 1024
# The deepest object/array nesting a body may have (the top-level object is
# 1; a worker's `skills` list is 2). Deeper bodies are 400 malformed_request
# before anything walks them.
MAX_JSON_DEPTH = 4

# Durable per-customer quotas, counted from the database (docs/marketplace.md,
# "Abuse controls"). "Per day" is a rolling 24 hours.
QUOTA_WINDOW = timedelta(days=1)
MAX_OPEN_SERVICE_REQUESTS = 10
MAX_SERVICE_REQUESTS_PER_DAY = 30
RECOMMENDATION_COOLDOWN = timedelta(seconds=30)
MAX_RECOMMENDATIONS_PER_DAY = 100

# The sign-in session cookie: the raw token, HttpOnly, SameSite=Strict,
# Path=/, Max-Age = the session's absolute lifetime, and Secure only when
# the request itself arrived over HTTPS (request.is_secure -- forwarded
# headers are NOT trusted; no proxy configuration exists yet). A plain name
# for local HTTP development: a deployment needs M7's TLS/proxy setup,
# forced Secure and a __Host- name first.
SESSION_COOKIE = "mp_session"

# Unsafe methods are checked against browser Fetch Metadata (_check_fetch_metadata).
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
ALLOWED_FETCH_SITES = ("same-origin", "none")

# Signup bodies, per role: the account fields plus the role's own profile
# fields (db.ACCOUNT_PROFILE_*). Everything the marketplace owns -- ids,
# ownership, verification and account state -- is read-only.
SIGNUP_ACCOUNT_FIELDS = ("role", "phone", "password")
SIGNUP_READ_ONLY = (
    "id", "account_id", "customer_id", "worker_id", "verification_status", "disabled_at", "created_at",
    "updated_at", "password_hash", "login_phone", "phone_verified", "session_id",
)
LOGIN_FIELDS = ("phone", "password")

# Names the logical submission a POST /service-requests belongs to
# (docs/marketplace.md, "Idempotent creation"). Header only: keys never
# appear in URLs.
IDEMPOTENCY_HEADER = "Idempotency-Key"
REPLAYED_HEADER = "Idempotent-Replayed"

RECOMMENDER_CONFIG_KEY = "MARKETPLACE_RECOMMENDER"

# The customer-owned endpoints: each needs a signed-in customer account and
# acts only on that customer's own records (require_account("customer")),
# and none of their responses is ever cached.
CUSTOMER_ENDPOINTS = frozenset(f"marketplace.{name}" for name in (
    "get_customer", "list_customer_service_requests", "create_service_request", "get_service_request_by_key",
    "get_service_request", "update_service_request", "cancel_service_request", "create_recommendations",
    "get_recommendations", "request_worker", "get_service_request_assignment", "create_service_request_rating",
    "get_service_request_rating",
))

# The worker endpoints: the profile, inbox and action routes need a
# signed-in worker account and act only for that account's own worker
# profile (require_account("worker")); POST /workers is development-only.
# None of their responses is ever cached either.
WORKER_ENDPOINTS = frozenset(f"marketplace.{name}" for name in (
    "create_worker", "get_worker", "update_worker", "list_worker_service_requests", "accept_service_request",
    "decline_service_request", "complete_service_request", "get_accepted_job_customer", "list_worker_jobs",
))

# What a customer may see of a worker they have not hired: the profile
# without contact details (no phone). Only the worker themself reads the
# full profile (GET /workers/<id>).
PUBLIC_WORKER_FIELDS = (
    "id", "name", "zone_id", "service_radius_km", "category_id", "years_experience", "price", "bio",
    "verification_status", "availability", "skills",
)


def install_recommender(app, *, ranker=None, fitted_price_state=None, detour_factor=None, taxonomy=None, zones=None,
                        model_version=None, feature_set=FEATURE_SET) -> None:
    """Hand the research app's already-built recommender state to the
    marketplace. Called by demo/app.py once its research context exists;
    called with no arguments it removes it again (recommendations -> 503)."""
    if ranker is None:
        app.config.pop(RECOMMENDER_CONFIG_KEY, None)
        return
    app.config[RECOMMENDER_CONFIG_KEY] = RecommenderContext(
        ranker=ranker, fitted_price_state=fitted_price_state, detour_factor=detour_factor, taxonomy=taxonomy,
        zones=zones, model_version=model_version, feature_set=feature_set,
    )


class ApiError(Exception):
    """A client error with its HTTP status, error code and message, and
    optionally the seconds a client should wait (a Retry-After header)."""

    def __init__(self, status: int, error: str, message: str, *, retry_after: int | None = None):
        super().__init__(message)
        self.status, self.error, self.message, self.retry_after = status, error, message, retry_after


@marketplace_bp.before_request
def _limit_request_body():
    # Per request (Flask >= 3.1), so the research routes are unaffected.
    request.max_content_length = MAX_REQUEST_BYTES


@marketplace_bp.before_request
def _check_fetch_metadata():
    """CSRF defence for every unsafe marketplace request, from headers alone
    (no database access). Browsers send Sec-Fetch-Site on every request: only
    "same-origin" (our own page, through the same-origin proxy) and "none"
    (typed by the user) are accepted -- "same-site" is refused too, since
    every localhost port is the same site. A request with an Origin but no
    Sec-Fetch-Site is a browser this policy cannot vouch for, so it is
    refused. With neither header the caller is not a browser and carries no
    ambient cookies. Values are matched exactly: no trimming or case folding.
    CORS is unchanged and is not authorization."""
    if request.method in SAFE_METHODS:
        return None
    site = request.headers.get("Sec-Fetch-Site")
    if site is None and "Origin" not in request.headers:
        return None
    if site in ALLOWED_FETCH_SITES:
        return None
    security.log_security_event("cross_origin_request_refused", status=403)
    response = jsonify({
        "error": "cross_origin_request",
        "message": "this request must come from the marketplace's own pages",
    })
    return response, 403


@marketplace_bp.errorhandler(RequestEntityTooLarge)
def _handle_request_too_large(_exc: RequestEntityTooLarge):
    # Registered here: demo/app.py's catch-all would otherwise make it a 500.
    return jsonify({
        "error": "request_too_large", "message": f"request body must be at most {MAX_REQUEST_BYTES} bytes",
    }), 413


@marketplace_bp.errorhandler(ApiError)
def _handle_api_error(exc: ApiError):
    response = jsonify({"error": exc.error, "message": exc.message})
    if exc.retry_after is not None:
        response.headers["Retry-After"] = str(exc.retry_after)
    return response, exc.status


@marketplace_bp.errorhandler(security.HashCapacityExceeded)
def _handle_hash_capacity(_exc: security.HashCapacityExceeded):
    # Every password-hashing slot stayed busy: refuse rather than queue.
    security.log_security_event("password_hash_capacity_exhausted", status=503)
    response = jsonify({"error": "server_busy", "message": "the server is busy; please try again shortly"})
    response.headers["Retry-After"] = str(security.HASH_BUSY_RETRY_AFTER_SECONDS)
    return response, 503


@marketplace_bp.errorhandler(ValidationError)
def _handle_validation_error(exc: ValidationError):
    return jsonify({"error": "invalid_field", "message": str(exc)}), 400


@marketplace_bp.errorhandler(db.NotFound)
def _handle_not_found(exc: db.NotFound):
    return jsonify({"error": exc.code, "message": str(exc)}), 404


@marketplace_bp.errorhandler(db.Conflict)
def _handle_conflict(exc: db.Conflict):
    return jsonify({"error": exc.code, "message": str(exc)}), 409


@marketplace_bp.errorhandler(lifecycle.InvalidTransition)
def _handle_invalid_transition(exc: lifecycle.InvalidTransition):
    return jsonify({"error": "invalid_transition", "message": str(exc)}), 409


@marketplace_bp.errorhandler(sqlite3.Error)
def _handle_database_error(exc: sqlite3.Error):
    # Never echo SQLite's own message (table/column names, constraint text)
    # -- to the client or the log; the log gets its class and stack frames.
    security.log_unexpected_exception(exc, category="database_error")
    return jsonify({"error": "internal_error", "message": "an unexpected server error occurred"}), 500


def _only(rule: str, allowed: tuple) -> None:
    """Answer every other HTTP method on `rule` with a JSON 405. Without
    this, Werkzeug's MethodNotAllowed would reach demo/app.py's catch-all
    handler (a 500) -- which this module must not change."""
    rejected = [method for method in HTTP_METHODS if method not in allowed]

    def method_not_allowed(**_kwargs):
        response = jsonify({
            "error": "method_not_allowed",
            "message": f"{request.method} is not supported on {request.path}; allowed: {', '.join(allowed)}",
        })
        response.headers["Allow"] = ", ".join(allowed)
        return response, 405

    marketplace_bp.add_url_rule(
        rule, endpoint=f"method_not_allowed:{rule}", view_func=method_not_allowed, methods=rejected,
        provide_automatic_options=False,
    )


def _json_object() -> dict:
    try:
        body = request.get_json(silent=True)
    except RecursionError:  # nesting beyond the JSON decoder's own limit
        body = None
    if not isinstance(body, dict):
        raise ApiError(400, "malformed_request", "request body must be a JSON object")
    if security.nesting_exceeds(body, MAX_JSON_DEPTH):
        raise ApiError(400, "malformed_request", f"request body nests objects or arrays more than {MAX_JSON_DEPTH} deep")
    return body


def _reject_unknown_fields(body: dict, allowed: tuple, read_only_fields: tuple) -> None:
    read_only = sorted(set(body) & (set(read_only_fields) - set(allowed)))
    if read_only:
        raise ApiError(400, "read_only_field", f"field(s) {read_only} are set by the marketplace, not by clients")
    unknown = sorted(set(body) - set(allowed))
    if unknown:
        raise ApiError(400, "unknown_field", f"unknown field(s) {unknown}; allowed: {list(allowed)}")


def _require_fields(body: dict, required: tuple) -> None:
    missing = [field for field in required if field not in body]
    if missing:
        raise ApiError(400, "missing_fields", f"missing required field(s) {missing}")


def _customer_or_404(conn, customer_id: str) -> dict:
    customer = db.get_customer(conn, customer_id)
    if customer is None:
        raise ApiError(404, "customer_not_found", f"no customer with id {customer_id!r}")
    return customer


def _require_open(service_request: dict, action: str) -> None:
    if service_request["status"] != lifecycle.OPEN:
        raise ApiError(
            409, "request_not_open", f"only an OPEN request can be {action}; this one is {service_request['status']}",
        )


def _no_body_fields() -> None:
    """Action endpoints take no body, or an empty JSON object.

    With no JSON body to force a CORS preflight, another site's page could
    send these POSTs as "simple" requests (a form post, or a no-cors fetch
    with no body). So a declared Content-Type must be JSON, and a browser
    request -- any request with an Origin header, which browsers send on
    every POST -- must declare it: a cross-origin JSON POST is preflighted
    and refused. A non-browser client may still POST with no body at all.
    This blocks cross-site triggering only; it is not authentication."""
    if (request.mimetype or "Origin" in request.headers) and not request.is_json:
        raise ApiError(415, "unsupported_media_type", "send no body, or an empty JSON object with Content-Type: application/json")
    if request.get_data():
        _reject_unknown_fields(_json_object(), (), SERVICE_REQUEST_READ_ONLY)


def _recommender() -> RecommenderContext:
    recommender = current_app.config.get(RECOMMENDER_CONFIG_KEY)
    if recommender is None:
        raise ApiError(503, "recommender_unavailable", "The recommendation system is not ready.")
    return recommender


def _recommendations_json(conn, service_request: dict, recommendation_set: dict) -> dict:
    """The customer-facing view: worker profiles in the stored rank order.
    Scores, features and the request snapshot stay in the database."""
    return {
        "request": service_request,
        "recommendation_set": {
            field: recommendation_set[field] for field in ("id", "model_version", "generated_at", "candidate_count")
        },
        "workers": [
            {"rank": row["rank"], "worker": _public_worker(db.get_worker(conn, row["worker_id"]))}
            for row in recommendation_set["recommendations"]
        ],
    }


def _public_worker(worker: dict) -> dict:
    return {field: worker[field] for field in PUBLIC_WORKER_FIELDS}


def _worker_id_body() -> str:
    """The body of a hiring action: exactly {"worker_id": "..."}."""
    body = _json_object()
    _reject_unknown_fields(body, ("worker_id",), SERVICE_REQUEST_READ_ONLY)
    _require_fields(body, ("worker_id",))
    return body["worker_id"]


def _created(record: dict, endpoint: str, **url_values):
    response = jsonify(record)
    response.headers["Location"] = url_for(endpoint, **url_values)
    return response, 201


def _worker_or_404(conn, worker_id: str) -> dict:
    worker = db.get_worker(conn, worker_id)
    if worker is None:
        raise ApiError(404, "worker_not_found", f"no worker with id {worker_id!r}")
    return worker


def _idempotency_key(*, required: bool) -> str | None:
    """The request's Idempotency-Key as a lowercase canonical UUID; None
    when it is absent and not required. Any other form (braces, urn:,
    missing hyphens, whitespace) is rejected rather than guessed at."""
    raw = request.headers.get(IDEMPOTENCY_HEADER)
    if raw is None:
        if required:
            raise ApiError(400, "missing_idempotency_key", f"the {IDEMPOTENCY_HEADER} header is required")
        return None
    try:
        key = str(uuid.UUID(raw))
    except ValueError:
        key = None
    if key is None or key != raw.lower():
        raise ApiError(400, "invalid_idempotency_key", f"the {IDEMPOTENCY_HEADER} header must be a UUID")
    return key


def _is_random_uuid(key: str) -> bool:
    """A version-4, RFC 4122-variant UUID (what crypto.randomUUID makes).
    Only these may create a request; any other UUID -- the nil UUID, a
    time-based v1 -- may only replay a request already committed under it."""
    parsed = uuid.UUID(key)
    return parsed.version == 4 and parsed.variant == uuid.RFC_4122


def _check_scalar_fields(body: dict) -> None:
    """Every create-body value is a JSON scalar (string, number, boolean or
    null) -- checked before the body is fingerprinted, so nothing nested is
    ever walked. No legitimate body was ever committed otherwise: each
    field's own rules need a scalar."""
    for field, value in body.items():
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise ValidationError(f"{field} must be a string, number, boolean or null")


def _utc_now() -> datetime:
    """The clock request and recommendation timestamps are stored with
    (db._now, the recommender's as_of) -- so quota windows compare like with
    like. Session times keep using auth.utc_now."""
    return datetime.now(timezone.utc)


def _seconds_until(moment: datetime, now: datetime) -> int:
    """Whole seconds (at least 1) from `now` until `moment`."""
    return max(1, int((moment - now).total_seconds() + 0.999))


def _quota_exceeded(status: int, error: str, message: str, *, limit: str, retry_after: int | None) -> ApiError:
    security.log_security_event("quota_exceeded", limit=limit, status=status, retry_after=retry_after)
    return ApiError(status, error, message, retry_after=retry_after)


def _check_service_request_quotas(conn, customer_id: str, now: datetime) -> None:
    """At most MAX_OPEN_SERVICE_REQUESTS OPEN requests, and at most
    MAX_SERVICE_REQUESTS_PER_DAY created in the last 24 hours, per customer
    -- counted from the database, under the caller's write lock."""
    if db.count_open_service_requests(conn, customer_id) >= MAX_OPEN_SERVICE_REQUESTS:
        raise _quota_exceeded(
            409, "too_many_open_requests",
            f"you already have {MAX_OPEN_SERVICE_REQUESTS} open requests; cancel one or wait for a worker first",
            limit="open_service_requests", retry_after=None,
        )
    count, oldest = db.service_requests_created_since(conn, customer_id, now - QUOTA_WINDOW)
    if count >= MAX_SERVICE_REQUESTS_PER_DAY:
        # The window frees up when enough of its oldest requests leave it;
        # MIN(created_at) bounds that from below.
        retry_after = _seconds_until(datetime.fromisoformat(oldest) + QUOTA_WINDOW, now)
        raise _quota_exceeded(
            429, "daily_request_limit",
            f"at most {MAX_SERVICE_REQUESTS_PER_DAY} requests can be created in 24 hours",
            limit="service_requests_per_day", retry_after=retry_after,
        )


def _check_recommendation_quotas(conn, request_id: str, customer_id: str, now: datetime) -> None:
    """At most one recommendation run per request per RECOMMENDATION_COOLDOWN,
    and MAX_RECOMMENDATIONS_PER_DAY per customer in the last 24 hours --
    counted from the stored recommendation sets."""
    latest = db.latest_recommendation_generated_at(conn, request_id)
    if latest is not None:
        ready_at = datetime.fromisoformat(latest) + RECOMMENDATION_COOLDOWN
        if ready_at > now:
            raise _quota_exceeded(
                429, "recommendation_cooldown",
                f"recommendations for one request can be generated at most once every "
                f"{int(RECOMMENDATION_COOLDOWN.total_seconds())} seconds",
                limit="recommendation_cooldown", retry_after=_seconds_until(ready_at, now),
            )
    count, oldest = db.recommendation_sets_since(conn, customer_id, now - QUOTA_WINDOW)
    if count >= MAX_RECOMMENDATIONS_PER_DAY:
        raise _quota_exceeded(
            429, "daily_recommendation_limit",
            f"at most {MAX_RECOMMENDATIONS_PER_DAY} recommendation searches can be run in 24 hours",
            limit="recommendations_per_day",
            retry_after=_seconds_until(datetime.fromisoformat(oldest) + QUOTA_WINDOW, now),
        )


def _check_new_service_request_fields(body: dict) -> None:
    _reject_unknown_fields(body, SERVICE_REQUEST_REQUIRED + SERVICE_REQUEST_OPTIONAL, SERVICE_REQUEST_READ_ONLY)
    _require_fields(body, SERVICE_REQUEST_REQUIRED)


def _idempotency_key_reused() -> ApiError:
    # The one answer for a committed key this POST may not replay: another
    # body, or another customer's request (never told apart).
    return ApiError(
        409, "idempotency_key_reused",
        f"this {IDEMPOTENCY_HEADER} was already used to create a request with a different body",
    )


# Identity -------------------------------------------------------------------

_UNRESOLVED = object()


def current_identity() -> auth.Identity | None:
    """The signed-in identity behind this request's session cookie, or None.
    Resolved lazily -- only routes that ask open the database -- and once per
    request (cached on flask.g). A missing cookie or a malformed token is
    anonymous without any database access; a database error propagates (a
    500), it never reads as anonymous. A presented cookie that does not
    resolve is cleared on the way out."""
    identity = g.get("_mp_identity", _UNRESOLVED)
    if identity is not _UNRESOLVED:
        return identity
    token = request.cookies.get(SESSION_COOKIE)
    identity = None
    if auth.is_well_formed_token(token):
        db.init_db()
        with db.transaction() as conn:
            identity = auth.resolve_session(conn, token, now=auth.utc_now())
    if token is not None and identity is None:
        g._mp_clear_session_cookie = True
    g._mp_identity = identity
    return identity


def _auth_error(status: int, error: str, message: str):
    response = jsonify({"error": error, "message": message})
    response.headers["Cache-Control"] = "no-store"
    return response, status


def require_account(*roles: str):
    """Route decorator: 401 not_authenticated without a valid session, 403
    wrong_role when `roles` are given and the account has another role.
    Returns its own responses (no blueprint error handler needed), before
    the view reads its body or touches any business record."""
    for role in roles:
        require_role(role)

    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            identity = current_identity()
            if identity is None:
                return _auth_error(401, "not_authenticated", "sign in to continue")
            if roles and identity.role not in roles:
                return _auth_error(403, "wrong_role", f"this needs a {' or '.join(roles)} account")
            return view(*args, **kwargs)
        return wrapped
    return decorator


def _current_customer_id() -> str:
    """The signed-in customer's own profile id -- the only customer a
    customer route ever acts for. Only behind require_account("customer"),
    which has already resolved the identity (so no database access here)."""
    return current_identity().customer_id


def _require_own_customer_id(customer_id: str) -> None:
    """Another customer's id gets exactly the 404 a nonexistent one does,
    without that profile ever being looked up."""
    if customer_id != _current_customer_id():
        raise ApiError(404, "customer_not_found", f"no customer with id {customer_id!r}")


def _current_worker_id() -> str:
    """The signed-in worker's own profile id -- the only worker a worker
    route ever acts for. Only behind require_account("worker"), which has
    already resolved the identity (so no database access here)."""
    return current_identity().worker_id


def _require_own_worker_id(worker_id: str) -> None:
    """Another worker's id gets exactly the 404 a nonexistent one does,
    without that profile ever being looked up."""
    if worker_id != _current_worker_id():
        raise ApiError(404, "worker_not_found", f"no worker with id {worker_id!r}")


def _acting_worker_id() -> str:
    """The body of a worker action: exactly {"worker_id": "..."}, which must
    be the signed-in worker's own id -- a check only, before any database
    access; the session decides who acts."""
    worker_id = _worker_id_body()
    if worker_id != _current_worker_id():
        raise ApiError(403, "worker_mismatch", "worker_id must be the signed-in worker's own id")
    return worker_id


def _accept_body() -> tuple[str, bool, str | None]:
    """The body of an accept: {"worker_id": "...", "share_contact": true,
    "contact_phone": "..."} or {"worker_id": "...", "share_contact": false}
    (share_contact optional, false when omitted). worker_id must be the
    signed-in worker's own id -- checked, like every worker action, before
    any database access. share_contact is the worker's explicit consent to
    share their profile contact phone with this request's customer, and
    contact_phone (required with true, refused otherwise) the exact number
    they were shown and agreed to share."""
    body = _json_object()
    _reject_unknown_fields(body, ("worker_id", "share_contact", "contact_phone"), SERVICE_REQUEST_READ_ONLY)
    _require_fields(body, ("worker_id",))
    share_contact = body.get("share_contact", False)
    if not isinstance(share_contact, bool):
        raise ApiError(400, "invalid_field", "share_contact must be true or false")
    contact_phone = body.get("contact_phone")
    if share_contact:
        _require_fields(body, ("contact_phone",))
        if not isinstance(contact_phone, str) or not contact_phone:
            raise ApiError(400, "invalid_field", "contact_phone must be the profile contact phone you agreed to share")
    elif "contact_phone" in body:
        raise ApiError(400, "invalid_field", "contact_phone is only sent with share_contact: true")
    if body["worker_id"] != _current_worker_id():
        raise ApiError(403, "worker_mismatch", "worker_id must be the signed-in worker's own id")
    return body["worker_id"], share_contact, contact_phone


def _require_dev_endpoints() -> None:
    """Development-only routes answer 404 unless MARKETPLACE_DEV_ENDPOINTS
    is exactly "1" (read per request), before anything else is read."""
    if os.environ.get(DEV_ENDPOINTS_ENV) != "1":
        raise ApiError(404, "not_found", f"{request.path} is not available")


def _owned_service_request_or_404(conn, request_id: str) -> dict:
    """The signed-in customer's own request, or the 404 a nonexistent one
    gets -- another customer's request is indistinguishable from none, so
    this runs before any status, worker or recommender check."""
    service_request = db.get_service_request_for_customer(conn, request_id, _current_customer_id())
    if service_request is None:
        raise ApiError(404, "service_request_not_found", f"no service request with id {request_id!r}")
    return service_request


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@marketplace_bp.get("/health")
def health():
    """Liveness only -- never opens the marketplace database."""
    return jsonify({"status": "ok", "service": "marketplace"})


@marketplace_bp.post("/workers")
def create_worker():
    """DEVELOPMENT ONLY (404 unless MARKETPLACE_DEV_ENDPOINTS=1): an
    account-less worker profile, which no session can act for. Real workers
    sign up (POST /auth/signup), which creates the profile with its account.
    Profiles created here, or before accounts existed, still enter the
    recommendation pool."""
    _require_dev_endpoints()
    body = _json_object()
    _reject_unknown_fields(body, WORKER_REQUIRED + WORKER_OPTIONAL, WORKER_READ_ONLY)
    _require_fields(body, WORKER_REQUIRED)
    if body.get("verification_status") == "verified":
        raise ApiError(400, "read_only_field", "verification_status is set by the marketplace; new workers start unverified")

    db.init_db()
    with db.transaction() as conn:
        worker = db.create_worker(conn, **body)
    return _created(worker, ".get_worker", worker_id=worker["id"])


@marketplace_bp.get("/workers/<worker_id>")
@require_account("worker")
def get_worker(worker_id: str):
    """The signed-in worker's own full profile (phone included) only."""
    _require_own_worker_id(worker_id)
    db.init_db()
    with db.transaction() as conn:
        return jsonify(_worker_or_404(conn, worker_id))


@marketplace_bp.patch("/workers/<worker_id>")
@require_account("worker")
def update_worker(worker_id: str):
    """The signed-in worker edits their own profile. A new `phone` changes
    the profile's phone only, never the account's login phone."""
    _require_own_worker_id(worker_id)
    body = _json_object()
    _reject_unknown_fields(body, WORKER_PATCHABLE, WORKER_READ_ONLY)
    if not body:
        raise ApiError(400, "empty_update", f"PATCH needs at least one of {list(WORKER_PATCHABLE)}")
    if "skills" in body and body["skills"] is None:
        raise ValidationError("skills must be a list of skill ids; send [] to clear them")

    db.init_db()
    with db.transaction() as conn:
        _worker_or_404(conn, worker_id)
        return jsonify(db.update_worker(conn, worker_id, **body))


# Customers ------------------------------------------------------------------

@marketplace_bp.post("/customers")
def create_customer():
    """DEVELOPMENT ONLY (404 unless MARKETPLACE_DEV_ENDPOINTS=1): an
    account-less customer profile, which no session can act for. Real
    customers sign up (POST /auth/signup). Never cached."""
    _require_dev_endpoints()
    body = _json_object()
    _reject_unknown_fields(body, CUSTOMER_REQUIRED, CUSTOMER_READ_ONLY)
    _require_fields(body, CUSTOMER_REQUIRED)

    db.init_db()
    with db.transaction() as conn:
        customer = db.create_customer(conn, **body)
    return _created(customer, ".get_customer", customer_id=customer["id"])


@marketplace_bp.get("/customers/<customer_id>")
@require_account("customer")
def get_customer(customer_id: str):
    """The signed-in customer's own profile only."""
    _require_own_customer_id(customer_id)
    db.init_db()
    with db.transaction() as conn:
        return jsonify(_customer_or_404(conn, customer_id))


@marketplace_bp.get("/customers/<customer_id>/service-requests")
@require_account("customer")
def list_customer_service_requests(customer_id: str):
    """Only the signed-in customer's own requests -- there is deliberately
    no endpoint that lists every customer's requests."""
    _require_own_customer_id(customer_id)
    db.init_db()
    with db.transaction() as conn:
        _customer_or_404(conn, customer_id)
        service_requests = db.list_service_requests_for_customer(conn, customer_id)
    return jsonify({"customer_id": customer_id, "count": len(service_requests), "service_requests": service_requests})


# Service requests -------------------------------------------------------------

@marketplace_bp.post("/service-requests")
@require_account("customer")
def create_service_request():
    """Always created OPEN, for the signed-in customer; status and the
    requested worker are never client-supplied. The body still carries
    customer_id, but only as a check: the owner is always the session's
    customer, never the submitted value.

    With an Idempotency-Key header the create is idempotent: the key names
    one logical submission, and every POST carrying it converges on one
    request. In order --

      0. a signed-in customer       -> 401 not_authenticated / 403 wrong_role
      1. header syntax              -> 400 invalid_idempotency_key
      2. body is a JSON object      -> 400 malformed_request
      3. a body customer_id other than the session's customer
                                    -> 403 customer_mismatch (no database
                                       access: whether that customer
                                       exists is never looked up)
      4. every body value is a JSON scalar
                                    -> 400 invalid_field (before the body is
                                       fingerprinted; header present only)
      5. BEGIN IMMEDIATE, look the key up (under the write lock):
         - found, another customer's request
                                    -> 409 idempotency_key_reused (checked
           before the fingerprint, and the same answer as a different
           body: nothing of that request is replayed or revealed)
         - found, same fingerprint  -> 200, the request as it is now
           (Idempotent-Replayed: true; nothing is re-validated, so a
           committed key replays even if validation rules change -- and
           even if it is not a version-4 UUID)
         - found, other fingerprint -> 409 idempotency_key_reused
      6. key not found: it must be a version-4 UUID (400
         invalid_idempotency_key); permitted and required fields (400
         unknown_field / read_only_field / missing_fields), field values
         (400 invalid_field); the customer's quotas (409
         too_many_open_requests, 429 daily_request_limit)
      7. insert the request and its idempotency row, commit -> 201

    Steps 0-4 say nothing about whether the key is in use. A 400 or quota
    refusal from step 6 means the key had no request while this POST held
    the lock and nothing was written. Without the header the create is not
    idempotent; steps 0, 2, 3, 6 (without the key rule) and 7 still apply,
    also under BEGIN IMMEDIATE so the quota count cannot race."""
    customer_id = _current_customer_id()
    idempotency_key = _idempotency_key(required=False)
    body = _json_object()
    if "customer_id" in body and body["customer_id"] != customer_id:
        raise ApiError(403, "customer_mismatch", "customer_id must be the signed-in customer's own id")
    if idempotency_key is None:
        _check_new_service_request_fields(body)
        db.init_db()
        with db.transaction(immediate=True) as conn:
            _check_service_request_quotas(conn, customer_id, _utc_now())
            service_request = db.create_service_request(
                conn, **(body | {"customer_id": customer_id, "actor_role": db.ACTOR_CUSTOMER}),
            )
        return _created(service_request, ".get_service_request", request_id=service_request["id"])

    # The body's customer_id is the session's (or absent), so legitimate
    # bodies fingerprint exactly as they always have.
    _check_scalar_fields(body)
    payload_sha256 = db.service_request_fingerprint(body)
    db.init_db()
    with db.transaction(immediate=True) as conn:
        existing = db.get_idempotency_record(conn, idempotency_key)
        if existing is None:
            if not _is_random_uuid(idempotency_key):
                raise ApiError(
                    400, "invalid_idempotency_key", f"a new {IDEMPOTENCY_HEADER} must be a version-4 (random) UUID",
                )
            _check_new_service_request_fields(body)
            _check_service_request_quotas(conn, customer_id, _utc_now())
            service_request = db.create_keyed_service_request(
                conn, idempotency_key=idempotency_key, payload_sha256=payload_sha256,
                **(body | {"customer_id": customer_id, "actor_role": db.ACTOR_CUSTOMER}),
            )
        else:
            service_request = db.get_service_request_for_customer(conn, existing["request_id"], customer_id)
            if service_request is None or existing["payload_sha256"] != payload_sha256:
                raise _idempotency_key_reused()
    if existing is None:
        return _created(service_request, ".get_service_request", request_id=service_request["id"])
    response = jsonify(service_request)
    response.headers["Location"] = url_for(".get_service_request", request_id=service_request["id"])
    response.headers[REPLAYED_HEADER] = "true"
    return response, 200


@marketplace_bp.get("/service-request-by-key")
@require_account("customer")
def get_service_request_by_key():
    """The signed-in customer's request created under the Idempotency-Key
    header's key, as it is now; 404 idempotency_key_not_found if none is
    committed -- and, identically, if the key's request is another
    customer's.

    A plain read, deliberately without a lock: it sees only committed rows,
    and no lock could know about a POST still in transit. A 404 therefore
    means only "nothing committed under this key for you yet" -- never that
    a delayed POST carrying it cannot still arrive and commit. Clients must
    keep the key and retry the same POST, not start over with a new one.
    (A retried POST with another customer's key is a 409, never a replay.)"""
    idempotency_key = _idempotency_key(required=True)
    db.init_db()
    with db.transaction() as conn:
        service_request = db.get_service_request_by_idempotency_key_for_customer(
            conn, idempotency_key, _current_customer_id(),
        )
    if service_request is None:
        raise ApiError(404, "idempotency_key_not_found", f"no request has been created under this {IDEMPOTENCY_HEADER}")
    return jsonify(service_request)


# Authentication -----------------------------------------------------------------

def _set_session_cookie(response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE, token, max_age=int(auth.SESSION_LIFETIME.total_seconds()), path="/",
        secure=request.is_secure, httponly=True, samesite="Strict",
    )


def _clear_session_cookie(response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/", secure=request.is_secure, httponly=True, samesite="Strict")


@marketplace_bp.after_request
def _never_cache_private_responses(response):
    # Every answer of a customer or worker endpoint, successes and errors
    # alike: they carry one account's private records.
    if request.endpoint in CUSTOMER_ENDPOINTS or request.endpoint in WORKER_ENDPOINTS:
        response.headers["Cache-Control"] = "no-store"
    # The development POST /customers (and its 405s): it echoes a phone.
    elif request.url_rule is not None and request.url_rule.rule == f"{marketplace_bp.url_prefix}/customers":
        response.headers["Cache-Control"] = "no-store"
    return response


@marketplace_bp.after_request
def _authentication_response_headers(response):
    """No authentication response is ever cached (errors included); a logout
    that passed its body check clears the cookie -- even when the database
    then failed and the response says so; and a presented cookie that did
    not resolve is cleared, unless this response sets a new one. A request
    refused before the logout view's body check (CSRF, content type, size)
    is never one of these: it changes nothing, the cookie included."""
    if request.path.startswith(f"{marketplace_bp.url_prefix}/auth/"):
        response.headers["Cache-Control"] = "no-store"
    sets_cookie = any(header.startswith(f"{SESSION_COOKIE}=") for header in response.headers.getlist("Set-Cookie"))
    if not sets_cookie and (g.get("_mp_logout_accepted") or g.get("_mp_clear_session_cookie")):
        _clear_session_cookie(response)
    return response


def _account_json(account: dict) -> dict:
    """The account as the client may see it: no password hash, no login
    phone (the client already knows it, and it is not verified), no state."""
    return {"id": account["id"], "role": account["role"], "phone_verified": False, "created_at": account["created_at"]}


def _profile_json(conn, account: dict) -> dict:
    """Only what the signed-in UI needs to show; never the phone."""
    if account["role"] == "customer":
        customer = db.get_customer(conn, account["customer_id"])
        return {field: customer[field] for field in ("id", "name", "zone_id")}
    worker = db.get_worker(conn, account["worker_id"])
    fields = ("id", "name", "zone_id", "category_id", "availability", "verification_status")
    return {field: worker[field] for field in fields}


def _signed_in(conn, account_id: str) -> dict:
    account = db.get_account(conn, account_id)
    return {"account": _account_json(account), "profile": _profile_json(conn, account)}


def _signup_profile(role: str, login_phone: str, body: dict) -> dict:
    """The role's profile fields from a signup body, fully validated before
    any password hashing (invalid input must not cost a hash)."""
    fields = db.ACCOUNT_PROFILE_REQUIRED[role] + db.ACCOUNT_PROFILE_OPTIONAL[role]
    profile = {field: body[field] for field in fields if field in body}
    if role == "customer":
        validate_customer({"phone": login_phone, **profile})
    else:
        worker = {"bio": None, "verification_status": "unverified", "availability": "available", "phone": login_phone}
        worker |= {field: value for field, value in profile.items() if field != "skills"}
        validate_worker(worker, profile.get("skills", []))
    return profile


def _too_many_attempts(event: str, retry_after: int) -> ApiError:
    security.log_security_event(event, status=429, retry_after=retry_after)
    return ApiError(
        429, "too_many_attempts", "too many attempts; please wait before trying again", retry_after=retry_after,
    )


def _client_address() -> str:
    """The connecting address only: forwarded headers are never trusted
    (and demo/app.py refuses any non-loopback client)."""
    return request.remote_addr or ""


@marketplace_bp.post("/auth/signup")
def signup():
    """A new customer or worker account with its new profile, signed in.
    At most security.SIGNUPS_PER_IP attempts per client address per hour
    (429 too_many_attempts, Retry-After; process-local). Every field is
    validated first, a phone already registered is refused (409) without
    hashing, the password is hashed in a bounded slot (503 server_busy when
    none frees up) before the write lock is taken, and account, profile and
    session are created in one transaction -- which still refuses a phone
    registered meanwhile. The cookie is set only after it commits."""
    retry_after = security.STATE.signup_ip.try_acquire(_client_address())
    if retry_after:
        raise _too_many_attempts("signup_rate_limited", retry_after)
    body = _json_object()
    _require_fields(body, ("role",))
    require_role(body["role"])
    role = body["role"]
    allowed = SIGNUP_ACCOUNT_FIELDS + db.ACCOUNT_PROFILE_REQUIRED[role] + db.ACCOUNT_PROFILE_OPTIONAL[role]
    _reject_unknown_fields(body, allowed, SIGNUP_READ_ONLY)
    _require_fields(body, SIGNUP_ACCOUNT_FIELDS + db.ACCOUNT_PROFILE_REQUIRED[role])
    login_phone = normalize_login_phone(body["phone"])
    profile = _signup_profile(role, login_phone, body)
    validate_password(body["password"])  # before the phone check: invalid input costs no lookup either

    db.init_db()
    with db.transaction() as conn:  # a cheap read; the 409 already says this much
        if db.get_account_by_login_phone(conn, login_phone) is not None:
            raise db.Conflict("phone_already_registered", "this phone number is already registered")
    with security.hash_slot():
        password_hash = auth.hash_password(body["password"])  # hashed outside any transaction

    with db.transaction(immediate=True) as conn:
        created = db.create_account_with_profile(
            conn, role=role, phone=login_phone, password_hash=password_hash, profile=profile,
        )
        issued = auth.create_authenticated_session(
            conn, created["account"]["id"], now=auth.utc_now(), replacing_token=request.cookies.get(SESSION_COOKIE),
        )
        body = _signed_in(conn, created["account"]["id"])
    response = jsonify(body)
    _set_session_cookie(response, issued.token)  # only after the commit
    return response, 201


def _invalid_credentials():
    return ApiError(401, "invalid_credentials", "the phone number or password is incorrect")


@marketplace_bp.post("/auth/login")
def login():
    """Sign in. An unknown phone, a wrong password and a disabled account
    all get the same 401 after the same hashing work. Signing in rotates a
    presented session: the old one is revoked in the same transaction that
    creates the new one, so if that fails the old session is untouched.

    Failed sign-ins are limited per client address (process-local, 15
    minutes): security.LOGIN_FAILURES_PER_PHONE_AND_IP for one normalized
    phone from one address, security.LOGIN_FAILURES_PER_IP for the address
    overall. An attempt is counted before its password is checked (so
    concurrent guesses cannot overshoot) and uncounted if it succeeds; a
    success also clears that phone/address pair. Over a limit: 429
    too_many_attempts with Retry-After, before any lookup or hashing --
    the same answer whether or not the phone is registered. The windows
    expire, so no account is ever locked out for good, and one address's
    failures never block the same phone from another."""
    body = _json_object()
    _reject_unknown_fields(body, LOGIN_FIELDS, ())
    _require_fields(body, LOGIN_FIELDS)
    address = _client_address()
    pair = (canonical_login_phone(body["phone"]), address)
    state = security.STATE
    retry_after = state.login_phone_ip.try_acquire(pair)
    if retry_after:
        raise _too_many_attempts("login_rate_limited", retry_after)
    retry_after = state.login_ip.try_acquire(address)
    if retry_after:
        state.login_phone_ip.release(pair)
        raise _too_many_attempts("login_rate_limited", retry_after)
    try:
        response = _login(body)
    except ApiError as exc:
        if exc.error == "invalid_credentials":
            security.log_security_event("login_failed", status=401)
        else:  # not a failed guess (e.g. no hashing slot): it does not count
            state.login_phone_ip.release(pair)
            state.login_ip.release(address)
        raise
    except BaseException:
        state.login_phone_ip.release(pair)
        state.login_ip.release(address)
        raise
    state.login_phone_ip.clear(pair)
    state.login_ip.release(address)
    return response


def _login(body: dict):
    db.init_db()
    with db.transaction() as conn:
        account = db.get_account_by_login_phone(conn, body["phone"])
    with security.hash_slot():
        if account is None:
            auth.verify_dummy_password(body["password"])
            raise _invalid_credentials()
        if not db.is_supported_password_hash(account["password_hash"]):
            # A corrupt or unsupported stored hash: still the same work, so
            # the response time does not single this account out.
            auth.verify_dummy_password(body["password"])
            raise _invalid_credentials()
        if not auth.verify_password(account["password_hash"], body["password"]) or account["disabled_at"] is not None:
            raise _invalid_credentials()

    now = auth.utc_now()
    try:
        with db.transaction(immediate=True) as conn:
            auth.purge_stale_sessions(conn, now=now)
            issued = auth.create_authenticated_session(
                conn, account["id"], now=now, replacing_token=request.cookies.get(SESSION_COOKIE),
            )
            body = _signed_in(conn, account["id"])
    except db.NotFound:
        raise _invalid_credentials() from None
    except db.Conflict as exc:
        if exc.code != "account_disabled":  # disabled since the password check: still the generic answer
            raise
        raise _invalid_credentials() from None
    response = jsonify(body)
    _set_session_cookie(response, issued.token)  # only after the commit
    return response, 200


@marketplace_bp.post("/auth/logout")
def logout():
    """Sign out: revoke the presented session, if it is live. Once the body
    check passes, the cookie is always cleared (after_request), whatever was
    presented -- and also when the database fails, in which case the 500
    says so: success is reported only once the revocation is committed. A
    refused request (CSRF, content type, size) never gets this far and
    clears nothing. Idempotent."""
    _no_body_fields()
    g._mp_logout_accepted = True  # from here on, the response clears the cookie
    token = request.cookies.get(SESSION_COOKIE)
    if auth.is_well_formed_token(token):
        db.init_db()
        with db.transaction() as conn:
            auth.revoke_session_token(conn, token, now=auth.utc_now())
    return jsonify({"signed_out": True}), 200


@marketplace_bp.get("/auth/me")
@require_account()
def me():
    identity = current_identity()
    db.init_db()
    with db.transaction() as conn:
        return jsonify(_signed_in(conn, identity.account_id))


@marketplace_bp.get("/service-requests/<request_id>")
@require_account("customer")
def get_service_request(request_id: str):
    """The signed-in customer's own request (worker access comes with M4)."""
    db.init_db()
    with db.transaction() as conn:
        return jsonify(_owned_service_request_or_404(conn, request_id))


@marketplace_bp.patch("/service-requests/<request_id>")
@require_account("customer")
def update_service_request(request_id: str):
    body = _json_object()
    _reject_unknown_fields(body, SERVICE_REQUEST_PATCHABLE, SERVICE_REQUEST_READ_ONLY)
    if not body:
        raise ApiError(400, "empty_update", f"PATCH needs at least one of {list(SERVICE_REQUEST_PATCHABLE)}")

    db.init_db()
    with db.transaction() as conn:
        _require_open(_owned_service_request_or_404(conn, request_id), "edited")
        return jsonify(db.update_service_request(conn, request_id, **body))


# Ownership is checked on the same connection, in the same transaction()
# block, as the change it guards. A request's customer_id is never updated
# and requests are never deleted, so the check cannot go stale before the
# change; status races stay with the compare-and-set updates in db.py.

@marketplace_bp.post("/service-requests/<request_id>/cancel")
@require_account("customer")
def cancel_service_request(request_id: str):
    """The customer's cancel: OPEN, REQUESTED or ACCEPTED -> CANCELLED
    through the lifecycle (409 request_not_cancellable once COMPLETED or
    CANCELLED). A request sent to a worker who never answers -- or to one
    who cannot sign in -- can always be cancelled. Ownership, the status
    check and the change share one BEGIN IMMEDIATE transaction, so neither
    can go stale in between. Takes no body, or an empty object."""
    _no_body_fields()

    db.init_db()
    with db.transaction(immediate=True) as conn:
        _owned_service_request_or_404(conn, request_id)
        return jsonify(db.cancel_service_request(conn, request_id))


# Recommendations --------------------------------------------------------------

@marketplace_bp.post("/service-requests/<request_id>/recommendations")
@require_account("customer")
def create_recommendations(request_id: str):
    """Rank the currently available real workers for the signed-in
    customer's OPEN request and store the result as a new recommendation
    set (top 8).

    At most one run per request every RECOMMENDATION_COOLDOWN and
    MAX_RECOMMENDATIONS_PER_DAY per customer (429 recommendation_cooldown /
    daily_recommendation_limit, Retry-After), counted from the stored sets.
    They are checked before ranking (so a refused call costs no ranking),
    and again -- with ownership and the OPEN status -- after taking the
    write lock, right before the set is stored: ranking itself never holds
    the lock, and two concurrent runs cannot both slip under a limit."""
    _no_body_fields()

    db.init_db()
    with db.transaction() as conn:
        customer_id = _current_customer_id()
        service_request = _owned_service_request_or_404(conn, request_id)
        _require_open(service_request, "recommended for")
        recommender = _recommender()
        as_of = _utc_now()
        _check_recommendation_quotas(conn, request_id, customer_id, as_of)
        result = recommender.recommend(service_request, db.list_workers(conn, availability="available"), as_of=as_of)
        db.begin_immediate(conn)
        _require_open(_owned_service_request_or_404(conn, request_id), "recommended for")
        _check_recommendation_quotas(conn, request_id, customer_id, as_of)
        recommendation_set = db.create_recommendation_set(
            conn,
            request_id=request_id,
            model_version=recommender.model_version,
            generated_at=as_of.isoformat(),
            candidate_count=result["candidate_count"],
            request_snapshot=request_snapshot(service_request, as_of),
            ranked=result["ranked"],
        )
        body = _recommendations_json(conn, service_request, recommendation_set)
    response = jsonify(body)
    response.headers["Location"] = url_for(".get_recommendations", request_id=request_id)
    return response, 201


@marketplace_bp.get("/service-requests/<request_id>/recommendations")
@require_account("customer")
def get_recommendations(request_id: str):
    """The latest stored set for the signed-in customer's own request, with
    current worker profiles in its stored rank order. Never re-runs the
    recommender. Another customer's request is service_request_not_found,
    never recommendation_not_found."""
    db.init_db()
    with db.transaction() as conn:
        service_request = _owned_service_request_or_404(conn, request_id)
        recommendation_set = db.get_latest_recommendation_set(conn, request_id)
        if recommendation_set is None:
            raise ApiError(404, "recommendation_not_found", f"no recommendations have been generated for request {request_id!r}")
        return jsonify(_recommendations_json(conn, service_request, recommendation_set))


# Hiring -----------------------------------------------------------------------

@marketplace_bp.post("/service-requests/<request_id>/request-worker")
@require_account("customer")
def request_worker(request_id: str):
    """The signed-in customer chooses a worker for their own request. Any
    currently eligible worker may be requested -- being recommended is not
    required; recommendation rank is guidance, not authorization.
    Eligibility is the recommender's own candidate filter (the ranker is not
    run). Ownership is checked before the request's status, the worker or
    the recommender.

    After those checks, and before anything is written, the assignment is
    refused when:
      - the worker cannot receive requests: no account, or a disabled one
        (409 worker_not_requestable -- the profile stays recommendable);
      - this worker declined this request less than
        security.DECLINE_COOLDOWN_SECONDS ago (429 worker_request_cooldown);
      - the customer already made security.WORKER_REQUESTS_PER_CUSTOMER
        worker requests in 24 hours (429 daily_worker_request_limit).
    The cooldown and the daily count are process-local. Everything runs in
    one BEGIN IMMEDIATE transaction, so a decline (which records its
    cooldown under the same lock) cannot slip in between; a count taken for
    an assignment that then fails is given back."""
    worker_id = _worker_id_body()
    customer_id = _current_customer_id()
    as_of = datetime.now(timezone.utc)
    state = security.STATE
    counted = False

    def is_eligible(service_request: dict, worker: dict) -> bool:
        return _recommender().is_eligible(service_request, worker, as_of=as_of)

    def check_assignment(service_request: dict, worker: dict) -> None:
        nonlocal counted
        if not db.worker_can_receive_requests(conn, worker["id"]):
            raise db.Conflict("worker_not_requestable", "this worker cannot receive requests right now")
        retry_after = state.decline_cooldowns.retry_after(service_request["id"], worker["id"])
        if retry_after:
            raise _quota_exceeded(
                429, "worker_request_cooldown", "this worker declined this request recently; choose another worker",
                limit="decline_cooldown", retry_after=retry_after,
            )
        retry_after = state.worker_requests.try_acquire(customer_id)
        if retry_after:
            raise _quota_exceeded(
                429, "daily_worker_request_limit",
                f"at most {security.WORKER_REQUESTS_PER_CUSTOMER} workers can be requested in 24 hours",
                limit="worker_requests_per_day", retry_after=retry_after,
            )
        counted = True

    db.init_db()
    try:
        with db.transaction(immediate=True) as conn:
            _owned_service_request_or_404(conn, request_id)
            return jsonify(db.request_worker(
                conn, request_id, worker_id, is_eligible=is_eligible, check_assignment=check_assignment,
            ))
    except BaseException:
        if counted:
            state.worker_requests.release(customer_id)
        raise


def _worker_action(worker_id: str, request_id: str, action, after=None):
    """One worker action on a request assigned to the signed-in worker.

    In order: the body's worker_id is the session's (403 worker_mismatch,
    no database access); then, in ONE BEGIN IMMEDIATE transaction, the
    request is loaded only if it is assigned to this worker (404
    service_request_not_found alike for a missing request and for one
    assigned to someone else or no one -- before its status, which it
    therefore never reveals), and the existing db action re-checks the
    status (409 invalid_request_state) and moves it through the lifecycle.
    Assignment changes over time (a decline clears it, a customer can then
    request someone else), so the check and the transition share the write
    lock: no other writer can reassign the request in between. Any error
    rolls the whole transaction back. `after(request_id, worker_id)`, if
    given, runs once the action has succeeded, still under the lock.
    `worker_id` is the body's, already checked against the session."""
    db.init_db()
    with db.transaction(immediate=True) as conn:
        if db.get_service_request_for_worker(conn, request_id, worker_id) is None:
            raise ApiError(404, "service_request_not_found", f"no service request with id {request_id!r}")
        result = action(conn, request_id, worker_id)
        if after is not None:
            after(request_id, worker_id)
        return jsonify(result)


@marketplace_bp.post("/service-requests/<request_id>/accept")
@require_account("worker")
def accept_service_request(request_id: str):
    """The assigned worker accepts: REQUESTED -> ACCEPTED (Marketplace M8).

    An attempt recorded in the ledger is accepted only with
    `"share_contact": true`, the worker's consent to share their profile
    contact phone with this customer while the job stays ACCEPTED; without
    it, 409 contact_share_required and nothing changes. The consent is
    written with the acceptance, in the same transaction. An assignment
    from before the ledger cannot carry consent: it is accepted without
    `share_contact` (or with false), and `true` is 409
    contact_share_unavailable, nothing accepted. With `true`,
    `"contact_phone"` is required: the number the worker was shown. If their
    profile phone is now another, 409 contact_phone_changed and nothing
    changes. Never retried here."""
    worker_id, share_contact, contact_phone = _accept_body()
    return _worker_action(
        worker_id, request_id,
        lambda conn, request_id, worker_id: db.accept_service_request(
            conn, request_id, worker_id, share_contact=share_contact, contact_phone=contact_phone,
        ),
    )


@marketplace_bp.post("/service-requests/<request_id>/decline")
@require_account("worker")
def decline_service_request(request_id: str):
    """The assigned worker declines: REQUESTED -> OPEN (unassigned, so the
    customer can request someone else -- but not this worker again for this
    request until the decline cooldown passes). The cooldown is recorded
    under the write lock, before the commit: a request-worker waiting for
    the lock always sees it. If the commit then fails, the cooldown stays,
    which only delays a re-request of a worker who has not declined."""
    return _worker_action(
        _acting_worker_id(), request_id, db.decline_service_request,
        after=lambda request_id, worker_id: security.STATE.decline_cooldowns.record(request_id, worker_id),
    )


@marketplace_bp.post("/service-requests/<request_id>/complete")
@require_account("worker")
def complete_service_request(request_id: str):
    """The assigned worker marks the job done: ACCEPTED -> COMPLETED."""
    return _worker_action(_acting_worker_id(), request_id, db.complete_service_request)


@marketplace_bp.get("/workers/<worker_id>/service-requests")
@require_account("worker")
def list_worker_service_requests(worker_id: str):
    """The signed-in worker's own inbox: requests addressed to them that are
    REQUESTED or ACCEPTED, most recently requested first. Another worker's
    id is the 404 an unknown one gets."""
    _require_own_worker_id(worker_id)
    db.init_db()
    with db.transaction() as conn:
        _worker_or_404(conn, worker_id)
        service_requests = db.list_worker_service_requests(conn, worker_id)
    return jsonify({"worker_id": worker_id, "count": len(service_requests), "service_requests": service_requests})


# Accepted-job handoff (Marketplace M8) --------------------------------------

# Why a customer's assignment response carries no contact phone.
NO_WORKER_ASSIGNED = "no_worker_assigned"  # OPEN, or cancelled while OPEN
NOT_ACCEPTED = "not_accepted"  # REQUESTED: the worker has not accepted yet
JOB_CLOSED = "job_closed"  # COMPLETED, or CANCELLED while assigned
CONTACT_NOT_SHARED = "contact_not_shared"  # ACCEPTED, but no consent for this attempt, or the worker's account is unavailable


@marketplace_bp.get("/service-requests/<request_id>/assignment")
@require_account("customer")
def get_service_request_assignment(request_id: str):
    """The signed-in customer's own request's assigned worker: their public
    profile (no contact details) whenever the request names one, and their
    profile contact phone only while the request is ACCEPTED for an attempt
    whose worker consented when accepting, and that worker's account is
    enabled. Otherwise `contact_phone` is null and
    `contact_unavailable_reason` says why. Another customer's request is
    the 404 a nonexistent one gets. One read snapshot; nothing written."""
    db.init_db()
    with db.transaction() as conn:
        db.begin_read(conn)
        service_request = _owned_service_request_or_404(conn, request_id)
        status, worker_id = service_request["status"], service_request["requested_worker_id"]
        worker = _public_worker(db.get_worker(conn, worker_id)) if worker_id is not None else None
        contact = None
        if worker_id is None:
            reason = NO_WORKER_ASSIGNED
        elif status == lifecycle.REQUESTED:
            reason = NOT_ACCEPTED
        elif status != lifecycle.ACCEPTED:
            reason = JOB_CLOSED
        else:
            contact = db.get_accepted_job_worker_contact(conn, request_id, _current_customer_id())
            reason = None if contact is not None and contact["worker_id"] == worker_id else CONTACT_NOT_SHARED
    return jsonify({
        "request_id": service_request["id"],
        "status": status,
        "worker": worker,
        "contact_phone": contact["contact_phone"] if reason is None else None,
        "contact_unavailable_reason": reason,
    })


@marketplace_bp.get("/workers/<worker_id>/service-requests/<request_id>/customer")
@require_account("worker")
def get_accepted_job_customer(worker_id: str, request_id: str):
    """The customer's name for the signed-in worker's own accepted job --
    only while the request is ACCEPTED by this worker for an attempt they
    consented to share contact on. Another worker's id is the 404 an
    unknown one gets (no lookup); a request not assigned to this worker is
    404 service_request_not_found, like a missing one; an own assigned
    request without that handoff is 409 customer_details_unavailable. Never
    the customer's phone or id."""
    _require_own_worker_id(worker_id)
    db.init_db()
    with db.transaction() as conn:
        db.begin_read(conn)
        _worker_or_404(conn, worker_id)
        if db.get_service_request_for_worker(conn, request_id, worker_id) is None:
            raise ApiError(404, "service_request_not_found", f"no service request with id {request_id!r}")
        customer = db.get_accepted_job_customer(conn, request_id, worker_id)
    if customer is None:
        raise ApiError(
            409, "customer_details_unavailable",
            "customer details are shown only for an accepted job you agreed to share your contact phone on",
        )
    return jsonify({"request_id": customer["request_id"], "customer_name": customer["customer_name"]})


@marketplace_bp.get("/workers/<worker_id>/jobs")
@require_account("worker")
def list_worker_jobs(worker_id: str):
    """The signed-in worker's own job history: COMPLETED requests and
    requests CANCELLED while assigned to them, most recently finished first
    (db.list_worker_job_history; WORKER_JOB_HISTORY_FIELDS only -- no
    customer id, name or phone), each with its customer's `rating`
    (Marketplace M9): {score, comment, created_at} on a rated COMPLETED job,
    null otherwise. Another worker's id is the 404 an unknown one gets. One
    read snapshot; nothing written."""
    _require_own_worker_id(worker_id)
    db.init_db()
    with db.transaction() as conn:
        db.begin_read(conn)
        _worker_or_404(conn, worker_id)
        jobs = db.list_worker_job_history(conn, worker_id)
        ratings = db.list_worker_job_ratings(conn, worker_id)
    for job in jobs:
        rating = ratings.get(job["id"]) if job["status"] == lifecycle.COMPLETED else None
        job["rating"] = _rating_fields(rating)
    return jsonify({"worker_id": worker_id, "count": len(jobs), "jobs": jobs})


# Ratings (Marketplace M9) ---------------------------------------------------

# A rating body is {"score": 1-5, "comment"?: string | null}; these are the
# marketplace's own fields, refused as read_only_field.
RATING_FIELDS = ("score", "comment")
RATING_READ_ONLY = ("request_id", "customer_id", "worker_id", "created_at", "status")


def _rating_body() -> tuple[int, str | None]:
    """The validated score and normalized comment, checked before any
    database access -- so a malformed body is the same 400 whoever's
    request it names, and reveals nothing about it. Messages never echo the
    comment."""
    body = _json_object()
    _reject_unknown_fields(body, RATING_FIELDS, RATING_READ_ONLY)
    _require_fields(body, ("score",))
    validate_rating_score(body["score"])
    return body["score"], normalize_rating_comment(body.get("comment"))


def _rating_fields(rating: dict | None) -> dict | None:
    """A rating as the API shows it, to the customer who gave it and the
    worker it is about: its score, comment and time -- never who gave it."""
    return None if rating is None else {field: rating[field] for field in ("score", "comment", "created_at")}


def _rating_json(service_request: dict, rating: dict | None) -> dict:
    """A request's rating as its customer sees it: no customer or worker
    id. `can_rate` only while COMPLETED and unrated."""
    return {
        "request_id": service_request["id"],
        "status": service_request["status"],
        "rating": _rating_fields(rating),
        "can_rate": service_request["status"] == lifecycle.COMPLETED and rating is None,
    }


@marketplace_bp.post("/service-requests/<request_id>/rating")
@require_account("customer")
def create_service_request_rating(request_id: str):
    """The signed-in customer rates their own COMPLETED request: 201 with
    the stored rating; 200 with the original, unchanged, for an identical
    retry (same score and normalized comment); 409 rating_already_submitted
    for a different one -- a rating is never overwritten. 409
    request_not_completed for any other status; another customer's request
    is the 404 a nonexistent one gets. The customer and worker come from the
    request, never the body. Ownership, the status check, the duplicate
    check and the insert share one BEGIN IMMEDIATE transaction. Never
    retried here."""
    score, comment = _rating_body()
    db.init_db()
    with db.transaction(immediate=True) as conn:
        service_request = _owned_service_request_or_404(conn, request_id)
        rating, created = db.submit_rating(conn, request_id, _current_customer_id(), score=score, comment=comment)
    response = jsonify(_rating_json(service_request, rating))
    if not created:
        return response, 200
    response.headers["Location"] = url_for(".get_service_request_rating", request_id=request_id)
    return response, 201


@marketplace_bp.get("/service-requests/<request_id>/rating")
@require_account("customer")
def get_service_request_rating(request_id: str):
    """The signed-in customer's own request's rating (null if none yet) and
    whether it can be rated now. Another customer's request is the 404 a
    nonexistent one gets. One read snapshot; nothing written."""
    db.init_db()
    with db.transaction() as conn:
        db.begin_read(conn)
        service_request = _owned_service_request_or_404(conn, request_id)
        rating = db.get_rating_for_customer(conn, request_id, _current_customer_id())
    return jsonify(_rating_json(service_request, rating))


# Development ----------------------------------------------------------------

@marketplace_bp.get("/dev/demo-workers")
def list_demo_workers():
    """DEVELOPMENT ONLY: the fictional profiles marketplace/demo_seed.py
    seeded, so the worker inbox has someone to open. Never a worker
    directory: any worker not in demo_seed.DEMO_WORKER_IDS is never
    returned, and only public profile fields are (no phone). Choosing one
    proves nothing about who is calling. A 404 unless
    MARKETPLACE_DEV_ENDPOINTS is exactly "1"; the database is not opened."""
    _require_dev_endpoints()
    db.init_db()
    with db.transaction() as conn:
        workers = [_public_worker(worker) for worker in demo_seed.list_demo_workers(conn)]
    return jsonify({"count": len(workers), "workers": workers})


_only("/health", ("GET",))
_only("/workers", ("POST",))
_only("/workers/<worker_id>", ("GET", "PATCH"))
_only("/customers", ("POST",))
_only("/customers/<customer_id>", ("GET",))
_only("/customers/<customer_id>/service-requests", ("GET",))
_only("/service-requests", ("POST",))
_only("/service-request-by-key", ("GET",))
_only("/service-requests/<request_id>", ("GET", "PATCH"))
_only("/service-requests/<request_id>/cancel", ("POST",))
_only("/service-requests/<request_id>/recommendations", ("GET", "POST"))
_only("/service-requests/<request_id>/request-worker", ("POST",))
_only("/service-requests/<request_id>/accept", ("POST",))
_only("/service-requests/<request_id>/decline", ("POST",))
_only("/service-requests/<request_id>/complete", ("POST",))
_only("/workers/<worker_id>/service-requests", ("GET",))
_only("/service-requests/<request_id>/assignment", ("GET",))
_only("/workers/<worker_id>/service-requests/<request_id>/customer", ("GET",))
_only("/workers/<worker_id>/jobs", ("GET",))
_only("/service-requests/<request_id>/rating", ("GET", "POST"))
_only("/dev/demo-workers", ("GET",))
_only("/auth/signup", ("POST",))
_only("/auth/login", ("POST",))
_only("/auth/logout", ("POST",))
_only("/auth/me", ("GET",))
