"""
marketplace/routes.py

The marketplace's Flask blueprint, mounted at /api/marketplace by
demo/app.py -- the only namespace that accepts writes; research routes stay
GET-only. Errors use the research API's `{"error", "message"}` shape, but
are handled here, never by changing demo/app.py's handlers.

Intentionally UNAUTHENTICATED development endpoints until identity exists:
clients supply customer_id themselves, and nothing checks that the caller
owns the record it reads or edits (authorization arrives with identity).

    POST  /api/marketplace/workers                                  create a worker profile
    GET   /api/marketplace/workers/<worker_id>                      read one profile
    PATCH /api/marketplace/workers/<worker_id>                      update a profile
    POST  /api/marketplace/customers                                create a customer
    GET   /api/marketplace/customers/<customer_id>                  read one customer
    GET   /api/marketplace/customers/<customer_id>/service-requests that customer's requests only
    POST  /api/marketplace/service-requests                         create an OPEN request (optionally idempotent)
    GET   /api/marketplace/service-request-by-key                   the request created under an Idempotency-Key
    GET   /api/marketplace/service-requests/<request_id>            read one request
    PATCH /api/marketplace/service-requests/<request_id>            edit an OPEN request
    POST  /api/marketplace/service-requests/<request_id>/cancel     OPEN -> CANCELLED
    POST  /api/marketplace/service-requests/<request_id>/recommendations  rank real workers (new set)
    GET   /api/marketplace/service-requests/<request_id>/recommendations  latest stored set
    POST  /api/marketplace/service-requests/<request_id>/request-worker   customer: OPEN -> REQUESTED
    POST  /api/marketplace/service-requests/<request_id>/accept           worker:   REQUESTED -> ACCEPTED
    POST  /api/marketplace/service-requests/<request_id>/decline          worker:   REQUESTED -> OPEN
    POST  /api/marketplace/service-requests/<request_id>/complete         worker:   ACCEPTED -> COMPLETED
    GET   /api/marketplace/workers/<worker_id>/service-requests           that worker's REQUESTED/ACCEPTED requests
    GET   /api/marketplace/dev/demo-workers                               DEVELOPMENT: the seeded demo profiles only
                                                                          (404 unless MARKETPLACE_DEV_ENDPOINTS=1)

Until identity exists, the acting worker is named by `worker_id` in the
body of accept/decline/complete; it must be the request's assigned worker.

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
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from marketplace import db, demo_seed, lifecycle
from marketplace.recommender import FEATURE_SET, RecommenderContext, request_snapshot
from marketplace.validation import ValidationError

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

# Names the logical submission a POST /service-requests belongs to
# (docs/marketplace.md, "Idempotent creation"). Header only: keys never
# appear in URLs.
IDEMPOTENCY_HEADER = "Idempotency-Key"
REPLAYED_HEADER = "Idempotent-Replayed"

RECOMMENDER_CONFIG_KEY = "MARKETPLACE_RECOMMENDER"

# What a customer may see of a worker they have not hired: the profile
# without contact details (no phone). /workers/<id> still returns the full
# development profile until authentication exists.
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
    """A client error with its HTTP status, error code and message."""

    def __init__(self, status: int, error: str, message: str):
        super().__init__(message)
        self.status, self.error, self.message = status, error, message


@marketplace_bp.before_request
def _limit_request_body():
    # Per request (Flask >= 3.1), so the research routes are unaffected.
    request.max_content_length = MAX_REQUEST_BYTES


@marketplace_bp.errorhandler(RequestEntityTooLarge)
def _handle_request_too_large(_exc: RequestEntityTooLarge):
    # Registered here: demo/app.py's catch-all would otherwise make it a 500.
    return jsonify({
        "error": "request_too_large", "message": f"request body must be at most {MAX_REQUEST_BYTES} bytes",
    }), 413


@marketplace_bp.errorhandler(ApiError)
def _handle_api_error(exc: ApiError):
    return jsonify({"error": exc.error, "message": exc.message}), exc.status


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
def _handle_database_error(_exc: sqlite3.Error):
    # Never echo SQLite's own message (table/column names, constraint text).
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
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError(400, "malformed_request", "request body must be a JSON object")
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


def _service_request_or_404(conn, request_id: str) -> dict:
    service_request = db.get_service_request(conn, request_id)
    if service_request is None:
        raise ApiError(404, "service_request_not_found", f"no service request with id {request_id!r}")
    return service_request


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


def _check_new_service_request_fields(body: dict) -> None:
    _reject_unknown_fields(body, SERVICE_REQUEST_REQUIRED + SERVICE_REQUEST_OPTIONAL, SERVICE_REQUEST_READ_ONLY)
    _require_fields(body, SERVICE_REQUEST_REQUIRED)


def _require_request_customer(conn, body: dict) -> None:
    if not isinstance(body["customer_id"], str) or db.get_customer(conn, body["customer_id"]) is None:
        raise ApiError(400, "unknown_customer", f"no customer with id {body['customer_id']!r}")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@marketplace_bp.get("/health")
def health():
    """Liveness only -- never opens the marketplace database."""
    return jsonify({"status": "ok", "service": "marketplace"})


@marketplace_bp.post("/workers")
def create_worker():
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
def get_worker(worker_id: str):
    db.init_db()
    with db.transaction() as conn:
        return jsonify(_worker_or_404(conn, worker_id))


@marketplace_bp.patch("/workers/<worker_id>")
def update_worker(worker_id: str):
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
    body = _json_object()
    _reject_unknown_fields(body, CUSTOMER_REQUIRED, CUSTOMER_READ_ONLY)
    _require_fields(body, CUSTOMER_REQUIRED)

    db.init_db()
    with db.transaction() as conn:
        customer = db.create_customer(conn, **body)
    return _created(customer, ".get_customer", customer_id=customer["id"])


@marketplace_bp.get("/customers/<customer_id>")
def get_customer(customer_id: str):
    db.init_db()
    with db.transaction() as conn:
        return jsonify(_customer_or_404(conn, customer_id))


@marketplace_bp.get("/customers/<customer_id>/service-requests")
def list_customer_service_requests(customer_id: str):
    """Only this customer's requests -- there is deliberately no endpoint
    that lists every customer's requests."""
    db.init_db()
    with db.transaction() as conn:
        _customer_or_404(conn, customer_id)
        service_requests = db.list_service_requests_for_customer(conn, customer_id)
    return jsonify({"customer_id": customer_id, "count": len(service_requests), "service_requests": service_requests})


# Service requests -------------------------------------------------------------

@marketplace_bp.post("/service-requests")
def create_service_request():
    """Always created OPEN; status and the requested worker are never
    client-supplied.

    With an Idempotency-Key header the create is idempotent: the key names
    one logical submission, and every POST carrying it converges on one
    request. In order --

      1. header syntax              -> 400 invalid_idempotency_key
      2. body is a JSON object      -> 400 malformed_request
      3. BEGIN IMMEDIATE, look the key up (under the write lock):
         - found, same fingerprint  -> 200, the request as it is now
           (Idempotent-Replayed: true; nothing is re-validated, so a
           committed key replays even if validation rules change)
         - found, other fingerprint -> 409 idempotency_key_reused
      4. key not found: permitted and required fields (400 unknown_field /
         read_only_field / missing_fields), customer exists (400
         unknown_customer), field values (400 invalid_field)
      5. insert the request and its idempotency row, commit -> 201

    Steps 1-2 say nothing about whether the key is in use. A 400 from step
    4 means the key had no request while this POST held the lock and
    nothing was written; those checks are deterministic, so any other POST
    with the same key and body is rejected the same way. Without the header
    the create behaves exactly as before (no idempotency)."""
    idempotency_key = _idempotency_key(required=False)
    body = _json_object()
    if idempotency_key is None:
        _check_new_service_request_fields(body)
        db.init_db()
        with db.transaction() as conn:
            _require_request_customer(conn, body)
            service_request = db.create_service_request(conn, **body)
        return _created(service_request, ".get_service_request", request_id=service_request["id"])

    payload_sha256 = db.service_request_fingerprint(body)
    db.init_db()
    with db.transaction(immediate=True) as conn:
        existing = db.get_idempotency_record(conn, idempotency_key)
        if existing is None:
            _check_new_service_request_fields(body)
            _require_request_customer(conn, body)
            service_request = db.create_keyed_service_request(
                conn, idempotency_key=idempotency_key, payload_sha256=payload_sha256, **body,
            )
        elif existing["payload_sha256"] != payload_sha256:
            raise ApiError(
                409, "idempotency_key_reused",
                f"this {IDEMPOTENCY_HEADER} was already used to create a request with a different body",
            )
        else:
            service_request = db.get_service_request(conn, existing["request_id"])
    if existing is None:
        return _created(service_request, ".get_service_request", request_id=service_request["id"])
    response = jsonify(service_request)
    response.headers["Location"] = url_for(".get_service_request", request_id=service_request["id"])
    response.headers[REPLAYED_HEADER] = "true"
    return response, 200


@marketplace_bp.get("/service-request-by-key")
def get_service_request_by_key():
    """The request created under the Idempotency-Key header's key, as it is
    now; 404 idempotency_key_not_found if none is committed.

    A plain read, deliberately without a lock: it sees only committed rows,
    and no lock could know about a POST still in transit. A 404 therefore
    means only "nothing committed under this key yet" -- never that a
    delayed POST carrying it cannot still arrive and commit. Clients must
    keep the key and retry the same POST, not start over with a new one.
    Responses are never cached (Cache-Control: no-store)."""
    idempotency_key = _idempotency_key(required=True)
    db.init_db()
    with db.transaction() as conn:
        service_request = db.get_service_request_by_idempotency_key(conn, idempotency_key)
    if service_request is None:
        raise ApiError(404, "idempotency_key_not_found", f"no request has been created under this {IDEMPOTENCY_HEADER}")
    return jsonify(service_request)


@marketplace_bp.after_request
def _never_cache_key_lookups(response):
    # Every answer for the lookup endpoint, errors included.
    if request.endpoint == "marketplace.get_service_request_by_key":
        response.headers["Cache-Control"] = "no-store"
    return response


@marketplace_bp.get("/service-requests/<request_id>")
def get_service_request(request_id: str):
    """Readable by anyone with the id for now -- no authorization exists yet."""
    db.init_db()
    with db.transaction() as conn:
        return jsonify(_service_request_or_404(conn, request_id))


@marketplace_bp.patch("/service-requests/<request_id>")
def update_service_request(request_id: str):
    body = _json_object()
    _reject_unknown_fields(body, SERVICE_REQUEST_PATCHABLE, SERVICE_REQUEST_READ_ONLY)
    if not body:
        raise ApiError(400, "empty_update", f"PATCH needs at least one of {list(SERVICE_REQUEST_PATCHABLE)}")

    db.init_db()
    with db.transaction() as conn:
        _require_open(_service_request_or_404(conn, request_id), "edited")
        return jsonify(db.update_service_request(conn, request_id, **body))


@marketplace_bp.post("/service-requests/<request_id>/cancel")
def cancel_service_request(request_id: str):
    """The customer's cancel: OPEN -> CANCELLED through the lifecycle. A
    request already REQUESTED or ACCEPTED is not cancellable here, even
    though the lifecycle itself would allow it. Takes no body, or an empty
    object."""
    _no_body_fields()

    db.init_db()
    with db.transaction() as conn:
        return jsonify(db.cancel_service_request(conn, request_id))


# Recommendations --------------------------------------------------------------

@marketplace_bp.post("/service-requests/<request_id>/recommendations")
def create_recommendations(request_id: str):
    """Rank the currently available real workers for an OPEN request and
    store the result as a new recommendation set (top 8)."""
    _no_body_fields()

    db.init_db()
    with db.transaction() as conn:
        service_request = _service_request_or_404(conn, request_id)
        _require_open(service_request, "recommended for")
        recommender = _recommender()
        as_of = datetime.now(timezone.utc)
        result = recommender.recommend(service_request, db.list_workers(conn, availability="available"), as_of=as_of)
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
def get_recommendations(request_id: str):
    """The latest stored set, with current worker profiles in its stored
    rank order. Never re-runs the recommender."""
    db.init_db()
    with db.transaction() as conn:
        service_request = _service_request_or_404(conn, request_id)
        recommendation_set = db.get_latest_recommendation_set(conn, request_id)
        if recommendation_set is None:
            raise ApiError(404, "recommendation_not_found", f"no recommendations have been generated for request {request_id!r}")
        return jsonify(_recommendations_json(conn, service_request, recommendation_set))


# Hiring -----------------------------------------------------------------------

@marketplace_bp.post("/service-requests/<request_id>/request-worker")
def request_worker(request_id: str):
    """The customer chooses a worker. Any currently eligible worker may be
    requested -- being recommended is not required; recommendation rank is
    guidance, not authorization. Eligibility is the recommender's own
    candidate filter (the ranker is not run)."""
    worker_id = _worker_id_body()
    as_of = datetime.now(timezone.utc)

    def is_eligible(service_request: dict, worker: dict) -> bool:
        return _recommender().is_eligible(service_request, worker, as_of=as_of)

    db.init_db()
    with db.transaction() as conn:
        return jsonify(db.request_worker(conn, request_id, worker_id, is_eligible=is_eligible))


@marketplace_bp.post("/service-requests/<request_id>/accept")
def accept_service_request(request_id: str):
    worker_id = _worker_id_body()
    db.init_db()
    with db.transaction() as conn:
        return jsonify(db.accept_service_request(conn, request_id, worker_id))


@marketplace_bp.post("/service-requests/<request_id>/decline")
def decline_service_request(request_id: str):
    worker_id = _worker_id_body()
    db.init_db()
    with db.transaction() as conn:
        return jsonify(db.decline_service_request(conn, request_id, worker_id))


@marketplace_bp.post("/service-requests/<request_id>/complete")
def complete_service_request(request_id: str):
    worker_id = _worker_id_body()
    db.init_db()
    with db.transaction() as conn:
        return jsonify(db.complete_service_request(conn, request_id, worker_id))


@marketplace_bp.get("/workers/<worker_id>/service-requests")
def list_worker_service_requests(worker_id: str):
    """The worker's inbox: requests addressed to them that are REQUESTED or
    ACCEPTED, most recently requested first. Unauthenticated for now --
    identity will later restrict this to the worker themself."""
    db.init_db()
    with db.transaction() as conn:
        _worker_or_404(conn, worker_id)
        service_requests = db.list_worker_service_requests(conn, worker_id)
    return jsonify({"worker_id": worker_id, "count": len(service_requests), "service_requests": service_requests})


# Development ----------------------------------------------------------------

@marketplace_bp.get("/dev/demo-workers")
def list_demo_workers():
    """DEVELOPMENT ONLY: the fictional profiles marketplace/demo_seed.py
    seeded, so the worker inbox has someone to open. Never a worker
    directory: any worker not in demo_seed.DEMO_WORKER_IDS is never
    returned, and only public profile fields are (no phone). Choosing one
    proves nothing about who is calling. A 404 unless
    MARKETPLACE_DEV_ENDPOINTS is exactly "1"; the database is not opened."""
    if os.environ.get(DEV_ENDPOINTS_ENV) != "1":
        raise ApiError(404, "not_found", f"{request.path} is not available")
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
_only("/dev/demo-workers", ("GET",))
