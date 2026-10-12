"""
Service-request API (/api/marketplace/service-requests and a customer's
own list), against a temporary marketplace database, as a signed-in
customer (cross-customer authorization: test_marketplace_customer_authorization.py).
"""

import uuid

import pytest

from marketplace import db, lifecycle
from marketplace.validation import DESCRIPTION_MAX_LENGTH, URGENCIES

CUSTOMERS = "/api/marketplace/customers"
REQUESTS = "/api/marketplace/service-requests"

REQUEST_FIELDS = {
    "id", "customer_id", "description", "category_id", "zone_id", "budget", "urgency", "status",
    "requested_worker_id", "created_at", "requested_at", "accepted_at", "completed_at", "cancelled_at",
}
SYSTEM_FIELDS = ("id", "status", "requested_worker_id", "created_at", "requested_at", "accepted_at", "completed_at", "cancelled_at")


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def client(db_path):
    from demo.app import app
    return app.test_client()


@pytest.fixture
def customer(client, customer_accounts):
    return customer_accounts.sign_up(client)


def _body(customer, **overrides):
    return {"customer_id": customer["id"], "description": "Kitchen tap is leaking", "zone_id": "koramangala"} | overrides


@pytest.fixture
def open_request(client, customer):
    response = client.post(REQUESTS, json=_body(customer, category_id="plumbing", budget=500, urgency="soon"))
    assert response.status_code == 201
    return response.get_json()


def _assert_error(response, status, error):
    assert response.status_code == status, response.get_json()
    body = response.get_json()
    assert body["error"] == error and body["message"]
    return body


def _move_to(db_path, request_id, *statuses):
    """Advance a request through the lifecycle the way the later hire flow
    will (no HTTP endpoint for these exists yet)."""
    with db.transaction(db_path) as conn:
        worker = db.create_worker(
            conn, name="Ravi", phone="9800000001", zone_id="koramangala", service_radius_km=8,
            category_id="plumbing", years_experience=5, price=400,
        )
        for status in statuses:
            db.transition_service_request(
                conn, request_id, status, worker_id=worker["id"] if status == lifecycle.REQUESTED else None,
            )
    return worker


# ---------------------------------------------------------------------------
# CREATE
# ---------------------------------------------------------------------------

def test_create_minimal_request(client, customer):
    response = client.post(REQUESTS, json=_body(customer))
    assert response.status_code == 201
    service_request = response.get_json()
    assert set(service_request) == REQUEST_FIELDS
    assert service_request["status"] == "OPEN"
    assert service_request["customer_id"] == customer["id"]
    assert service_request["category_id"] is None
    assert service_request["budget"] is None
    assert service_request["urgency"] is None
    assert service_request["requested_worker_id"] is None
    assert service_request["created_at"]
    assert all(service_request[t] is None for t in ("requested_at", "accepted_at", "completed_at", "cancelled_at"))
    assert response.headers["Location"] == f"{REQUESTS}/{service_request['id']}"


def test_create_full_request(client, customer):
    body = _body(customer, category_id="electrical", budget=750, urgency="urgent", zone_id="hebbal")
    service_request = client.post(REQUESTS, json=body).get_json()
    assert {k: service_request[k] for k in body} == body
    assert service_request["status"] == "OPEN"


@pytest.mark.parametrize("category_id", ["plumbing", "electrical", "carpentry", "appliance_repair", "cleaning", "painting", None])
def test_create_with_and_without_category(client, customer, category_id):
    assert client.post(REQUESTS, json=_body(customer, category_id=category_id)).get_json()["category_id"] == category_id


@pytest.mark.parametrize("budget", [0, 1, 500, 100000, None])
def test_create_with_and_without_budget(client, customer, budget):
    assert client.post(REQUESTS, json=_body(customer, budget=budget)).get_json()["budget"] == budget


@pytest.mark.parametrize("urgency", [*URGENCIES, None])
def test_create_with_urgency(client, customer, urgency):
    assert client.post(REQUESTS, json=_body(customer, urgency=urgency)).get_json()["urgency"] == urgency


def test_create_generates_uuid_server_side(client, customer):
    first, second = (client.post(REQUESTS, json=_body(customer)).get_json() for _ in range(2))
    assert uuid.UUID(first["id"]).version == 4
    assert first["id"] != second["id"]


def test_description_at_maximum_length_is_accepted(client, customer):
    assert client.post(REQUESTS, json=_body(customer, description="x" * DESCRIPTION_MAX_LENGTH)).status_code == 201


@pytest.mark.parametrize("customer_id", [str(uuid.uuid4()), "customer_000001", None, 42])
def test_create_rejects_any_customer_but_the_signed_in_one(client, customer, customer_id, db_path):
    body = {"customer_id": customer_id, "description": "Fix tap", "zone_id": "jayanagar"}
    _assert_error(client.post(REQUESTS, json=body), 403, "customer_mismatch")
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM service_request").fetchone()[0] == 0


@pytest.mark.parametrize("overrides", [
    {"zone_id": "atlantis"},
    {"zone_id": None},
    {"category_id": "astrology"},
    {"category_id": "plumbing_drainage"},
    {"budget": -1},
    {"budget": 99.5},
    {"budget": "500"},
    {"budget": True},
    {"urgency": "today"},
    {"urgency": 3},
    {"urgency": ""},
    {"description": ""},
    {"description": "   "},
    {"description": None},
    {"description": 42},
    {"description": "x" * (DESCRIPTION_MAX_LENGTH + 1)},
], ids=lambda o: "-".join(f"{k}={str(v)[:12]!r}" for k, v in o.items()))
def test_create_rejects_invalid_data(client, customer, overrides):
    _assert_error(client.post(REQUESTS, json=_body(customer, **overrides)), 400, "invalid_field")


@pytest.mark.parametrize("field", ["customer_id", "description", "zone_id"])
def test_create_rejects_missing_fields(client, customer, field):
    body = _body(customer)
    del body[field]
    assert field in _assert_error(client.post(REQUESTS, json=body), 400, "missing_fields")["message"]


def test_create_rejects_unknown_fields(client, customer):
    _assert_error(client.post(REQUESTS, json=_body(customer, photos=[])), 400, "unknown_field")


@pytest.mark.parametrize("field", SYSTEM_FIELDS)
def test_create_rejects_client_supplied_system_fields(client, customer, field):
    value = {"status": "REQUESTED", "requested_worker_id": str(uuid.uuid4())}.get(field, "2026-01-01T00:00:00+00:00")
    _assert_error(client.post(REQUESTS, json=_body(customer, **{field: value})), 400, "read_only_field")


@pytest.mark.parametrize("status", ["OPEN", "REQUESTED", "ACCEPTED", "COMPLETED", "CANCELLED"])
def test_create_never_accepts_a_status_even_open(client, customer, status):
    _assert_error(client.post(REQUESTS, json=_body(customer, status=status)), 400, "read_only_field")


def test_invalid_create_writes_nothing(client, customer, db_path):
    client.post(REQUESTS, json=_body(customer, budget=-5))
    with db.transaction(db_path) as conn:
        assert db.list_service_requests_for_customer(conn, customer["id"]) == []


# ---------------------------------------------------------------------------
# GET
# ---------------------------------------------------------------------------

def test_get_existing_request(client, open_request):
    response = client.get(f"{REQUESTS}/{open_request['id']}")
    assert response.status_code == 200
    assert response.get_json() == open_request


def test_get_returns_complete_representation(client, open_request):
    assert set(client.get(f"{REQUESTS}/{open_request['id']}").get_json()) == REQUEST_FIELDS


@pytest.mark.parametrize("request_id", [str(uuid.uuid4()), "task_000022", "nope"])
def test_get_unknown_request(client, customer, request_id):
    _assert_error(client.get(f"{REQUESTS}/{request_id}"), 404, "service_request_not_found")


# ---------------------------------------------------------------------------
# CUSTOMER REQUEST LIST
# ---------------------------------------------------------------------------

def test_list_returns_only_that_customers_requests(client, customer_accounts):
    asha, bilal, chen = (customer_accounts.sign_up(client, name) for name in ("Asha", "Bilal", "Chen"))
    customer_accounts.act_as(client, asha)
    asha_ids = {client.post(REQUESTS, json=_body(asha, description=f"Asha job {i}")).get_json()["id"] for i in range(3)}
    customer_accounts.act_as(client, bilal)
    bilal_ids = {client.post(REQUESTS, json=_body(bilal, description="Bilal job")).get_json()["id"]}

    for owner, expected in ((asha, asha_ids), (bilal, bilal_ids)):
        response = customer_accounts.act_as(client, owner).get(f"{CUSTOMERS}/{owner['id']}/service-requests")
        assert response.status_code == 200
        body = response.get_json()
        assert body["customer_id"] == owner["id"]
        assert body["count"] == len(expected)
        assert {r["id"] for r in body["service_requests"]} == expected
        assert {r["customer_id"] for r in body["service_requests"]} == {owner["id"]}

    customer_accounts.act_as(client, chen)
    assert client.get(f"{CUSTOMERS}/{chen['id']}/service-requests").get_json() == {
        "customer_id": chen["id"], "count": 0, "service_requests": [],
    }


def test_list_is_newest_first_and_includes_cancelled(client, customer):
    first = client.post(REQUESTS, json=_body(customer, description="first")).get_json()
    second = client.post(REQUESTS, json=_body(customer, description="second")).get_json()
    client.post(f"{REQUESTS}/{first['id']}/cancel")
    listed = client.get(f"{CUSTOMERS}/{customer['id']}/service-requests").get_json()["service_requests"]
    assert [r["id"] for r in listed] == [second["id"], first["id"]]
    assert listed[1]["status"] == "CANCELLED"


def test_list_for_unknown_customer(client, customer):
    _assert_error(client.get(f"{CUSTOMERS}/{uuid.uuid4()}/service-requests"), 404, "customer_not_found")


def test_there_is_no_list_everything_endpoint(client, open_request):
    _assert_error(client.get(REQUESTS), 405, "method_not_allowed")


# ---------------------------------------------------------------------------
# UPDATE
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("field", "value"), [
    ("description", "Bathroom tap is leaking too"),
    ("category_id", "carpentry"),
    ("category_id", None),
    ("zone_id", "whitefield"),
    ("budget", 900),
    ("budget", 0),
    ("budget", None),
    ("urgency", "urgent"),
    ("urgency", None),
])
def test_patch_each_editable_field(client, open_request, field, value):
    response = client.patch(f"{REQUESTS}/{open_request['id']}", json={field: value})
    assert response.status_code == 200
    updated = response.get_json()
    assert updated[field] == value
    assert {k: v for k, v in updated.items() if k != field} == {k: v for k, v in open_request.items() if k != field}
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json() == updated


def test_patch_multiple_fields(client, open_request):
    changes = {"description": "Two taps", "budget": 1200, "urgency": "flexible", "zone_id": "hsr_layout"}
    updated = client.patch(f"{REQUESTS}/{open_request['id']}", json=changes).get_json()
    assert {k: updated[k] for k in changes} == changes
    assert updated["status"] == "OPEN"


@pytest.mark.parametrize("changes", [
    {"budget": -1},
    {"budget": "900"},
    {"zone_id": "atlantis"},
    {"category_id": "astrology"},
    {"urgency": "now"},
    {"description": ""},
    {"description": None},
    {"description": "fine", "budget": -1},
])
def test_invalid_patch_leaves_request_unchanged(client, open_request, changes):
    _assert_error(client.patch(f"{REQUESTS}/{open_request['id']}", json=changes), 400, "invalid_field")
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json() == open_request


def test_empty_patch_rejected(client, open_request):
    _assert_error(client.patch(f"{REQUESTS}/{open_request['id']}", json={}), 400, "empty_update")


def test_patch_unknown_fields_rejected(client, open_request):
    _assert_error(client.patch(f"{REQUESTS}/{open_request['id']}", json={"photos": []}), 400, "unknown_field")


@pytest.mark.parametrize("field", ("customer_id",) + SYSTEM_FIELDS)
def test_patch_cannot_change_owned_fields(client, open_request, customer, field):
    value = {
        "customer_id": str(uuid.uuid4()), "status": "CANCELLED", "requested_worker_id": str(uuid.uuid4()),
    }.get(field, "2026-01-01T00:00:00+00:00")
    _assert_error(client.patch(f"{REQUESTS}/{open_request['id']}", json={field: value}), 400, "read_only_field")
    _assert_error(
        client.patch(f"{REQUESTS}/{open_request['id']}", json={"budget": 1, field: value}), 400, "read_only_field",
    )
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json() == open_request


def test_patch_unknown_request(client, customer):
    _assert_error(client.patch(f"{REQUESTS}/{uuid.uuid4()}", json={"budget": 1}), 404, "service_request_not_found")


@pytest.mark.parametrize("statuses", [
    (lifecycle.REQUESTED,),
    (lifecycle.REQUESTED, lifecycle.ACCEPTED),
    (lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.COMPLETED),
    (lifecycle.CANCELLED,),
], ids=lambda s: s[-1])
def test_patch_non_open_request_rejected(client, open_request, db_path, statuses):
    _move_to(db_path, open_request["id"], *statuses)
    before = client.get(f"{REQUESTS}/{open_request['id']}").get_json()
    _assert_error(client.patch(f"{REQUESTS}/{open_request['id']}", json={"budget": 1}), 409, "request_not_open")
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json() == before


def test_reopened_request_is_editable_again(client, open_request, db_path):
    _move_to(db_path, open_request["id"], lifecycle.REQUESTED, lifecycle.OPEN)
    assert client.patch(f"{REQUESTS}/{open_request['id']}", json={"budget": 1}).status_code == 200


# ---------------------------------------------------------------------------
# CANCEL
# ---------------------------------------------------------------------------

def test_cancel_open_request(client, open_request):
    response = client.post(f"{REQUESTS}/{open_request['id']}/cancel")
    assert response.status_code == 200
    cancelled = response.get_json()
    assert cancelled["status"] == "CANCELLED"
    assert cancelled["cancelled_at"]
    assert {k: v for k, v in cancelled.items() if k not in ("status", "cancelled_at")} == {
        k: v for k, v in open_request.items() if k not in ("status", "cancelled_at")
    }
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json() == cancelled


def test_cancel_accepts_an_empty_json_object(client, open_request):
    assert client.post(f"{REQUESTS}/{open_request['id']}/cancel", json={}).status_code == 200


def test_cancel_rejects_a_body_with_fields(client, open_request):
    _assert_error(client.post(f"{REQUESTS}/{open_request['id']}/cancel", json={"status": "OPEN"}), 400, "read_only_field")
    _assert_error(client.post(f"{REQUESTS}/{open_request['id']}/cancel", json={"reason": "x"}), 400, "unknown_field")
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json()["status"] == "OPEN"


def test_second_cancellation_rejected(client, open_request):
    first = client.post(f"{REQUESTS}/{open_request['id']}/cancel").get_json()
    _assert_error(client.post(f"{REQUESTS}/{open_request['id']}/cancel"), 409, "request_not_cancellable")
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json() == first


@pytest.mark.parametrize("statuses", [
    (lifecycle.REQUESTED,),
    (lifecycle.REQUESTED, lifecycle.ACCEPTED),
], ids=lambda s: s[-1])
def test_cancel_a_request_a_worker_is_involved_in(client, open_request, db_path, statuses):
    # A worker who never answers (or never finishes) cannot strand it.
    _move_to(db_path, open_request["id"], *statuses)
    before = client.get(f"{REQUESTS}/{open_request['id']}").get_json()
    response = client.post(f"{REQUESTS}/{open_request['id']}/cancel")
    assert response.status_code == 200, response.get_json()
    cancelled = response.get_json()
    assert cancelled["status"] == "CANCELLED" and cancelled["cancelled_at"]
    # Everything else -- the worker it went to and when -- is kept.
    assert {k: v for k, v in cancelled.items() if k not in ("status", "cancelled_at")} == {
        k: v for k, v in before.items() if k not in ("status", "cancelled_at")
    }


@pytest.mark.parametrize("statuses", [
    (lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.COMPLETED),
    (lifecycle.CANCELLED,),
], ids=lambda s: s[-1])
def test_cancel_a_finished_request_rejected(client, open_request, db_path, statuses):
    _move_to(db_path, open_request["id"], *statuses)
    before = client.get(f"{REQUESTS}/{open_request['id']}").get_json()
    _assert_error(client.post(f"{REQUESTS}/{open_request['id']}/cancel"), 409, "request_not_cancellable")
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json() == before


def test_cancel_unknown_request(client, customer):
    _assert_error(client.post(f"{REQUESTS}/{uuid.uuid4()}/cancel"), 404, "service_request_not_found")


def test_cancel_goes_through_the_lifecycle(client, open_request, monkeypatch):
    calls = []
    real = lifecycle.transition_request

    def spy(current, next_status):
        calls.append((current, next_status))
        return real(current, next_status)

    monkeypatch.setattr(lifecycle, "transition_request", spy)
    assert client.post(f"{REQUESTS}/{open_request['id']}/cancel").status_code == 200
    assert calls == [(lifecycle.OPEN, lifecycle.CANCELLED)]


def test_cancel_refused_by_the_lifecycle_writes_nothing(client, open_request, monkeypatch):
    def refuse(current, next_status):
        raise lifecycle.InvalidTransition(f"refused {current} -> {next_status}")

    with monkeypatch.context() as patch:  # scoped: the temporary DB path must stay set
        patch.setattr(lifecycle, "transition_request", refuse)
        _assert_error(client.post(f"{REQUESTS}/{open_request['id']}/cancel"), 409, "invalid_transition")
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json() == open_request


# ---------------------------------------------------------------------------
# DB layer
# ---------------------------------------------------------------------------

def test_db_update_rejects_non_open_and_owned_fields(db_path, client, open_request):
    with db.transaction(db_path) as conn:
        with pytest.raises(db.ValidationError):
            db.update_service_request(conn, open_request["id"], status="CANCELLED")
        with pytest.raises(db.ValidationError):
            db.update_service_request(conn, open_request["id"], customer_id=str(uuid.uuid4()))
        with pytest.raises(db.ValidationError):
            db.update_service_request(conn, open_request["id"])
        with pytest.raises(db.NotFound):
            db.update_service_request(conn, str(uuid.uuid4()), budget=1)
        db.transition_service_request(conn, open_request["id"], lifecycle.CANCELLED)
        with pytest.raises(lifecycle.InvalidTransition):
            db.update_service_request(conn, open_request["id"], budget=1)


def test_db_list_for_customer(db_path, client, open_request, customer, customer_accounts):
    other = customer_accounts.sign_up(client, "Other")
    client.post(REQUESTS, json=_body(other))
    with db.transaction(db_path) as conn:
        assert [r["id"] for r in db.list_service_requests_for_customer(conn, customer["id"])] == [open_request["id"]]


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("method", "path_kind", "allowed"), [
    ("GET", "collection", "POST"),
    ("PUT", "collection", "POST"),
    ("PATCH", "collection", "POST"),
    ("DELETE", "collection", "POST"),
    ("POST", "item", "GET, PATCH"),
    ("PUT", "item", "GET, PATCH"),
    ("DELETE", "item", "GET, PATCH"),
    ("GET", "cancel", "POST"),
    ("PATCH", "cancel", "POST"),
    ("DELETE", "cancel", "POST"),
])
def test_unsupported_methods_return_405(client, open_request, method, path_kind, allowed):
    path = {
        "collection": REQUESTS,
        "item": f"{REQUESTS}/{open_request['id']}",
        "cancel": f"{REQUESTS}/{open_request['id']}/cancel",
    }[path_kind]
    response = client.open(path, method=method)
    _assert_error(response, 405, "method_not_allowed")
    assert response.headers["Allow"] == allowed


@pytest.mark.parametrize("data", ["{not json", "[1]", '"a"', "null"])
def test_malformed_json_returns_400(client, open_request, data):
    _assert_error(client.post(REQUESTS, data=data, content_type="application/json"), 400, "malformed_request")
    _assert_error(
        client.patch(f"{REQUESTS}/{open_request['id']}", data=data, content_type="application/json"), 400, "malformed_request",
    )
    _assert_error(
        client.post(f"{REQUESTS}/{open_request['id']}/cancel", data=data, content_type="application/json"), 400,
        "malformed_request",
    )


@pytest.mark.parametrize("path", [
    "/api/marketplace/service-requests/x/recommendations",
    "/api/marketplace/service-requests/x/hire",
    "/api/marketplace/customers/x/payments",
])
def test_unknown_marketplace_routes_return_404(client, customer, path):
    assert client.get(path).status_code == 404
