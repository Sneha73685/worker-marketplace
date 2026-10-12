"""
Input and resource limits on the marketplace API (M1 hardening): the
request-body size cap, text length caps and numeric upper bounds, against a
temporary marketplace database -- never the developer's instance/marketplace.db.
"""

import sqlite3

import pytest

from marketplace.routes import MAX_REQUEST_BYTES
from marketplace.validation import (
    BIO_MAX_LENGTH, BUDGET_MAX, NAME_MAX_LENGTH, PRICE_MAX, SERVICE_RADIUS_KM_MAX, YEARS_EXPERIENCE_MAX,
)

MARKETPLACE = "/api/marketplace"
WORKERS = f"{MARKETPLACE}/workers"
CUSTOMERS = f"{MARKETPLACE}/customers"
REQUESTS = f"{MARKETPLACE}/service-requests"
KEY = "0b6f1d2e-8a5c-4c3e-9f6a-2d7b1e4c5a90"


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def app(db_path):
    from demo.app import app as flask_app
    return flask_app


@pytest.fixture
def client(app, monkeypatch):
    from marketplace.routes import DEV_ENDPOINTS_ENV
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")  # POST /workers (used here for body limits) is development-only
    return app.test_client()


def _worker_body(**overrides) -> dict:
    return {
        "name": "Ravi Kumar", "phone": "9800000001", "zone_id": "jayanagar", "service_radius_km": 8,
        "category_id": "plumbing", "years_experience": 6, "price": 400,
    } | overrides


def _customer_body(**overrides) -> dict:
    return {"name": "Asha", "phone": "9800000000", "zone_id": "jayanagar"} | overrides


@pytest.fixture
def worker(client, worker_accounts):
    """A signed-in worker account with _worker_body's profile: `client` acts as it."""
    return worker_accounts.sign_up(client, **{k: v for k, v in _worker_body().items() if k != "phone"})


@pytest.fixture
def customer(client, customer_accounts):
    """A signed-in customer: `client` acts as it."""
    return customer_accounts.sign_up(client, "Asha", "jayanagar")


def _request_body(customer, **overrides) -> dict:
    return {"customer_id": customer["id"], "description": "Leaking tap", "zone_id": "jayanagar"} | overrides


@pytest.fixture
def open_request(client, customer):
    response = client.post(REQUESTS, json=_request_body(customer))
    assert response.status_code == 201
    return response.get_json()


def _count(db_path, table) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def _assert_error(response, status, error):
    assert response.status_code == status, response.get_data(as_text=True)
    body = response.get_json()
    assert body["error"] == error and body["message"]


def _padded_json(size: int) -> bytes:
    """A syntactically valid JSON object of exactly `size` bytes."""
    prefix, suffix = b'{"pad": "', b'"}'
    return prefix + b"x" * (size - len(prefix) - len(suffix)) + suffix


# ---------------------------------------------------------------------------
# Request-body size
# ---------------------------------------------------------------------------

def test_oversized_body_is_413_in_the_marketplace_format_and_writes_nothing(client, db_path):
    response = client.post(WORKERS, data=_padded_json(MAX_REQUEST_BYTES + 1), content_type="application/json")
    _assert_error(response, 413, "request_too_large")
    assert str(MAX_REQUEST_BYTES) in response.get_json()["message"]
    assert not db_path.exists() or _count(db_path, "worker") == 0


def test_body_at_the_limit_is_read_normally(client):
    # Not 413: the body is read and fails ordinary field validation instead.
    response = client.post(WORKERS, data=_padded_json(MAX_REQUEST_BYTES), content_type="application/json")
    _assert_error(response, 400, "unknown_field")


def test_a_normal_request_is_unaffected(client):
    assert client.post(WORKERS, json=_worker_body()).status_code == 201


def test_oversized_body_on_an_action_post_is_413_and_changes_nothing(client, open_request):
    response = client.post(
        f"{REQUESTS}/{open_request['id']}/cancel", data=_padded_json(MAX_REQUEST_BYTES + 1),
        content_type="application/json",
    )
    _assert_error(response, 413, "request_too_large")
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json()["status"] == "OPEN"


def test_oversized_body_on_patch_is_413_and_changes_nothing(client, worker):
    response = client.patch(
        f"{WORKERS}/{worker['id']}", data=_padded_json(MAX_REQUEST_BYTES + 1), content_type="application/json",
    )
    _assert_error(response, 413, "request_too_large")
    assert client.get(f"{WORKERS}/{worker['id']}").get_json() == worker


def test_oversized_keyed_create_is_413_and_records_no_key(client, customer, db_path):
    response = client.post(
        REQUESTS, data=_padded_json(MAX_REQUEST_BYTES + 1), content_type="application/json",
        headers={"Idempotency-Key": KEY},
    )
    _assert_error(response, 413, "request_too_large")
    assert _count(db_path, "service_request_idempotency") == 0


def test_the_limit_is_not_application_wide(app, client):
    # Research routes read no bodies; the cap is set per marketplace request only.
    assert app.config["MAX_CONTENT_LENGTH"] is None
    response = client.get("/health", data=b"x" * (MAX_REQUEST_BYTES + 1))
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# Text lengths
# ---------------------------------------------------------------------------

def test_customer_name_at_the_limit_is_accepted(client):
    assert client.post(CUSTOMERS, json=_customer_body(name="a" * NAME_MAX_LENGTH)).status_code == 201


def test_customer_name_over_the_limit_is_rejected(client, db_path):
    _assert_error(client.post(CUSTOMERS, json=_customer_body(name="a" * (NAME_MAX_LENGTH + 1))), 400, "invalid_field")
    assert _count(db_path, "customer") == 0


@pytest.mark.parametrize(("field", "limit"), [("name", NAME_MAX_LENGTH), ("bio", BIO_MAX_LENGTH)])
def test_worker_text_at_the_limit_is_accepted(client, field, limit):
    response = client.post(WORKERS, json=_worker_body(**{field: "a" * limit}))
    assert response.status_code == 201
    assert response.get_json()[field] == "a" * limit


@pytest.mark.parametrize(("field", "limit"), [("name", NAME_MAX_LENGTH), ("bio", BIO_MAX_LENGTH)])
def test_worker_text_over_the_limit_is_rejected_on_create(client, db_path, field, limit):
    _assert_error(client.post(WORKERS, json=_worker_body(**{field: "a" * (limit + 1)})), 400, "invalid_field")
    assert _count(db_path, "worker") == 0


@pytest.mark.parametrize(("field", "limit"), [("name", NAME_MAX_LENGTH), ("bio", BIO_MAX_LENGTH)])
def test_worker_text_over_the_limit_is_rejected_on_patch(client, worker, field, limit):
    path = f"{WORKERS}/{worker['id']}"
    assert client.patch(path, json={field: "a" * limit}).status_code == 200
    _assert_error(client.patch(path, json={field: "a" * (limit + 1)}), 400, "invalid_field")
    assert client.get(path).get_json()[field] == "a" * limit


def test_text_limits_count_characters_not_bytes(client):
    # "é" is two bytes in UTF-8 but one character.
    assert client.post(WORKERS, json=_worker_body(name="é" * NAME_MAX_LENGTH)).status_code == 201


# ---------------------------------------------------------------------------
# Numeric bounds
# ---------------------------------------------------------------------------

WORKER_NUMBERS = [
    ("service_radius_km", SERVICE_RADIUS_KM_MAX, [SERVICE_RADIUS_KM_MAX + 0.001, SERVICE_RADIUS_KM_MAX + 1, 1e308, 2**63]),
    ("years_experience", YEARS_EXPERIENCE_MAX, [YEARS_EXPERIENCE_MAX + 1, 2**63, 2**64]),
    ("price", PRICE_MAX, [PRICE_MAX + 1, 2**63, 2**64]),
]


@pytest.mark.parametrize(("field", "maximum"), [(field, maximum) for field, maximum, _ in WORKER_NUMBERS])
def test_worker_number_at_the_maximum_is_accepted(client, field, maximum):
    response = client.post(WORKERS, json=_worker_body(**{field: maximum}))
    assert response.status_code == 201
    assert response.get_json()[field] == maximum


@pytest.mark.parametrize(("field", "value"), [(field, value) for field, _, values in WORKER_NUMBERS for value in values])
def test_worker_number_over_the_maximum_is_400_and_writes_nothing(client, db_path, field, value):
    _assert_error(client.post(WORKERS, json=_worker_body(**{field: value})), 400, "invalid_field")
    assert _count(db_path, "worker") == 0


@pytest.mark.parametrize(("field", "value"), [(field, value) for field, _, values in WORKER_NUMBERS for value in values])
def test_worker_number_over_the_maximum_is_400_on_patch(client, worker, field, value):
    _assert_error(client.patch(f"{WORKERS}/{worker['id']}", json={field: value}), 400, "invalid_field")
    assert client.get(f"{WORKERS}/{worker['id']}").get_json() == worker


@pytest.mark.parametrize("budget", [0, BUDGET_MAX])
def test_budget_within_bounds_is_accepted(client, customer, budget):
    response = client.post(REQUESTS, json=_request_body(customer, budget=budget))
    assert response.status_code == 201
    assert response.get_json()["budget"] == budget


@pytest.mark.parametrize("budget", [BUDGET_MAX + 1, 2**63, 2**64])
def test_budget_over_the_maximum_is_400_and_writes_nothing(client, customer, db_path, budget):
    _assert_error(client.post(REQUESTS, json=_request_body(customer, budget=budget)), 400, "invalid_field")
    assert _count(db_path, "service_request") == 0


@pytest.mark.parametrize("budget", [BUDGET_MAX + 1, 2**63])
def test_budget_over_the_maximum_is_400_on_keyed_create_and_records_no_key(client, customer, db_path, budget):
    response = client.post(REQUESTS, json=_request_body(customer, budget=budget), headers={"Idempotency-Key": KEY})
    _assert_error(response, 400, "invalid_field")
    assert _count(db_path, "service_request") == 0
    assert _count(db_path, "service_request_idempotency") == 0


@pytest.mark.parametrize("budget", [BUDGET_MAX + 1, 2**63])
def test_budget_over_the_maximum_is_400_on_patch(client, open_request, budget):
    path = f"{REQUESTS}/{open_request['id']}"
    _assert_error(client.patch(path, json={"budget": budget}), 400, "invalid_field")
    assert client.get(path).get_json() == open_request
