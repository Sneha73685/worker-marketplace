"""
Customer API (/api/marketplace/customers), against a temporary marketplace
database -- never the developer's instance/marketplace.db. POST /customers
is DEVELOPMENT-ONLY (MARKETPLACE_DEV_ENDPOINTS=1, set by the `client`
fixture; the gate itself is tested below): an unauthenticated way to create
an account-less profile, never cached. GET /customers/<id> shows a
signed-in customer only their own profile.
"""

import uuid

import pytest

CUSTOMERS = "/api/marketplace/customers"


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def client(db_path, monkeypatch):
    from demo.app import app
    from marketplace.routes import DEV_ENDPOINTS_ENV
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")  # POST /customers is development-only
    return app.test_client()


def _body(**overrides):
    return {"name": "Asha Rao", "phone": "9800000000", "zone_id": "koramangala"} | overrides


def _assert_error(response, status, error):
    assert response.status_code == status, response.get_json()
    body = response.get_json()
    assert body["error"] == error and body["message"]
    return body


# ---------------------------------------------------------------------------
# CREATE
# ---------------------------------------------------------------------------

def test_create_valid_customer(client, db_path):
    response = client.post(CUSTOMERS, json=_body())
    assert response.status_code == 201
    customer = response.get_json()
    assert set(customer) == {"id", "name", "phone", "zone_id", "created_at"}
    assert {k: customer[k] for k in ("name", "phone", "zone_id")} == _body()
    assert customer["created_at"]
    assert response.headers["Location"] == f"{CUSTOMERS}/{customer['id']}"
    assert db_path.exists()


def test_create_generates_uuid_server_side(client):
    first, second = (client.post(CUSTOMERS, json=_body()).get_json() for _ in range(2))
    assert uuid.UUID(first["id"]).version == 4
    assert first["id"] != second["id"]


@pytest.mark.parametrize("zone_id", ["jayanagar", "whitefield", "yelahanka"])
def test_create_accepts_valid_zones(client, zone_id):
    assert client.post(CUSTOMERS, json=_body(zone_id=zone_id)).status_code == 201


@pytest.mark.parametrize("phone", ["9800000000", "+919800000000", "98000 00000", "98000-00000", " 9800000000 "])
def test_create_accepts_valid_phones(client, phone):
    assert client.post(CUSTOMERS, json=_body(phone=phone)).status_code == 201


@pytest.mark.parametrize("overrides", [
    {"zone_id": "atlantis"},
    {"zone_id": None},
    {"zone_id": "Jayanagar"},
    {"name": ""},
    {"name": "   "},
    {"name": None},
    {"phone": ""},
    {"phone": "12345"},
    {"phone": "98000abc00"},
    {"phone": "1234567890123456"},
    {"phone": "++919800000000"},
    {"phone": 9800000000},
    {"phone": None},
], ids=lambda o: "-".join(f"{k}={v!r}" for k, v in o.items()))
def test_create_rejects_invalid_data(client, overrides):
    _assert_error(client.post(CUSTOMERS, json=_body(**overrides)), 400, "invalid_field")


@pytest.mark.parametrize("field", ["name", "phone", "zone_id"])
def test_create_rejects_missing_fields(client, field):
    body = _body()
    del body[field]
    assert field in _assert_error(client.post(CUSTOMERS, json=body), 400, "missing_fields")["message"]


def test_create_rejects_unknown_fields(client):
    _assert_error(client.post(CUSTOMERS, json=_body(email="a@example.com")), 400, "unknown_field")


@pytest.mark.parametrize("field", ["id", "created_at"])
def test_create_rejects_client_supplied_system_fields(client, field):
    _assert_error(client.post(CUSTOMERS, json=_body(**{field: "x"})), 400, "read_only_field")


# ---------------------------------------------------------------------------
# GET
# ---------------------------------------------------------------------------

def test_get_own_customer(client, customer_accounts):
    customer = customer_accounts.sign_up(client, "Asha Rao")
    response = client.get(f"{CUSTOMERS}/{customer['id']}")
    assert response.status_code == 200
    assert set(customer) == {"id", "name", "phone", "zone_id", "created_at"}  # the shape is unchanged, phone included
    assert response.get_json() == customer
    assert customer["name"] == "Asha Rao"


def test_get_needs_a_signed_in_customer(client):
    customer = client.post(CUSTOMERS, json=_body()).get_json()
    _assert_error(client.get(f"{CUSTOMERS}/{customer['id']}"), 401, "not_authenticated")


def test_get_unknown_customer(client, customer_accounts):
    customer_accounts.sign_up(client)
    _assert_error(client.get(f"{CUSTOMERS}/{uuid.uuid4()}"), 404, "customer_not_found")


def test_a_legacy_account_less_customer_is_nobodys(client, customer_accounts):
    legacy = client.post(CUSTOMERS, json=_body()).get_json()
    customer_accounts.sign_up(client)
    _assert_error(client.get(f"{CUSTOMERS}/{legacy['id']}"), 404, "customer_not_found")


@pytest.mark.parametrize("simulated_id", ["customer_000001", "customer_0001", "cust_1"])
def test_simulated_customer_id_does_not_resolve(client, customer_accounts, simulated_id):
    customer_accounts.sign_up(client)
    _assert_error(client.get(f"{CUSTOMERS}/{simulated_id}"), 404, "customer_not_found")


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("method", "path_kind", "allowed"), [
    ("GET", "collection", "POST"),
    ("PUT", "collection", "POST"),
    ("DELETE", "collection", "POST"),
    ("POST", "item", "GET"),
    ("PATCH", "item", "GET"),
    ("PUT", "item", "GET"),
    ("DELETE", "item", "GET"),
    ("POST", "requests", "GET"),
    ("DELETE", "requests", "GET"),
])
def test_unsupported_methods_return_405(client, customer_accounts, method, path_kind, allowed):
    customer_id = customer_accounts.sign_up(client)["id"]
    path = {
        "collection": CUSTOMERS,
        "item": f"{CUSTOMERS}/{customer_id}",
        "requests": f"{CUSTOMERS}/{customer_id}/service-requests",
    }[path_kind]
    response = client.open(path, method=method)
    _assert_error(response, 405, "method_not_allowed")
    assert response.headers["Allow"] == allowed


@pytest.mark.parametrize("data", ["{not json", "", "[]", '"a"', "null"])
def test_malformed_json_returns_400(client, data):
    _assert_error(client.post(CUSTOMERS, data=data, content_type="application/json"), 400, "malformed_request")


# ---------------------------------------------------------------------------
# Development gate and caching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flag", [None, "0", "true", "yes", "1 ", ""])
def test_create_is_404_unless_the_development_flag_is_exactly_1(client, db_path, monkeypatch, flag):
    from marketplace import db, routes

    if flag is None:
        monkeypatch.delenv(routes.DEV_ENDPOINTS_ENV)
    else:
        monkeypatch.setenv(routes.DEV_ENDPOINTS_ENV, flag)
    # Refused before the body is read or the database initialized.
    monkeypatch.setattr(db, "init_db", lambda *a, **k: pytest.fail("the database was opened"))
    monkeypatch.setattr(routes, "_json_object", lambda: pytest.fail("the body was read"))
    response = client.post(CUSTOMERS, json=_body())
    assert (response.status_code, response.get_json()["error"]) == (404, "not_found")
    assert response.headers["Cache-Control"] == "no-store"
    assert not db_path.exists()


def test_every_create_response_is_no_store(client):
    responses = [
        client.post(CUSTOMERS, json=_body()),                                     # 201, echoes the phone
        client.post(CUSTOMERS, json=_body(phone="12345")),                        # 400
        client.post(CUSTOMERS, data="{bad", content_type="application/json"),     # 400
        client.get(CUSTOMERS),                                                    # 405
    ]
    assert [r.status_code for r in responses] == [201, 400, 400, 405]
    assert all(r.headers["Cache-Control"] == "no-store" for r in responses)
