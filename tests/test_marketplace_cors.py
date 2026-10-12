"""
CORS and cross-site request hardening for the marketplace namespace, against
a temporary marketplace database. Never builds the research context: the
research route checked here has get_context() fail fast instead.

- Marketplace responses carry no CORS headers (its browser client is
  same-origin, through the Vite proxy); research responses keep theirs.
- The body-less action POSTs (cancel, generate recommendations) refuse
  requests a cross-site page could send without a CORS preflight.
"""

import pytest

from marketplace import db

CUSTOMERS = "/api/marketplace/customers"
REQUESTS = "/api/marketplace/service-requests"
# What a browser sends from the marketplace's own page (same-origin through
# the Vite proxy): an Origin and Sec-Fetch-Site: same-origin. Requests a
# browser marks cross-site, or an Origin without Fetch Metadata, are refused
# before any of these checks (tests/test_marketplace_auth_api.py).
ORIGIN = {"Origin": "http://localhost:5173", "Sec-Fetch-Site": "same-origin"}
CORS_HEADERS = ("Access-Control-Allow-Origin", "Access-Control-Allow-Methods", "Access-Control-Allow-Headers")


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
def app_without_recommender():
    from demo.app import app
    from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender

    saved = app.config.get(RECOMMENDER_CONFIG_KEY)
    install_recommender(app)
    yield app
    if saved is not None:
        app.config[RECOMMENDER_CONFIG_KEY] = saved


@pytest.fixture
def open_request(client, customer_accounts):
    customer = customer_accounts.sign_up(client)  # `client` acts as this customer
    response = client.post(REQUESTS, json={"customer_id": customer["id"], "description": "Ceiling fan sparks", "zone_id": "koramangala"})
    assert response.status_code == 201
    return response.get_json()


def _assert_no_cors(response):
    present = [h for h in CORS_HEADERS if h in response.headers]
    assert not present, present


def _sets(db_path, request_id):
    with db.transaction(db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM recommendation_set WHERE request_id = ?", (request_id,)).fetchone()[0]


# ---------------------------------------------------------------------------
# CORS headers
# ---------------------------------------------------------------------------

def test_marketplace_responses_carry_no_cors_headers(client, open_request, monkeypatch):
    from marketplace.routes import DEV_ENDPOINTS_ENV
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")  # POST /customers is development-only
    responses = [
        client.get("/api/marketplace/health", headers=ORIGIN),
        client.get(f"{REQUESTS}/{open_request['id']}", headers=ORIGIN),
        client.post(CUSTOMERS, json={"name": "Ravi", "phone": "9800000001", "zone_id": "koramangala"}, headers=ORIGIN),
        client.get(f"{REQUESTS}/{open_request['id']}/recommendations", headers=ORIGIN),  # 404 recommendation_not_found
        client.get("/api/marketplace/no-such-route", headers=ORIGIN),  # 404 before any marketplace view
        client.put(f"{REQUESTS}/{open_request['id']}", headers=ORIGIN),  # 405
        client.options(f"{REQUESTS}/{open_request['id']}/cancel", headers=ORIGIN | {"Access-Control-Request-Method": "POST"}),
    ]
    assert [r.status_code for r in responses] == [200, 200, 201, 404, 404, 405, 200]
    for response in responses:
        _assert_no_cors(response)


def test_marketplace_error_responses_carry_no_cors_headers(client, open_request, app_without_recommender):
    request_id = open_request["id"]
    responses = {
        400: client.post(f"{REQUESTS}/{request_id}/cancel", data="{bad", content_type="application/json", headers=ORIGIN),
        415: client.post(f"{REQUESTS}/{request_id}/cancel", data="", content_type="text/plain", headers=ORIGIN),
        # The frontend-style generation POST passes the 415 guard and reaches
        # the (absent) recommender.
        503: client.post(f"{REQUESTS}/{request_id}/recommendations", json={}, headers=ORIGIN),
    }
    assert client.post(f"{REQUESTS}/{request_id}/cancel", json={}, headers=ORIGIN).status_code == 200
    responses[409] = client.post(f"{REQUESTS}/{request_id}/cancel", json={}, headers=ORIGIN)
    for status, response in responses.items():
        assert response.status_code == status, (status, response.get_json())
        _assert_no_cors(response)
    assert responses[503].get_json()["error"] == "recommender_unavailable"
    assert responses[409].get_json()["error"] == "request_not_cancellable"


def test_research_responses_keep_their_cors_headers(client, monkeypatch):
    import demo.app as appmod

    def unavailable():
        raise appmod.DemoUnavailable("not built in this test")

    monkeypatch.setattr(appmod, "get_context", unavailable)
    for response in (client.get("/health"), client.get("/api/world"), client.get("/api/no-such-route")):
        assert response.headers["Access-Control-Allow-Origin"] == "*"
        assert response.headers["Access-Control-Allow-Methods"] == "GET, OPTIONS"
        assert response.headers["Access-Control-Allow-Headers"] == "Content-Type"
    assert client.get("/api/world").status_code == 503


def test_only_the_marketplace_prefix_itself_is_exempt(client):
    # A path that merely starts with the same letters is not the marketplace.
    assert client.get("/api/marketplacex").headers["Access-Control-Allow-Origin"] == "*"
    _assert_no_cors(client.get("/api/marketplace"))


# ---------------------------------------------------------------------------
# Body-less action POSTs
# ---------------------------------------------------------------------------

def _actions(request_id):
    return [f"{REQUESTS}/{request_id}/cancel", f"{REQUESTS}/{request_id}/recommendations"]


@pytest.mark.parametrize("content_type", [
    "text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x",
])
def test_simple_request_content_types_are_refused(client, open_request, db_path, content_type):
    for path in _actions(open_request["id"]):
        for headers in ({}, ORIGIN):
            response = client.post(path, data="", content_type=content_type, headers=headers)
            assert response.status_code == 415, (path, headers, response.get_json())
            assert response.get_json()["error"] == "unsupported_media_type"
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json()["status"] == "OPEN"
    assert _sets(db_path, open_request["id"]) == 0


def test_browser_request_without_a_content_type_is_refused(client, open_request, db_path):
    # A no-cors fetch with no body: an Origin header and no Content-Type.
    for path in _actions(open_request["id"]):
        response = client.post(path, headers=ORIGIN)
        assert response.status_code == 415, path
        assert response.get_json()["error"] == "unsupported_media_type"
    assert client.get(f"{REQUESTS}/{open_request['id']}").get_json()["status"] == "OPEN"
    assert _sets(db_path, open_request["id"]) == 0


def test_the_frontend_call_is_accepted(client, open_request):
    # What frontend/src/lib/api/marketplace.ts sends through the Vite proxy:
    # `{}` as application/json, with the browser's Origin header.
    response = client.post(f"{REQUESTS}/{open_request['id']}/cancel", json={}, headers=ORIGIN)
    assert response.status_code == 200
    assert response.get_json()["status"] == "CANCELLED"


@pytest.mark.parametrize("kwargs", [
    {},  # a plain client: no body, no Content-Type, no Origin (the documented contract)
    {"json": {}},
    {"data": "", "content_type": "application/json", "headers": ORIGIN},
    {"data": "{}", "content_type": "application/json; charset=utf-8", "headers": ORIGIN},
])
def test_legitimate_clients_are_accepted(client, open_request, kwargs):
    response = client.post(f"{REQUESTS}/{open_request['id']}/cancel", **kwargs)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["status"] == "CANCELLED"
